//! A short local development-validation pilot, not a production auto-tuner.
//! Every candidate receives the same distinct training bytes, initialization,
//! corpus hashes and one epoch. Child processes isolate peak RSS and GPU state.
use super::*;
use std::process::Command;

#[derive(Clone,Copy)]
struct Arm {
    name: &'static str,
    sequences: &'static str,
    context: &'static str,
    updates: &'static str,
    rate: &'static str,
    lr: &'static str,
    momentum_scale: &'static str,
}
const ARMS: [Arm;7] = [
    Arm { name:"serial", sequences:"1", context:"carry", updates:"128", rate:"none", lr:"0.04", momentum_scale:"fixed" },
    Arm { name:"reset4", sequences:"4", context:"reset", updates:"512", rate:"none", lr:"0.04", momentum_scale:"fixed" },
    Arm { name:"carry4", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.04", momentum_scale:"fixed" },
    Arm { name:"carry4-frequent", sequences:"4", context:"carry", updates:"128", rate:"none", lr:"0.04", momentum_scale:"fixed" },
    Arm { name:"carry4-sqrt", sequences:"4", context:"carry", updates:"512", rate:"sqrt", lr:"0.04", momentum_scale:"fixed" },
    Arm { name:"carry4-linear", sequences:"4", context:"carry", updates:"512", rate:"linear", lr:"0.04", momentum_scale:"fixed" },
    Arm { name:"carry2-frequent", sequences:"2", context:"carry", updates:"128", rate:"none", lr:"0.04", momentum_scale:"fixed" },
];
// Keep batch size and context fixed to isolate rate and momentum.
// Includes the serial and frequent update controls from the first pilot.
const OPTIMIZER_ARMS: [Arm;10] = [
    ARMS[0], ARMS[3],
    Arm { name:"lr016-fixed", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.16", momentum_scale:"fixed" },
    Arm { name:"lr020-fixed", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.20", momentum_scale:"fixed" },
    Arm { name:"lr024-fixed", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.24", momentum_scale:"fixed" },
    Arm { name:"lr032-fixed", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.32", momentum_scale:"fixed" },
    Arm { name:"lr016-bytes", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.16", momentum_scale:"bytes" },
    Arm { name:"lr020-bytes", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.20", momentum_scale:"bytes" },
    Arm { name:"lr024-bytes", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.24", momentum_scale:"bytes" },
    Arm { name:"lr032-bytes", sequences:"4", context:"carry", updates:"512", rate:"none", lr:"0.32", momentum_scale:"bytes" },
];
#[derive(Debug)]
struct ResultRow {
    name: &'static str,
    bytes: u64,
    updates: u64,
    seconds: f64,
    initial: f64,
    loss: f64,
    rate: f64,
}
impl ResultRow {
    fn efficiency(&self)->f64 { (self.initial-self.loss)/self.seconds.max(1e-9) }
}

fn read_row(path: &Path, name: &'static str)->Result<ResultRow> {
    let content=fs::read_to_string(path.join("learning-efficiency.csv"))?;
    let mut lines=content.lines().skip(1);
    let initial:Vec<_>=lines.next().ok_or("missing initial efficiency row")?.split(',').collect();
    let last:Vec<_>=lines.next().ok_or("missing fitted efficiency row")?.split(',').collect();
    if initial.len()!=10 || last.len()!=10 || lines.next().is_some() {return Err("invalid pilot efficiency rows".into());}
    let row=ResultRow {name, bytes:last[1].parse()?,updates:last[2].parse()?,seconds:last[4].parse()?,
        initial:initial[5].parse()?,loss:last[5].parse()?,rate:last[8].parse()?};
    if row.bytes==0 || row.updates==0 || !row.seconds.is_finite() || row.seconds<=0.0 ||
        !row.loss.is_finite() || !row.initial.is_finite() || !row.rate.is_finite() {
        return Err("invalid pilot measurements".into());
    }
    Ok(row)
}

// Guard against a high-throughput candidate that sacrifices too much final
// quality. A 0.05 BPB noninferiority tolerance is a research decision,
// not a statistical confidence bound or a claim of equal intelligence.
fn choose(rows:&[ResultRow])->Option<&ResultRow> {
    let baseline=rows.iter().find(|r|r.name=="serial")?;
    rows.iter().filter(|r|r.bytes==baseline.bytes &&
        (r.initial-baseline.initial).abs()<1e-6 &&
        r.loss<=baseline.loss+0.05 && r.initial>r.loss)
        .max_by(|a,b|a.efficiency().total_cmp(&b.efficiency()))
}

pub(super) fn run(args:&[String], optimizer_study: bool)->Result<()> {
    let arms = if optimizer_study { &OPTIMIZER_ARMS[..] } else { &ARMS[..] };
    if !(args.len()==3 || args.len()==5) {
        return Err("batch-study|optimizer-study TRAIN VALID NEW_DIRECTORY [train_KiB seed]".into());
    }
    let kib:usize=if args.len()==5 {args[3].parse()?}else{32};
    let seed:u64=if args.len()==5 {args[4].parse()?}else{73};
    if !(8..=128).contains(&kib) {return Err("batch-study permits 8 to 128 KiB".into());}
    let train=Path::new(&args[0]).canonicalize()?;
    let valid=Path::new(&args[1]).canonicalize()?;
    if train==valid {return Err("duplicate training and validation paths".into());}
    let out=PathBuf::from(&args[2]);
    fs::create_dir(&out)?;
    let mut csv=File::create(out.join(if optimizer_study {"optimizer-study.csv"} else {"batch-study.csv"}))?;
    writeln!(csv,"arm,seed,sequences,context,update_bytes,lr_scale,base_lr,momentum_scale,status,trained_bytes,updates,train_seconds,initial_bpb,validation_bpb,improvement_per_second,effective_lr,total_wall_seconds")?;
    let exe=env::current_exe()?;
    let mut rows=Vec::new();
    let start=Instant::now();
    for &arm in arms {
        // Parent limit is cooperative between children; every child also
        // has a short independent language-experiment budget.
        budget(start,300)?;
        let clock=Instant::now();
        let dir=out.join(arm.name);
        let status=Command::new(&exe)
            .arg("--train").arg(&train).arg("--valid").arg(&valid).arg("--out").arg(&dir)
            .args(["--preset","sparse17m","--train-kib",&kib.to_string(),
                "--valid-kib","4","--epochs","1","--seed",&seed.to_string(),
                "--credit-window","128","--pathways","electric","--optimizer","sparse-momentum",
                "--memory","off","--backend","auto","--sequences",arm.sequences,
                "--sequence-context",arm.context,"--update-bytes",arm.updates,
                "--lr-scale",arm.rate,"--lr",arm.lr,"--momentum-scale",arm.momentum_scale,"--budget-seconds","35"]).status()?;
        let total=clock.elapsed().as_secs_f64();
        if !status.success() {
            writeln!(csv,"{},{seed},{},{},{},{},{},{},failed,,,,,,,,{total:.6}",arm.name,arm.sequences,arm.context,arm.updates,arm.rate,arm.lr,arm.momentum_scale)?;
            csv.flush()?;
            continue;
        }
        let row=read_row(&dir,arm.name)?;
        writeln!(csv,"{},{seed},{},{},{},{},{},{},ok,{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{total:.6}",
            arm.name,arm.sequences,arm.context,arm.updates,arm.rate,arm.lr,arm.momentum_scale,row.bytes,row.updates,row.seconds,row.initial,row.loss,row.efficiency(),row.rate)?;
        csv.flush()?;
        rows.push(row);
    }
    let mut report=File::create(out.join("selection.txt"))?;
    writeln!(report,"seed={seed} train_kib={kib} completed={}/{} quality_tolerance_bpb=0.05",rows.len(),arms.len())?;
    if let Some(best)=choose(&rows) {
        let arm=arms.iter().find(|a|a.name==best.name).expect("known arm");
        writeln!(report,"selected={} validation_bpb={:.6} improvement_per_train_second={:.6}",
            best.name,best.loss,best.efficiency())?;
        writeln!(report,"--backend auto --sequences {} --sequence-context {} --update-bytes {} --lr-scale {} --lr {} --momentum-scale {}",
            arm.sequences,arm.context,arm.updates,arm.rate,arm.lr,arm.momentum_scale)?;
        println!("Batch pilot selected {} (development validation only)",best.name);
    } else {
        writeln!(report,"selected=none reason=no_eligible_improving_candidate")?;
        println!("Batch pilot found no eligible improving candidate");
    }
    writeln!(report,"Selection is specific to this corpus, seed and hardware. Confirm on fresh data and seeds; no default or model is automatically changed.")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_fast_but_worse_batch() {
        let row=|name,seconds,loss|ResultRow{name,bytes:32768,updates:64,seconds,initial:8.0,loss,rate:0.04};
        let rows=[row("serial",3.0,4.5),row("reset4",1.0,6.1),row("carry4",2.0,4.51)];
        assert_eq!(choose(&rows).unwrap().name,"carry4");
        assert!(choose(&rows[1..]).is_none());
    }
}
