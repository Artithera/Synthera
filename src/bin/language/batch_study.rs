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
    for (index,&arm) in arms.iter().enumerate() {
        console::heading(&format!("STUDY RUN {} / {}  |  {}",index+1,arms.len(),arm.name));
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

#[derive(Clone, Copy)]
struct GridArm { name:&'static str, lr:&'static str, beta:&'static str, serial:bool, adaptive:bool }
const GRID:[GridArm;12]=[
    GridArm{name:"serial",lr:"0.04",beta:"0.90",serial:true,adaptive:false},
    GridArm{name:"lr032-b90",lr:"0.32",beta:"0.90",serial:false,adaptive:false},
    GridArm{name:"lr040-b90",lr:"0.40",beta:"0.90",serial:false,adaptive:false},
    GridArm{name:"lr048-b90",lr:"0.48",beta:"0.90",serial:false,adaptive:false},
    GridArm{name:"lr064-b90",lr:"0.64",beta:"0.90",serial:false,adaptive:false},
    GridArm{name:"lr080-b90",lr:"0.80",beta:"0.90",serial:false,adaptive:false},
    GridArm{name:"lr100-b90",lr:"1.00",beta:"0.90",serial:false,adaptive:false},
    GridArm{name:"lr032-b85",lr:"0.32",beta:"0.85",serial:false,adaptive:false},
    GridArm{name:"lr032-b95",lr:"0.32",beta:"0.95",serial:false,adaptive:false},
    GridArm{name:"lr032-b98",lr:"0.32",beta:"0.98",serial:false,adaptive:false},
    GridArm{name:"lr064-b95",lr:"0.64",beta:"0.95",serial:false,adaptive:false},
    GridArm{name:"lr100-adaptive",lr:"1.00",beta:"0.90",serial:false,adaptive:true},
];

pub(super) fn grid(args:&[String])->Result<()> {
    if !(args.len()==3 || args.len()==4) {return Err("optimizer-grid TRAIN VALID NEW_DIRECTORY [train_KiB]".into());}
    let kib:usize=if args.len()==4 {args[3].parse()?}else{32};
    if !(8..=64).contains(&kib) {return Err("optimizer-grid permits 8 to 64 KiB".into());}
    let train=Path::new(&args[0]).canonicalize()?;
    let valid=Path::new(&args[1]).canonicalize()?;
    if train==valid {return Err("duplicate paths".into());}
    let out=PathBuf::from(&args[2]);
    fs::create_dir(&out)?;
    let mut csv=File::create(out.join("optimizer-grid.csv"))?;
    writeln!(csv,"arm,seed,lr,beta,adaptive,status,trained_bytes,updates,train_seconds,initial_bpb,validation_bpb,improvement_per_second,total_wall_seconds")?;
    let exe=env::current_exe()?;
    let start=Instant::now();
    let mut rows:Vec<(u64,ResultRow)>=Vec::new();
    'seeds: for (index,seed) in [73u64,101,199].into_iter().enumerate() {
        for i in 0..GRID.len() {
            // Rotate order to mitigate systematic hardware warmup effects.
            if start.elapsed()>=Duration::from_secs(300){break 'seeds;}
            let arm=GRID[(i+4*index)%GRID.len()];
            console::heading(&format!("OPTIMIZER GRID {} / {}  |  {}  |  SEED {seed}",index*GRID.len()+i+1,3*GRID.len(),arm.name));
            let dir=out.join(format!("{}-{seed}",arm.name));
            let clock=Instant::now();
            let status=Command::new(&exe).arg("--train").arg(&train).arg("--valid").arg(&valid).arg("--out").arg(&dir)
                .args(["--preset","sparse17m","--train-kib",&kib.to_string(),"--valid-kib","4",
                    "--epochs","1","--seed",&seed.to_string(),"--credit-window","128",
                    "--pathways","electric","--optimizer","sparse-momentum","--memory","off","--backend","auto",
                    "--sequences",if arm.serial {"1"}else{"4"},"--sequence-context","carry",
                    "--update-bytes",if arm.serial {"128"}else{"512"},"--lr",arm.lr,"--momentum-beta",arm.beta,
                    "--adaptive-lr",if arm.adaptive {"on"}else{"off"},"--budget-seconds","25"]).status()?;
            let wall=clock.elapsed().as_secs_f64();
            if status.success() {
                let row=read_row(&dir,arm.name)?;
                writeln!(csv,"{},{seed},{},{},{},ok,{},{},{:.6},{:.6},{:.6},{:.6},{wall:.6}",
                    arm.name,arm.lr,arm.beta,arm.adaptive,row.bytes,row.updates,row.seconds,row.initial,row.loss,row.efficiency())?;
                rows.push((seed,row));
            }else {
                writeln!(csv,"{},{seed},{},{},{},failed,,,,,,,{wall:.6}",arm.name,arm.lr,arm.beta,arm.adaptive)?;
            }
            csv.flush()?;
        }
    }
    let mut summary=File::create(out.join("aggregate.csv"))?;
    writeln!(summary,"arm,seeds,mean_validation_bpb,mean_bpb_improvement_per_train_second,eligible")?;
    let mut selected=None::<(&str,f64)>;
    for arm in GRID {
        let matched:Vec<_>=rows.iter().filter(|(_,r)|r.name==arm.name).collect();
        if matched.is_empty(){continue;}
        let n=matched.len() as f64;
        let loss=matched.iter().map(|(_,r)|r.loss).sum::<f64>()/n;
        let efficiency=matched.iter().map(|(_,r)|r.efficiency()).sum::<f64>()/n;
        let eligible=matched.len()==3 && matched.iter().all(|(s,r)| rows.iter().any(|(seed,b)| seed==s &&
            b.name=="serial" && r.bytes==b.bytes && (r.initial-b.initial).abs()<1e-6 &&
            r.loss<=b.loss+0.05 && r.loss<r.initial));
        writeln!(summary,"{},{},{loss:.6},{efficiency:.6},{eligible}",arm.name,matched.len())?;
        if eligible && selected.is_none_or(|(_,e)|efficiency>e) {selected=Some((arm.name,efficiency));}
    }
    let mut report=File::create(out.join("selection.txt"))?;
    if let Some((name,e))=selected {
        let arm=GRID.iter().find(|a|a.name==name).expect("known grid arm");
        writeln!(report,"selected={name} mean_efficiency={e:.6} seeds=73,101,199")?;
        writeln!(report,"--backend auto --sequence-context carry --sequences {} --update-bytes {} --lr {} --momentum-beta {} --adaptive-lr {}",
            if arm.serial{1}else{4},if arm.serial{128}else{512},arm.lr,arm.beta,if arm.adaptive{"on"}else{"off"})?;
    }else{writeln!(report,"selected=none")?;}
    writeln!(report,"Fractional grid, fixed development data, all three seeds required. Confirm on untouched test data. No automatic promotion.")?;
    Ok(())
}

pub(super) fn hierarchy(args:&[String],study:u8)->Result<()> {
    let development=study==4;
    let large=matches!(study,2|3);let chunks=study==1;let stable=study==3;
    if !(3..=4).contains(&args.len()){return Err("hierarchy-study|chunk-study|fabric-study TRAIN VALID NEW_DIRECTORY [train_KiB]".into());}
    let kib:usize=args.get(3).map(|s|s.parse()).transpose()?.unwrap_or(if large{256}else{32});
    let max=if large{1024}else{128};
    if !(8..=max).contains(&kib){return Err("study size outside permitted range".into());}
    let train_path=Path::new(&args[0]).canonicalize()?;
    let valid_path=Path::new(&args[1]).canonicalize()?;
    if train_path==valid_path{return Err("duplicate paths".into());}
    let data=prefix(&train_path,kib*1024)?;
    let valid=prefix(&valid_path,if large{16384}else{4096})?;
    reasoning::audit(&data,&valid)?;
    let out=PathBuf::from(&args[2]);fs::create_dir(&out)?;
    ngram::write_reference(&out,&data,&valid)?;
    let exe=env::current_exe()?;
    let old_arms=[
        ("base128","electric,banked","4","128"),
        ("fixed128","electric,banked,hierarchy-fixed","4","128"),
        ("learned128","electric,banked,hierarchy","4","128"),
        ("hard128","electric,banked,hierarchy-hard","4","128"),
        ("base512","electric,banked","1","512"),
        ("learned512","electric,banked,hierarchy","1","512"),
    ];
    let chunk_arms=[
        ("base128","electric,banked","4","128"),
        ("local128","electric,banked,chunk-local","4","128"),
        ("fixed128","electric,banked,chunk-fixed","4","128"),
        ("chunk128","electric,banked,chunk","4","128"),
        ("base512","electric,banked","1","512"),
        ("chunk512","electric,banked,chunk","1","512"),
    ];
    let fabric_arms=[
        ("base128","electric,banked","4","128"),
        ("chunk128","electric,banked,chunk","4","128"),
        ("ordered128","electric,banked,chunk-ordered","4","128"),
        ("integrated128","electric,banked,chunk-integrated","4","128"),
        ("semantic128","electric,banked,chunk-semantic","4","128"),
    ];
    let stable_arms=[
        ("chunk128","electric,banked,chunk","4","128"),
        ("semantic128","electric,banked,chunk-semantic","4","128"),
        ("stable128","electric,banked,chunk-stable","4","128"),
        ("wide128","electric,banked,chunk-wide","4","128"),
    ];
    let development_arms=["full","fixed","grow","shared","balanced","halfshared"]
        .map(|name|(name,"electric,banked,chunk-stable","4","128"));
    let arms=if development{&development_arms[..]}else if stable{&stable_arms[..]}else if large{&fabric_arms[..]}else if chunks {&chunk_arms[..]}else{&old_arms[..]};
    let filename=if development{"development-study.csv"}else if stable{"stability-study.csv"}else if large{"fabric-study.csv"}else if chunks {"chunk-study.csv"}else{"hierarchy-study.csv"};
    let mut csv=File::create(out.join(filename))?;
    writeln!(csv,"arm,seed,sequences,credit,status,trained_bytes,updates,train_seconds,initial_bpb,validation_bpb,bpb_per_second,donor_gain32,donor_gain96,reordered_gain32,reordered_gain96,reasoning_pairs,total_wall_seconds")?;
    let start=Instant::now();
    let mut completed=0;
    'seeds:for (index,seed) in [73u64,101,199].into_iter().enumerate(){
        for i in 0..arms.len(){
            if start.elapsed()>=Duration::from_secs(if large{1800}else{300}){break 'seeds;}
            let (name,pathways,seq,credit)=arms[(i+index)%arms.len()];
            console::heading(&format!("{} STUDY {} / {} | {name} | SEED {seed}",if stable{"STABILITY"}else if large{"FABRIC"}else if chunks {"CHUNK"}else{"HIERARCHY"},index*arms.len()+i+1,3*arms.len()));
            let dir=out.join(format!("{name}-{seed}"));
            let clock=Instant::now();
            let mut command=Command::new(&exe);
            if development {
                let stage=(kib*1024/4/512*512).to_string();
                match name {
                    "fixed"=>{command.args(["--initial-banks","1"]);}
                    "grow"=>{command.args(["--initial-banks","1","--grow-bytes",&stage]);}
                    "shared"=>{command.args(["--shared-bytes",&stage]);}
                    "balanced"=>{command.args(["--balance-slow","on"]);}
                    "halfshared"=>{command.args(["--shared-rate","0.5"]);}
                    _=>{}
                }
            }
            let status=command.arg("--train").arg(&train_path).arg("--valid").arg(&valid_path).arg("--out").arg(&dir)
                .args(["--preset","sparse17m","--train-kib",&kib.to_string(),"--valid-kib",if large{"16"}else{"4"},"--epochs","1",
                    "--seed",&seed.to_string(),"--credit-window",credit,"--sequences",seq,"--sequence-context","carry",
                    "--update-bytes","512","--pathways",pathways,"--optimizer","sparse-momentum","--lr","0.80",
                    "--memory","off","--backend","cpu","--reasoning","on","--samples","on","--budget-seconds",if large{"180"}else{"45"}]).status()?;
            let wall=clock.elapsed().as_secs_f64();
            if status.success(){
                let row=read_row(&dir,name)?;
                let contexts=fs::read_to_string(dir.join("context.csv"))?;
                let mut gain=[0.;4];
                for line in contexts.lines().skip(1){
                    let v:Vec<_>=line.split(',').collect();
                    if v.len()!=13 || v[0]!="1"{continue;}
                    let i=if v[1]=="32"{0}else if v[1]=="96"{1}else{continue;};
                    gain[i]=v[10].parse::<f64>()?;gain[i+2]=v[11].parse::<f64>()?;
                }
                let reason=fs::read_to_string(dir.join("reasoning-1.csv"))?;
                let pairs=reason.lines().skip(1).try_fold(0usize,|n,l|->Result<usize>{
                    Ok(n+l.rsplit(',').next().ok_or("missing reasoning pair")?.parse::<usize>()?)
                })?;
                writeln!(csv,"{name},{seed},{seq},{credit},ok,{},{},{:.6},{:.6},{:.6},{:.6},{:.8},{:.8},{:.8},{:.8},{pairs},{wall:.6}",
                    row.bytes,row.updates,row.seconds,row.initial,row.loss,row.efficiency(),gain[0],gain[1],gain[2],gain[3])?;
                completed+=1;
            }else{writeln!(csv,"{name},{seed},{seq},{credit},failed,,,,,,,,,,,,{wall:.6}")?;}
            csv.flush()?;
        }
    }
    console::field("Completed",format!("{completed} / {}",3*arms.len()));
    console::field("Results",out.display());
    if development && completed!=3*arms.len(){return Err("development study incomplete, see CSV".into());}
    Ok(())
}

pub(super) fn gpu_study(args:&[String])->Result<()> {
    if !(3..=4).contains(&args.len()){return Err("gpu-study TRAIN VALID NEW_DIRECTORY [train_KiB]".into());}
    let kib:usize=args.get(3).map(|s|s.parse()).transpose()?.unwrap_or(32);
    if !(8..=128).contains(&kib){return Err("gpu-study size must be 8 to 128 KiB".into());}
    let t=Path::new(&args[0]).canonicalize()?;let v=Path::new(&args[1]).canonicalize()?;
    if t==v{return Err("duplicate paths".into());}
    let out=PathBuf::from(&args[2]);fs::create_dir(&out)?;
    let exe=env::current_exe()?;
    let mut csv=File::create(out.join("gpu-study.csv"))?;
    writeln!(csv,"arm,status,trained_bytes,updates,train_seconds,initial_bpb,validation_bpb,bpb_per_second,total_wall_seconds")?;
    for (name,backend,resident) in [("cpu","cpu","off"),("hybrid","gpu","off"),("resident","gpu","on"),("packed","gpu","packed")]{
        console::heading(&format!("250M GPU STUDY | {name}"));
        let dir=out.join(name);let clock=Instant::now();
        let status=Command::new(&exe).arg("--train").arg(&t).arg("--valid").arg(&v).arg("--out").arg(&dir)
            .args(["--preset","banked250m","--train-kib",&kib.to_string(),"--valid-kib","4","--epochs","1",
                "--seed","73","--credit-window","128","--sequences","4","--sequence-context","carry",
                "--update-bytes","512","--pathways","electric,banked,chunk","--optimizer","sparse-momentum",
                "--lr","0.32","--memory","off","--backend",backend,"--gpu-resident-heads",resident,
                "--samples","off","--budget-seconds","180"]).status()?;
        let wall=clock.elapsed().as_secs_f64();
        if status.success(){
            let r=read_row(&dir,name)?;
            writeln!(csv,"{name},ok,{},{},{:.6},{:.6},{:.6},{:.6},{wall:.6}",r.bytes,r.updates,r.seconds,r.initial,r.loss,r.efficiency())?;
            // Child checkpoints are not needed for the timing study. Keep
            // reports/corpus hashes, remove only this newly created checkpoint.
            fs::remove_file(dir.join("epoch-1.synthera"))?;
        }else{writeln!(csv,"{name},failed,,,,,,,{wall:.6}")?;}
        csv.flush()?;
    }
    console::field("Results",out.display());
    Ok(())
}
