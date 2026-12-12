//! Explicit large-model smoke check; never creates a model artifact.
use super::*;
use synthera::substrate::{Architecture,Fabric,Trainer};
pub(super) fn check(args:&[String])->Result<()>{
    if !(3..=5).contains(&args.len()){return Err("scale-check TRAIN VALID NEW_DIRECTORY [50m|500m] [KiB]".into());}
    let preset=args.get(3).map(String::as_str).unwrap_or("50m");
    let populations=match preset{"50m"=>1483,"500m"=>14850,_=>return Err("unknown scale preset".into())};
    let kib:usize=args.get(4).map(|x|x.parse()).transpose()?.unwrap_or(1);
    if !(1..=8).contains(&kib){return Err("scale-check permits 1..=8 KiB".into());}
    if fs::canonicalize(&args[0])?==fs::canonicalize(&args[1])?{return Err("duplicate data paths".into());}
    let data=prefix(&args[0],kib*1024)?;
    let valid=prefix(&args[1],1024)?;
    if data.len()!=kib*1024||valid.len()!=1024{return Err("incomplete prefixes".into());}
    audit(&data,&valid)?;
    let out=Path::new(&args[2]);fs::create_dir(out)?;
    fs::write(out.join("train.txt"),&data)?;fs::write(out.join("validation.txt"),&valid)?;
    benchmark_passages::reject_shared_passages(&out.join("train.txt"),&out.join("validation.txt"))?;
    let start=Instant::now();
    println!("Allocating width 128 fabric with {populations} stored populations and two eligible...");
    let mut n=Fabric::<128>::with_architecture(Config{populations,initial:2,growth_window:0,..Config::default()},
        Architecture{hierarchical:true,..Architecture::default()})?;
    let init=start.elapsed().as_secs_f64();
    let score=|n:&Fabric<128>|->Result<f64>{
        let mut state=n.state();let mut loss=0.;
        for e in valid.chunks_exact(LEN){
            state.reset();let mut x=Signal::Start;
            for &b in e{
                n.observe(&mut state,x)?;
                loss-=f64::from(n.symbols(&state)[b as usize].max(1e-30)).log2();x=Signal::Symbol(b);
            }
            if start.elapsed().as_secs()>=120{return Err("scale-check budget reached".into());}
        }
        Ok(loss/valid.len()as f64)
    };
    let initial=score(&n)?;
    let mut learner=Trainer::<128>::default();let mut state=n.state();
    let now=Instant::now();let c=train::process_cpu_time();
    for e in data.chunks_exact(LEN){
        if start.elapsed().as_secs()>=120{return Err("scale-check budget reached".into());}
        state.reset();let mut x=Signal::Start;
        let pairs:[_;LEN]=std::array::from_fn(|i|{
            let y=Signal::Symbol(e[i]);(std::mem::replace(&mut x,y),y)
        });
        learner.train(&mut n,&mut state,&pairs,0.04)?;
    }
    let wall=now.elapsed().as_secs_f64();
    let cpu=train::process_cpu_time().zip(c).and_then(|(a,b)|a.checked_sub(b)).map(|x|x.as_secs_f64().to_string()).unwrap_or_default();
    let fitted=score(&n)?;
    let peak=train::estimated_peak_rss_bytes().map(|v|v.to_string()).unwrap_or_default();
    let mut report=File::create(out.join("scale-check.txt"))?;
    writeln!(report,"preset={preset} width=128 parameters={} fp32_bytes={} populations={populations} eligible={} routing_keys={} observations={}",n.parameter_count(),n.parameter_count()*4,n.eligible(),n.routing_keys(),data.len())?;
    writeln!(report,"initial_bpb={initial:.6} fitted_bpb={fitted:.6} init_seconds={init:.6} train_seconds={wall:.6} cpu_seconds={cpu} peak_rss_bytes={peak} observations_per_second={:.3}",data.len()as f64/wall.max(1e-9))?;
    writeln!(report,"CPU allocation/training smoke only; no checkpoint; two eligible populations; not 500M learned parameters.")?;
    println!("Scale check: {} stored parameters, {initial:.4} -> {fitted:.4} BPB, {wall:.3}s training; peak RSS {peak}",n.parameter_count());
    Ok(())
}
