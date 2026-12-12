//! Explicit local allocation/training smoke test; never saves a giant checkpoint.
use super::*;

pub(super) fn run(args:&[String])->Result<()> {
    if !(args.len()==3 || args.len()==6) {
        return Err("scale-check TRAIN VALID NEW_DIRECTORY [banked67m|banked250m|banked500m|banked1b cpu|gpu|auto train_KiB]".into());
    }
    let preset=args.get(3).map(String::as_str).unwrap_or("banked67m");
    let groups=match preset{"banked67m"=>1024,"banked250m"=>3734,"banked500m"=>7469,"banked1b"=>15000,_=>return Err("invalid scale-check preset".into())};
    let backend=args.get(4).map(String::as_str).unwrap_or("cpu");
    let device=match backend{"cpu"=>train::TrainingBackend::Cpu,"gpu"=>train::TrainingBackend::Gpu,
        "auto"=>train::TrainingBackend::Auto,_=>return Err("invalid scale-check backend".into())};
    let kib:usize=args.get(5).map(|s|s.parse()).transpose()?.unwrap_or(1);
    if !(1..=8).contains(&kib){return Err("scale-check permits 1 to 8 KiB".into());}
    let train_path=Path::new(&args[0]);
    let valid_path=Path::new(&args[1]);
    if train_path.canonicalize()?==valid_path.canonicalize()?{return Err("duplicate paths".into());}
    let raw=prefix(train_path,kib*1024)?;
    let valid=prefix(valid_path,1024)?;
    if raw.len()!=kib*1024 || valid.len()!=1024 || contains(&raw,&valid)||contains(&valid,&raw){
        return Err("scale-check requires complete distinct prefixes".into());
    }
    let out=PathBuf::from(&args[2]);fs::create_dir(&out)?;
    let t=out.join("train.txt");let v=out.join("validation.txt");
    fs::write(&t,&raw)?;fs::write(&v,&valid)?;
    benchmark_passages::reject_shared_passages(&t,&v)?;
    let cfg=Config{groups,active:1,width:128,chunk:32,seed:73};
    cfg.validate()?;
    let parameters=cfg.parameter_count();
    console::heading("SYNTHERA  |  SCALE CHECK");
    console::field("Preset",preset);
    console::field("Parameters",console::count(parameters as u64));
    console::field("FP32 weights",console::size(parameters as u64*4));
    console::stage("Allocating model (no checkpoint will be written)...");
    let start=Instant::now();
    let mut model=Model::new(cfg)?;
    model.enable_pathways("electric,banked")?;
    model.set_routing_interval(1)?;
    let init=start.elapsed().as_secs_f64();
    console::stage("Evaluating initial model...");
    let initial=train::evaluate_with_progress(&mut model,&v,|_,_|budget(start,120))?;
    console::stage("Training...");
    let mut progress=console::Progress::new();
    let clock=Instant::now();
    let mut updates=0;
    let fit=train::train_observed_batch_options(&mut model,&t,1,0.04,
        train::Learning{credit:32,auxiliary:0.0,momentum:true},true,device,
        train::BatchOptions{resident_heads:backend!="cpu",..train::BatchOptions::default()},
        |_,e|{budget(start,120)?;if let TrainingEvent::Progress(ref s)=e {progress.update(s);}if let TrainingEvent::EpochCompleted(s)=e {updates=s.optimizer_steps;console::training(&s);}Ok(())})?;
    let training_seconds=clock.elapsed().as_secs_f64();
    let fitted=train::evaluate_with_progress(&mut model,&v,|_,_|budget(start,120))?;
    let peak=train::estimated_peak_rss_bytes().map(|v|v.to_string()).unwrap_or_default();
    let mut report=File::create(out.join("scale-check.txt"))?;
    writeln!(report,"preset={preset} backend={backend} parameters={parameters} stored_fp32_bytes={} groups={groups} active=1 width=128",
        parameters*4)?;
    writeln!(report,"train_bytes={} train_sha256={} validation_bytes={} validation_sha256={}",
        fit.bytes,hash::file(&t)?,valid.len(),hash::file(&v)?)?;
    writeln!(report,"initial_bpb={:.6} validation_bpb={:.6} bigram_bpb={:.6} updates={updates}",
        initial.bits_per_byte(),fitted.bits_per_byte(),bigram(&raw,&valid))?;
    writeln!(report,"initialization_seconds={init:.6} training_seconds={training_seconds:.6} bytes_per_second={:.3} peak_process_bytes={peak} total_wall_seconds={:.6}",
        fit.bytes as f64/training_seconds.max(1e-9),start.elapsed().as_secs_f64())?;
    writeln!(report,"Allocation and short training smoke only; no checkpoint, no maturity claim. Full FP32 weights remain in host RAM.")?;
    console::validation(&fitted,initial.bits_per_byte(),bigram(&raw,&valid),false);
    console::heading("SCALE CHECK COMPLETE");
    console::field("Results",out.display());
    Ok(())
}
