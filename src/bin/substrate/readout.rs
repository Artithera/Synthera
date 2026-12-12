//! Bounded physical GPU readout update comparison. No recurrent gradients.
use super::*;
use synthera::substrate::DeviceReadout;
pub(super) fn study(args:&[String])->Result<()>{
    if !matches!(args.len(),3|4){return Err("readout-study TRAIN VALID NEW_DIRECTORY [MODEL]".into());}
    let data=prefix(&args[0],16384)?;let valid=prefix(&args[1],VALID)?;
    audit(&data,&valid)?;
    benchmark_passages::reject_shared_passages(Path::new(&args[0]),Path::new(&args[1]))?;
    let net=if let Some(path)=args.get(3){Network::load(Path::new(path))?}
        else{Network::new(Config{growth_window:0,..Config::default()})?};
    let out=Path::new(&args[2]);fs::create_dir(out)?;
    let batches=|data:&[u8]|{
        let mut inputs=Vec::with_capacity(data.len());
        for e in data.chunks_exact(LEN){inputs.push(Signal::Start);inputs.extend(e[..LEN-1].iter().copied().map(Signal::Symbol));}
        inputs
    };
    let inputs=batches(&data);
    let mut cpu=net.clone();
    let start=Instant::now();
    for (a,b) in inputs.chunks_exact(512).zip(data.chunks_exact(512)){cpu.fit_symbol_readout(a,b,LEN,0.4)?;}
    let cpu_ms=start.elapsed().as_secs_f64()*1000.;
    let serial_init=Instant::now();let mut serial=DeviceReadout::with_parallel(net.clone(),false)?;
    let serial_init_ms=serial_init.elapsed().as_secs_f64()*1000.;
    let clock=Instant::now();
    for (a,b) in inputs.chunks_exact(512).zip(data.chunks_exact(512)){serial.train(a,b,LEN,0.4)?;}
    let (serial_model,serial_upload,serial_readback,serial_dispatches)=serial.finish()?;
    let serial_ms=clock.elapsed().as_secs_f64()*1000.;
    let init=Instant::now();let mut gpu=DeviceReadout::new(net)?;
    let init_ms=init.elapsed().as_secs_f64()*1000.;
    let start=Instant::now();
    for (a,b) in inputs.chunks_exact(512).zip(data.chunks_exact(512)){gpu.train(a,b,LEN,0.4)?;}
    let (device,upload,readback,dispatches)=gpu.finish()?;
    let gpu_ms=start.elapsed().as_secs_f64()*1000.;
    let mut scores=[Score::default(),Score::default()];let mut max=0f32;let mut serial_error=0f32;
    let mut serial_state=serial_model.state();
    let mut a=cpu.state();let mut b=device.state();
    for e in valid.chunks_exact(LEN){
        a.reset();b.reset();serial_state.reset();let mut x=Signal::Start;
        for &y in e{
            cpu.observe(&mut a,x)?;device.observe(&mut b,x)?;
            serial_model.observe(&mut serial_state,x)?;
            let p=cpu.symbols(&a);let q=device.symbols(&b);
            for (&x,&y) in p.iter().zip(&serial_model.symbols(&serial_state)){serial_error=serial_error.max((x-y).abs());}
            scores[0].symbol(y,&p);scores[1].symbol(y,&q);
            for (&x,&y) in p.iter().zip(&q){max=max.max((x-y).abs());}
            x=Signal::Symbol(y);
        }
    }
    if max>0.001||serial_error>0.001{return Err(format!("readout parity failure: {max}/{serial_error}").into());}
    cpu.save(&out.join("cpu.synthera"))?;device.save(&out.join("gpu.synthera"))?;
    let mut csv=File::create(out.join("readout.csv"))?;
    writeln!(csv,"cpu_ms,gpu_ms,gpu_init_ms,cpu_bpb,gpu_bpb,max_probability_error,upload_bytes,readback_bytes,dispatches,serial_gpu_ms,serial_init_ms,serial_error,serial_upload,serial_readback,serial_dispatches")?;
    writeln!(csv,"{cpu_ms:.4},{gpu_ms:.4},{init_ms:.4},{:.7},{:.7},{max:.9},{upload},{readback},{dispatches},{serial_ms:.4},{serial_init_ms:.4},{serial_error:.9},{serial_upload},{serial_readback},{serial_dispatches}",
        scores[0].bits/VALID as f64,scores[1].bits/VALID as f64)?;
    println!("CPU {cpu_ms:.3} ms parallel GPU {gpu_ms:.3} ms serial GPU {serial_ms:.3} ms initialization {init_ms:.3} ms parity {max:.9}");
    Ok(())
}
