//! Text interchange at the process boundary. No task or population labels.
use super::*;
use std::collections::{HashSet,BTreeMap};
use synthera::substrate::{Architecture,Credit,Fabric,Rates,Trainer,checkpoint_width};
use std::io::{BufRead, BufReader};

fn read(path: &str) -> Result<Vec<Vec<Signal>>> {
    let input = File::open(path)?;
    if input.metadata()?.len() > 8 * 1024 * 1024 {
        return Err("stream exceeds 8 MiB".into());
    }
    let mut episodes = Vec::new();
    let mut episode = Vec::new();
    let mut count = 0;
    for (n, line) in BufReader::new(input).lines().enumerate() {
        let line = line?;
        let mut fields = line.split_whitespace();
        let Some(kind) = fields.next() else {
            if !episode.is_empty() {
                episodes.push(std::mem::take(&mut episode));
            }
            continue;
        };
        let item = match kind {
            "symbol" => Signal::Symbol(fields.next().ok_or("missing symbol")?.parse()?),
            "frame" => {
                let mut frame = [0.; D];
                for x in &mut frame {
                    *x = fields.next().ok_or("frame requires 16 channels")?.parse()?;
                    if !(-1.0..=1.0).contains(x) {
                        return Err(format!("invalid channel on line {}", n + 1).into());
                    }
                }
                Signal::Channels(frame)
            }
            _ => return Err(format!("unknown signal on line {}", n + 1).into()),
        };
        if fields.next().is_some() {
            return Err(format!("extra values on line {}", n + 1).into());
        }
        count += 1;
        if count > 65536 {
            return Err("limit each pass to 65536 observations".into());
        }
        episode.push(item);
    }
    if !episode.is_empty() {
        episodes.push(episode);
    }
    if episodes.is_empty() {
        return Err("empty signal stream".into());
    }
    Ok(episodes)
}

fn fingerprint(seq: &[Signal]) -> [u8; 32] {
    let mut hash = synthera::hash::Sha256::default();
    for &signal in seq {
        match signal {
            Signal::Symbol(x) => hash.update(&[0, x]),
            Signal::Channels(frame) => {
                hash.update(&[1]);
                for x in frame {
                    hash.update(&if x == 0. { 0f32 } else { x }.to_le_bytes());
                }
            }
            Signal::Start => unreachable!(),
        }
    }
    hash.finalize()
}

pub(super) fn train_stream(args:&[String])->Result<()>{
    if args.len()<3{return Err("train-stream TRAIN VALID NEW_MODEL [PRIOR_MODEL] [--option VALUE ...]".into());}
    let prior=args.get(3).filter(|x|!x.starts_with("--"));
    let options=&args[if prior.is_some(){4}else{3}..];
    let width=if let Some(path)=prior{checkpoint_width(Path::new(path))?}else{
        options.chunks_exact(2).find(|p|p[0]=="--width").map(|p|p[1].parse::<usize>()).transpose()?.unwrap_or(16)
    };
    match width{
        16=>train_width::<16>(args),32=>train_width::<32>(args),64=>train_width::<64>(args),128=>train_width::<128>(args),
        _=>Err("unsupported width; expected 16, 32, 64 or 128".into())
    }
}
fn train_width<const W:usize>(args: &[String]) -> Result<()> {
    if args.len()<3{return Err("train-stream TRAIN VALID NEW_MODEL [PRIOR_MODEL] [--option VALUE ...]".into());}
    let mut pos=3;
    let prior=args.get(pos).filter(|s|!s.starts_with("--"));
    if prior.is_some(){pos+=1;}
    let mut flags=BTreeMap::new();
    let allowed=["--seed","--populations","--eligible","--growth-window","--credit-window","--credit","--horizon","--lr","--reset-shared","--forecast-decode","--encoder-rate","--decoder-rate","--forecast-rate","--recurrent-rate","--router-rate","--width","--relations","--routing","--growth","--smoothing","--forecast-stride","--binding","--factorized","--balanced"];
    if (args.len()-pos)%2!=0{return Err("expected option/value pairs".into());}
    for pair in args[pos..].chunks_exact(2){
        let key=pair[0].as_str();
        if !allowed.contains(&key)||flags.insert(key,pair[1].as_str()).is_some(){return Err(format!("unknown or duplicate stream option {key}").into());}
    }
    let get=|name:&str,default:&'static str|flags.get(name).copied().unwrap_or(default);
    let window:usize=get("--credit-window","32").parse()?;
    let lr:f32=get("--lr","0.4").parse()?;
    if !(1..=256).contains(&window)||!(0.0..=1.0).contains(&lr)||lr==0.{return Err("invalid credit window or learning rate".into());}
    let credit=match get("--credit","full"){
        "full"=>Credit::Full,"local"=>Credit::Local,"shared-local"=>Credit::SharedLocal,"selective"=>Credit::Selective,
        _=>return Err("invalid credit policy".into())
    };
    let horizon=get("--horizon","1").parse()?;
    let reset=get("--reset-shared","0").parse()?;
    let forecast_decode=get("--forecast-decode","0").parse()?;
    let rates=Rates{
        encoder:get("--encoder-rate","1").parse()?,
        decoder:get("--decoder-rate","1").parse()?,
        forecast:get("--forecast-rate","1").parse()?,
        recurrent:get("--recurrent-rate","1").parse()?,
        router:get("--router-rate","1").parse()?,
    };
    let architecture=Architecture{
        relational:match get("--relations","off"){"on"=>true,"off"=>false,_=>return Err("relations must be on or off".into())},
        hierarchical:match get("--routing","flat"){"hierarchical"=>true,"flat"=>false,_=>return Err("invalid routing".into())},
        gradual_growth:match get("--growth","double"){"gradual"=>true,"double"|"mature"=>false,_=>return Err("invalid growth policy".into())},
        mature_growth:get("--growth","double")=="mature",
        binding:match get("--binding","off"){"on"=>true,"off"=>false,_=>return Err("invalid binding option".into())},
        factorized:match get("--factorized","off"){"on"=>true,"off"=>false,_=>return Err("invalid factorization option".into())},
        balanced:match get("--balanced","off"){"on"=>true,"off"=>false,_=>return Err("invalid balance option".into())},
    };
    if prior.is_some() && ["--seed","--populations","--eligible","--growth-window","--width","--relations","--routing","--growth","--binding","--factorized","--balanced"].iter().any(|k|flags.contains_key(*k)){
        return Err("resume inherits architecture settings from the checkpoint".into());
    }
    let smoothing:f32=get("--smoothing","0").parse()?;
    let stride:usize=get("--forecast-stride","1").parse()?;
    let mut trainer=Trainer::<W>::with_policy(credit,horizon)?.with_shared_reset(reset)?.with_forecast_decode(forecast_decode)?.with_rates(rates)?.with_smoothing(smoothing)?.with_forecast_stride(stride)?;
    let train = read(&args[0])?;
    let validation = read(&args[1])?;
    let destination = Path::new(&args[2]);
    if destination.exists() {
        return Err("model destination already exists".into());
    }
    let held: HashSet<_> = validation.iter().map(|s| fingerprint(s)).collect();
    if fs::canonicalize(&args[0])? == fs::canonicalize(&args[1])?
        || train.iter().any(|s| held.contains(&fingerprint(s)))
    {
        return Err("training and validation episodes overlap".into());
    }
    let mut model = if let Some(path) = prior {
        Fabric::<W>::load(Path::new(path))?
    } else {
        Fabric::<W>::with_architecture(Config{
            seed:get("--seed","73").parse()?,
            populations:get("--populations","16").parse()?,
            initial:get("--eligible","2").parse()?,
            growth_window:get("--growth-window","512").parse()?,
            ..Config::default()
        },architecture)?
    };
    println!("width={W} architecture={:?} smoothing={smoothing} forecast_stride={stride}",model.architecture());
    println!("policy credit={} window={window} horizon={horizon} lr={lr} shared_reset={reset} forecast_decode={forecast_decode} rates={rates:?}",
        get("--credit","full"));
    let mut state = model.state();
    let mut pairs = Vec::with_capacity(window);
    let start = Instant::now();
    let mut trained = 0;
    let mut resets=0;
    let mut updates=0;
    for sequence in train {
        state.reset();
        let mut previous = Signal::Start;
        for chunk in sequence.chunks(window) {
            if start.elapsed().as_secs() >= 60 {
                return Err("stream training budget reached".into());
            }
            pairs.clear();
            for &next in chunk {
                pairs.push((std::mem::replace(&mut previous, next), next));
            }
            let loss=trainer.train(&mut model,&mut state,&pairs,lr)?;
            resets+=loss.shared_resets;updates+=loss.population_updates;
            trained += pairs.len();
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let mut loss = 0.;
    let mut squared = 0.;
    let (mut symbols, mut vectors) = (0, 0);
    for sequence in validation {
        state.reset();
        let mut previous = Signal::Start;
        for target in sequence {
            model.observe(&mut state, previous)?;
            match target {
                Signal::Symbol(b) => {
                    symbols += 1;
                    loss -= f64::from(model.symbols(&state)[b as usize].max(1e-30)).log2();
                }
                Signal::Channels(y) => {
                    vectors += 1;
                    for (a, b) in model.channels(&state).into_iter().zip(y) {
                        squared += f64::from(a - b).powi(2);
                    }
                }
                Signal::Start => unreachable!(),
            }
            previous = target;
        }
    }
    model.save(destination)?;
    println!(
        "trained={trained} train_seconds={elapsed:.6} eligible={} parameters={} shared_resets={resets} population_updates={updates}",
        model.eligible(),
        model.parameter_count()
    );
    if symbols > 0 {
        println!(
            "validation_symbols={symbols} bits_per_symbol={:.6}",
            loss / symbols as f64
        );
    }
    if vectors > 0 {
        println!(
            "validation_frames={vectors} rmse={:.6}",
            (squared / (vectors * D) as f64).sqrt()
        );
    }
    Ok(())
}

pub(super) fn predict(args: &[String]) -> Result<()> {
    if args.len() != 2 {
        return Err("predict-stream MODEL INPUT".into());
    }
    match checkpoint_width(Path::new(&args[0]))?{
        16=>predict_width::<16>(args),32=>predict_width::<32>(args),64=>predict_width::<64>(args),128=>predict_width::<128>(args),
        _=>Err("unsupported width".into())
    }
}
fn predict_width<const W:usize>(args:&[String])->Result<()>{
    let model=Fabric::<W>::load(Path::new(&args[0]))?;
    let mut state = model.state();
    for episode in read(&args[1])? {
        state.reset();
        model.observe(&mut state, Signal::Start)?;
        for x in episode {
            model.observe(&mut state, x)?;
        }
        let p = model.symbols(&state);
        let (symbol, confidence) = p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        println!(
            "symbol={symbol} probability={confidence:.6} frame={:?}",
            model.channels(&state)
        );
    }
    Ok(())
}


pub(super) fn generate(path:&str,prompt:&str)->Result<()>{
    match checkpoint_width(Path::new(path))?{
        16=>generate_width::<16>(path,prompt),32=>generate_width::<32>(path,prompt),
        64=>generate_width::<64>(path,prompt),128=>generate_width::<128>(path,prompt),
        _=>Err("unsupported width".into())
    }
}
fn generate_width<const W:usize>(path:&str,prompt:&str)->Result<()>{
    let net=Fabric::<W>::load(Path::new(path))?;
    let mut s=net.state();
    net.observe(&mut s,Signal::Start)?;
    for b in prompt.bytes(){net.observe(&mut s,Signal::Symbol(b))?;}
    let mut result=Vec::new();
    for _ in 0..256{
        let p=net.symbols(&s);
        let byte=p.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap().0 as u8;
        result.push(byte);net.observe(&mut s,Signal::Symbol(byte))?;
    }
    println!("{:?}",String::from_utf8_lossy(&result));Ok(())
}
