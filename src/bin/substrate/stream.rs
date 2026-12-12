//! Text interchange at the process boundary. No task or population labels.
use super::*;
use std::collections::HashSet;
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

pub(super) fn train_stream(args: &[String]) -> Result<()> {
    if !matches!(args.len(), 3 | 4) {
        return Err("train-stream TRAIN VALID NEW_MODEL [PRIOR_MODEL]".into());
    }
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
    let mut model = if let Some(path) = args.get(3) {
        Network::load(Path::new(path))?
    } else {
        Network::new(Config::default())?
    };
    let mut trainer = Learner::default();
    let mut state = model.state();
    let mut pairs = Vec::with_capacity(LEN);
    let start = Instant::now();
    let mut trained = 0;
    for sequence in train {
        state.reset();
        let mut previous = Signal::Start;
        for chunk in sequence.chunks(LEN) {
            if start.elapsed().as_secs() >= 60 {
                return Err("stream training budget reached".into());
            }
            pairs.clear();
            for &next in chunk {
                pairs.push((std::mem::replace(&mut previous, next), next));
            }
            trainer.train(&mut model, &mut state, &pairs, RATE)?;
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
        "trained={trained} train_seconds={elapsed:.6} eligible={} parameters={}",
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
    let model = Network::load(Path::new(&args[0]))?;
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
