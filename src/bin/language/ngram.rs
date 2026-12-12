//! Fixed interpolated byte n-grams, evaluated on identical prefixes after neural workers.
use super::*;
use std::collections::{BTreeSet, HashMap};

const ORDERS: usize = 4; // Context lengths 1..4, i.e. bigram through 5-gram.
const START_HISTORY: u64 = (256 << 27) | (256 << 18) | (256 << 9) | 256;

fn mask(k: usize) -> u64 { (1u64 << (9 * k)) - 1 }

fn score(train: &[u8], valid: &[u8]) -> [f64; ORDERS] {
    let mut count: [HashMap<u64, u32>; ORDERS] = std::array::from_fn(|_| HashMap::new());
    let mut total: [HashMap<u64, u32>; ORDERS] = std::array::from_fn(|_| HashMap::new());
    let mut history = START_HISTORY;
    for &byte in train {
        for k in 1..=ORDERS {
            let context = history & mask(k);
            *total[k - 1].entry(context).or_default() += 1;
            *count[k - 1].entry((context << 9) | u64::from(byte)).or_default() += 1;
        }
        history = ((history << 9) | u64::from(byte)) & mask(ORDERS);
    }
    let mut loss = [0.0; ORDERS];
    history = START_HISTORY;
    for &byte in valid {
        let mut p = 0.0;
        for k in 1..=ORDERS {
            let context = history & mask(k);
            let c = f64::from(*count[k - 1].get(&((context << 9) | u64::from(byte))).unwrap_or(&0));
            let n = f64::from(*total[k - 1].get(&context).unwrap_or(&0));
            // Bigram add-one, then fixed 16-count interpolation into each lower order.
            p = if k == 1 { (c + 1.0) / (n + 256.0) }
                else { (c + 16.0 * p) / (n + 16.0) };
            loss[k - 1] -= p.log2();
        }
        history = ((history << 9) | u64::from(byte)) & mask(ORDERS);
    }
    loss.map(|x| x / valid.len() as f64)
}

pub(super) fn run(args:&[String])->Result<()> {
    if args.len()!=3{return Err("references TRAIN_FILE VALID_FILE NEW_DIRECTORY".into());}
    let train=Path::new(&args[0]);let valid=Path::new(&args[1]);
    if train.canonicalize()?==valid.canonicalize()? {return Err("duplicate paths".into());}
    if train.metadata()?.len()>8*1024*1024 || valid.metadata()?.len()>4*1024*1024 {
        return Err("reference caps: 8 MiB training and 4 MiB validation".into());
    }
    benchmark_passages::reject_shared_passages(train,valid)?;
    let data=fs::read(train)?;let dev=fs::read(valid)?;
    let out=Path::new(&args[2]);fs::create_dir(out)?;
    let mut manifest=File::create(out.join("manifest.txt"))?;
    writeln!(manifest,"train_bytes={} train_sha256={} validation_bytes={} validation_sha256={}",
        data.len(),hash::file(train)?,dev.len(),hash::file(valid)?)?;
    write_reference(out,&data,&dev)
}

pub(super) fn write_reference(root:&Path,train:&[u8],valid:&[u8])->Result<()> {
    if train.is_empty() || valid.is_empty(){return Err("empty reference data".into());}
    let clock=Instant::now();
    let [a,b,c,d]=score(train,valid);
    let mut out=File::create(root.join("ngram-baselines.csv"))?;
    writeln!(out,"corpus,trained_bytes,bigram_bpb,trigram_bpb,4gram_bpb,5gram_bpb,wall_seconds")?;
    writeln!(out,"train,{},{a:.6},{b:.6},{c:.6},{d:.6},{:.6}",train.len(),clock.elapsed().as_secs_f64())?;
    console::field("N-gram BPB (2/3/4/5)",format!("{a:.4} / {b:.4} / {c:.4} / {d:.4}"));
    Ok(())
}

pub(super) fn report(root: &Path) -> Result<()> {
    let rows = fs::read_to_string(root.join("results.csv"))?;
    let mut prefixes = BTreeSet::new();
    for line in rows.lines().skip(1) {
        let mut fields = line.split(',');
        let arm = fields.next().ok_or("missing arm")?;
        let bytes: usize = fields.nth(2).ok_or("missing trained bytes")?.parse()?;
        let name = if arm == "mixed" { "mixed" } else { "train" };
        prefixes.insert((name, bytes));
    }
    let valid = fs::read(root.join("validation.txt"))?;
    let mut out = File::create(root.join("ngram-baselines.csv"))?;
    writeln!(out, "corpus,trained_bytes,bigram_bpb,trigram_bpb,4gram_bpb,5gram_bpb,wall_seconds")?;
    for (name, bytes) in prefixes {
        let data = fs::read(root.join(format!("{name}.txt")))?;
        if bytes == 0 || bytes > data.len() || valid.is_empty() {
            return Err("invalid ngram comparison prefix".into());
        }
        let start = Instant::now();
        let [a, b, c, d] = score(&data[..bytes], &valid);
        writeln!(out, "{name},{bytes},{a:.6},{b:.6},{c:.6},{d:.6},{:.6}", start.elapsed().as_secs_f64())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bigram_agrees_with_existing_reference_and_unseen_context_backs_off() {
        let train = b"abcabcabcabc";
        let valid = b"abcxyzabc";
        let result = score(train, valid);
        assert!((result[0] - super::super::bigram(train, valid)).abs() < 1e-12);
        assert!(result.iter().all(|x| x.is_finite() && *x > 0.0));
        assert!(result[2] < result[0]);
        assert_eq!(score(b"", b"abc"), [8.0; ORDERS]);
    }
}
