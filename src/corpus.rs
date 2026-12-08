//! Reproducible, standard-library corpus preparation with independent train/validation/test splits.
use std::collections::BTreeMap;
use std::fs::{self,File};
use std::io::Write;
use std::path::{Path,PathBuf};
use crate::{hash,net,Result};

const MIB: u64=1024*1024;

#[derive(Clone,Debug)]
pub struct DownloadOptions {
    pub dataset: String,
    pub directory: PathBuf,
    pub max_train_mib: Option<u64>,
}

#[derive(Clone,Debug,PartialEq,Eq)]
struct Entry {
    source: String,
    size: u64,
    checksum: String,
    cap: Option<u64>,
}
fn entries(root: &Path) -> Result<BTreeMap<String,Entry>> {
    let mut all=BTreeMap::new();
    let file=root.join("manifest.tsv");
    if !file.exists() {return Ok(all);}
    let content=fs::read_to_string(file)?;
    for line in content.lines().skip(1) {
        let parts: Vec<_>=line.split('\t').collect();
        if parts.len()!=5 || !parts[2].chars().all(|c|c.is_ascii_digit()) {continue;}
        let Ok(size)=parts[2].parse::<u64>() else {continue};
        let cap=if parts[4]=="full" {None}
            else {Some(parts[4].parse::<u64>()?)};
        all.insert(parts[0].into(),Entry {
            source:parts[1].into(),size,checksum:parts[3].into(),cap,
        });
    }
    Ok(all)
}
fn save_manifest(root: &Path, all: &BTreeMap<String,Entry>) -> Result<()> {
    let path=root.join("manifest.tsv");
    let stage=root.join("manifest.tsv.new");
    let mut output=File::create(&stage)?;
    writeln!(output,"# path\tsource\tbytes\tsha256\tlimit_bytes")?;
    for (key,v) in all {
        writeln!(output,"{key}\t{}\t{}\t{}\t{}",v.source,v.size,v.checksum,
            v.cap.map(|n|n.to_string()).unwrap_or_else(||"full".into()))?;
    }
    output.sync_all()?;
    if path.exists() {fs::remove_file(&path)?;}
    fs::rename(stage,path)?;
    Ok(())
}
type Source = (&'static str, &'static str, &'static str);

fn dataset_specs(kind: &str) -> Result<Vec<Source>> {
    const W103: [Source;3] = [
        ("train","wikitext103.txt","https://huggingface.co/datasets/segyges/wikitext-103/resolve/main/wiki.train.raw"),
        ("validation","wikitext103.txt","https://huggingface.co/datasets/segyges/wikitext-103/resolve/main/wiki.valid.raw"),
        ("test","wikitext103.txt","https://huggingface.co/datasets/segyges/wikitext-103/resolve/main/wiki.test.raw"),
    ];
    const W2: [Source;3] = [
        ("train","wikitext2.txt","https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"),
        ("validation","wikitext2.txt","https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt"),
        ("test","wikitext2.txt","https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"),
    ];
    const TINY: [Source;2] = [
        ("train","tinystories-v2.txt","https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-train.txt"),
        ("validation","tinystories-v2.txt","https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-valid.txt"),
    ];
    Ok(match kind {
        "wikitext2" => W2.to_vec(),
        "wikitext103" => W103.to_vec(),
        "tinystories" => TINY.to_vec(),
        "all" => W103.iter().chain(TINY.iter()).copied().collect(),
        _ => return Err("dataset must be wikitext2, wikitext103, tinystories, or all".into()),
    })
}
fn cap(opts:&DownloadOptions)->Result<Option<u64>> {
    match opts.max_train_mib {
        Some(0)=>Err("train limit must be at least 1 MiB".into()),
        Some(v)=>Ok(Some(v.checked_mul(MIB).ok_or("train cap overflow")?)),
        None=>Ok(None),
    }
}
/// A held-out split that can be prepared without fetching training data.
#[derive(Clone, Copy, Debug)]
pub enum HoldoutSplit {
    Validation,
    Test,
}

impl HoldoutSplit {
    fn directory(self) -> &'static str {
        match self {
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

pub fn prepare(opts: &DownloadOptions, report: impl FnMut(&str) -> Result<()>) -> Result<()> {
    prepare_selected(opts, None, report)
}

/// Fetch or verify only the requested held-out split using the existing
/// corpus downloader, source list, and manifest checks.
pub fn prepare_holdout(
    opts: &DownloadOptions,
    split: HoldoutSplit,
    report: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    prepare_selected(opts, Some(split), report)
}

/// Check an existing held-out corpus against the local manifest, without
/// changing any files or invoking the downloader.
pub fn verify_holdout(
    opts: &DownloadOptions,
    split: HoldoutSplit,
    mut report: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    let sources = selected_sources(opts, Some(split))?;
    let root = &opts.directory;
    let manifest = entries(root)?;
    for (split, name, url) in sources {
        let relative = format!("{split}/{name}");
        if let Some(issue) = cache_issue(&root.join(&relative), manifest.get(&relative), url, None)? {
            return Err(format!("{relative}: {issue}").into());
        }
        report(&format!("Verified cached file: {relative}"))?;
    }
    Ok(())
}

fn selected_sources(opts: &DownloadOptions, selected: Option<HoldoutSplit>) -> Result<Vec<Source>> {
    let mut sources = dataset_specs(&opts.dataset)?;
    if let Some(split) = selected {
        if opts.max_train_mib.is_some() {
            return Err("--max-train-mib cannot be combined with --split".into());
        }
        let split = split.directory();
        sources.retain(|(candidate, _, _)| *candidate == split);
        if sources.is_empty() {
            return Err(format!("dataset {} has no {split} split", opts.dataset).into());
        }
    }
    Ok(sources)
}

// A cache mismatch can be repaired by preparation, but read-only verification
// must report it. Keep provenance, extent and hash checks identical.
fn cache_issue(
    target: &Path,
    entry: Option<&Entry>,
    url: &str,
    limit: Option<u64>,
) -> Result<Option<&'static str>> {
    let Some(info) = entry else {
        return Ok(Some("missing manifest entry"));
    };
    if info.source != url || info.cap != limit {
        return Ok(Some("manifest source or download limit mismatch"));
    }
    if !target.is_file() {
        return Ok(Some("missing corpus file or not a regular file"));
    }
    if info.size == 0 || target.metadata()?.len() != info.size {
        return Ok(Some("corpus byte length mismatch or empty corpus"));
    }
    if hash::file(target)? != info.checksum {
        return Ok(Some("corpus SHA-256 mismatch"));
    }
    Ok(None)
}

fn prepare_selected(
    opts: &DownloadOptions,
    selected: Option<HoldoutSplit>,
    mut report: impl FnMut(&str) -> Result<()>,
) -> Result<()> {
    let sources = selected_sources(opts, selected)?;
    let train_limit = cap(opts)?;
    fs::create_dir_all(&opts.directory)?;
    let root=&opts.directory;
    let mut manifest=entries(root)?;
    for (split,name,url) in sources {
        let relative=format!("{split}/{name}");
        let target=root.join(&relative);
        let limit=if split=="train" {train_limit} else {None};
        let previous=manifest.get(&relative);
        if let Some(info) = previous {
            if cache_issue(&target, Some(info), url, limit)?.is_none() {
                report(&format!(
                    "Verified cached file: {relative} ({:.1} MiB)",
                    info.size as f64 / MIB as f64
                ))?;
                continue;
            }
        }
        report(&format!("Downloading {relative} from {url}"))?;
        let mut last=0;
        net::download(url,&target,limit,|done,total| {
            if done.saturating_sub(last)>=4*MIB || total.is_some_and(|t|done>=t) {
                report(&format!("{relative}: {:.1} MiB{}",done as f64/MIB as f64,
                    total.map(|t|format!(" / {:.1} MiB",t as f64/MIB as f64))
                        .unwrap_or_default()))?;
                last=done;
            } else {
                // A no-op callback would prevent timely cancellation in the GUI.
                report("")?;
            }
            Ok(())
        })?;
        let len=target.metadata()?.len();
        if len==0 {return Err(format!("zero length corpus: {relative}").into());}
        let checksum=hash::file(&target)?;
        manifest.insert(relative.clone(),Entry {
            source:url.into(),size:len,checksum,cap:limit,
        });
        save_manifest(root,&manifest)?;
        report(&format!("Saved {relative}: {:.1} MiB",len as f64/MIB as f64))?;
    }
    if let Some(split) = selected {
        report(&format!(
            "Held-out {} corpus ready: {}",
            split.directory(),
            opts.directory.join(split.directory()).display()
        ))?;
    } else {
        report("Corpora ready. Train with data/train; evaluate with data/validation.")?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn datasets_have_isolated_splits() {
        for name in ["all","wikitext2","wikitext103","tinystories"] {
            let sources=dataset_specs(name).unwrap();
            assert!(sources.iter().any(|(split,_,_)|*split=="train"));
            assert!(sources.iter().any(|(split,_,_)|*split=="validation"));
            assert!(sources.iter().all(|(_,_,u)|u.starts_with("https://")));
        }
        assert!(dataset_specs("invalid").is_err());
        assert!(cap(&DownloadOptions{dataset:"all".into(),directory:"data".into(),
            max_train_mib:Some(0)}).is_err());
    }
    #[test]
    fn manifest_roundtrip() {
        let dir=std::env::temp_dir().join(format!("synthera-manifest-{}",std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut map=BTreeMap::new();
        map.insert("train/a.txt".into(),Entry{
            source:"https://test.example/a".into(),size:123,checksum:"abcd".into(),cap:Some(16),
        });
        save_manifest(&dir,&map).unwrap();
        assert_eq!(entries(&dir).unwrap(),map);
        fs::remove_dir_all(dir).unwrap();
    }
}
