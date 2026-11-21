//! Rust-only dataset acquisition: validated, streamed and isolated by split.
//! No Python runtime, subprocess or external download utility.
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use crate::Result;

const BLOCK: usize = 1024 * 1024;
const WIKI_BASE: &str = "https://s3.amazonaws.com/research.metamind.io/wikitext/";
const TINY_BASE: &str = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/";
const WIKI2_SHA: &str = "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11";
const WIKI103_SHA: &str = "91c00ae287f0d699e18605c84afc9e45c192bc6b7797ff8837e5474655a33794";

#[derive(Clone, Debug)]
pub struct DownloadOptions {
    pub dataset: String,
    pub directory: PathBuf,
    pub max_train_mib: Option<u64>,
}

#[derive(Default, Serialize, Deserialize)]
struct Manifest {
    schema: u32,
    files: BTreeMap<String, Entry>,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    source: String,
    license: String,
    size_bytes: u64,
    sha256: String,
    limit_bytes: Option<u64>,
}

fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut sha = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 { break; }
        sha.update(&buffer[..n]);
    }
    Ok(format!("{:x}", sha.finalize()))
}

fn write_manifest(path: &Path, manifest: &Manifest) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    let mut file = File::create(&tmp)?;
    serde_json::to_writer_pretty(&mut file, manifest)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    replace(&tmp, path)?;
    Ok(())
}

fn replace(partial: &Path, final_path: &Path) -> Result<()> {
    if final_path.exists() { fs::remove_file(final_path)?; }
    fs::rename(partial, final_path)?;
    Ok(())
}

fn record(
    root: &Path, manifest: &mut Manifest, output: &Path,
    source: &str, license: &str, cap: Option<u64>,
) -> Result<()> {
    let key = output.strip_prefix(root)?.to_string_lossy().replace('\\', "/");
    manifest.files.insert(key, Entry {
        source: source.into(), license: license.into(),
        size_bytes: output.metadata()?.len(), sha256: sha256(output)?,
        limit_bytes: cap,
    });
    write_manifest(&root.join("manifest.json"), manifest)
}

fn valid_existing(
    root: &Path, manifest: &Manifest, path: &Path,
    source: &str, cap: Option<u64>,
) -> Result<bool> {
    let key = path.strip_prefix(root)?.to_string_lossy().replace('\\', "/");
    let Some(entry) = manifest.files.get(&key) else { return Ok(false); };
    Ok(entry.source == source && entry.limit_bytes == cap && path.is_file()
        && path.metadata()?.len() == entry.size_bytes && sha256(path)? == entry.sha256)
}

fn request(
    url: &str, file: &Path, expected_len: Option<u64>,
    expected_sha: Option<&str>, cap: Option<u64>, report: &mut impl FnMut(&str),
) -> Result<()> {
    if file.exists() && expected_len == Some(file.metadata()?.len())
        && expected_sha.is_some_and(|hash| sha256(file).ok().as_deref() == Some(hash)) {
        return Ok(());
    }
    let part = file.with_extension("part");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(20))
        .timeout_read(Duration::from_secs(90))
        .build();
    for attempt in 0..4 {
        let mut offset = part.metadata().map(|m| m.len()).unwrap_or(0);
        if let Some(limit) = cap {
            if offset >= limit {
                // A capped, locally complete prefix needs no further transfer.
                if offset > limit {
                    let file = OpenOptions::new().write(true).open(&part)?;
                    file.set_len(limit)?;
                }
                replace(&part, file)?;
                return Ok(());
            }
        }
        let mut call = agent.get(url).set("Accept-Encoding", "identity")
            .set("User-Agent", "Synthera-Rust-Corpus/1.0");
        if offset != 0 {
            call = call.set("Range", &format!("bytes={offset}-"));
        }
        let response = match call.call() {
            Ok(r) => r,
            Err(err) => {
                report(&format!("Network attempt {}/4: {err}", attempt + 1));
                thread::sleep(Duration::from_millis(500 * (attempt + 1) as u64));
                continue;
            }
        };
        let status = response.status();
        let (append, total) = if offset > 0 && status == 206 {
            let range = response.header("Content-Range").unwrap_or_default();
            let prefix = format!("bytes {offset}-");
            if !range.starts_with(&prefix) {
                return Err(format!("invalid resume range: {range}").into());
            }
            let length = range.split('/').nth(1).and_then(|n| n.parse::<u64>().ok());
            (true, length)
        } else if status == 200 {
            offset = 0;
            (false, response.header("Content-Length").and_then(|x| x.parse::<u64>().ok()))
        } else {
            return Err(format!("unexpected HTTP response {status} for {url}").into());
        };
        let mut out = OpenOptions::new().create(true).write(true)
            .append(append).truncate(!append).open(&part)?;
        let mut stream = response.into_reader();
        let mut buf = [0u8; 64 * 1024];
        let mut transferred = offset;
        let mut last_log = offset;
        let mut failed = None;
        loop {
            let len = cap.map(|limit| limit.saturating_sub(transferred).min(buf.len() as u64) as usize)
                .unwrap_or(buf.len());
            if len == 0 { break; }
            match stream.read(&mut buf[..len]) {
                Ok(0) => break,
                Ok(n) => {
                    out.write_all(&buf[..n])?;
                    transferred += n as u64;
                    if transferred.saturating_sub(last_log) >= 8 * BLOCK as u64 {
                        report(&format!("{}: {:.1} MiB", file.display(), transferred as f64 / BLOCK as f64));
                        last_log = transferred;
                    }
                }
                Err(err) => { failed = Some(err); break; }
            }
        }
        out.flush()?;
        drop(out);
        let required = cap.map(|n| total.map(|t| t.min(n)).unwrap_or(n))
            .or(total).or(expected_len);
        if let Some(err) = failed {
            report(&format!("Interrupted transfer (attempt {}): {err}", attempt + 1));
            continue;
        }
        if let Some(required) = required {
            if transferred < required {
                report(&format!("Incomplete transfer ({transferred} / {required} bytes); retrying"));
                continue;
            }
        }
        if let Some(len) = expected_len {
            if transferred != len {
                return Err(format!("archive length mismatch: {transferred} != {len}").into());
            }
        }
        if let Some(expected) = expected_sha {
            if sha256(&part)? != expected {
                fs::remove_file(&part)?;
                return Err(format!("SHA256 verification failed for {}", file.display()).into());
            }
        }
        replace(&part, file)?;
        return Ok(());
    }
    Err(format!("failed to download {url} after 4 attempts").into())
}

fn extract_split(
    zip: &mut zip::ZipArchive<File>, member: &str, out: &Path, cap: Option<u64>,
) -> Result<()> {
    let mut input = zip.by_name(member)?;
    if let Some(parent) = out.parent() { fs::create_dir_all(parent)?; }
    let part = out.with_extension("part");
    let result = (|| -> Result<()> {
        let mut output = File::create(&part)?;
        match cap {
            Some(limit) => {
                io::copy(&mut (&mut input).take(limit), &mut output)?;
            }
            None => { io::copy(&mut input, &mut output)?; }
        }
        output.sync_all()?;
        if output.metadata()?.len() == 0 { return Err("archive member has zero bytes".into()); }
        replace(&part, out)
    })();
    if result.is_err() { let _ = fs::remove_file(part); }
    result
}

fn wiki(
    root: &Path, manifest: &mut Manifest, version: &str, archive: &str,
    len: u64, hash: &str, cap: Option<u64>, report: &mut impl FnMut(&str),
) -> Result<()> {
    let url = format!("{WIKI_BASE}{archive}");
    let name = format!("wikitext{version}.txt");
    let mut pending = Vec::new();
    for (split, archive_split) in [("train", "train"), ("validation", "valid"), ("test", "test")] {
        let target = root.join(split).join(&name);
        let limit = if split == "train" { cap } else { None };
        if !valid_existing(root, manifest, &target, &url, limit)? {
            pending.push((split, archive_split, target, limit));
        }
    }
    if pending.is_empty() { report(&format!("WikiText-{version}: already verified")); return Ok(()); }
    let cache = root.join(".cache").join(archive);
    fs::create_dir_all(cache.parent().ok_or("invalid cache path")?)?;
    report(&format!("Downloading WikiText-{version} ({len} compressed bytes)"));
    request(&url, &cache, Some(len), Some(hash), None, report)?;
    let mut zipped = zip::ZipArchive::new(File::open(&cache)?)?;
    for (split, inside, target, limit) in pending {
        let member = format!("wikitext-{version}-raw/wiki.{inside}.raw");
        report(&format!("Extracting {split}: {member}"));
        extract_split(&mut zipped, &member, &target, limit)?;
        record(root, manifest, &target, &url, "CC-BY-SA-4.0", limit)?;
    }
    fs::remove_file(cache)?;
    Ok(())
}

fn tiny(
    root: &Path, manifest: &mut Manifest, cap: Option<u64>,
    report: &mut impl FnMut(&str),
) -> Result<()> {
    for (split, filename) in [
        ("train", "TinyStoriesV2-GPT4-train.txt"),
        ("validation", "TinyStoriesV2-GPT4-valid.txt"),
    ] {
        let url = format!("{TINY_BASE}{filename}");
        let target = root.join(split).join("tinystories-v2.txt");
        let limit = if split == "train" { cap } else { None };
        if valid_existing(root, manifest, &target, &url, limit)? {
            report(&format!("TinyStories {split}: already verified"));
            continue;
        }
        fs::create_dir_all(target.parent().ok_or("invalid dataset path")?)?;
        report(&format!("Downloading TinyStories {split}"));
        request(&url, &target, None, None, limit, report)?;
        record(root, manifest, &target, &url, "CDLA-Sharing-1.0", limit)?;
    }
    Ok(())
}

pub fn prepare(options: &DownloadOptions, mut report: impl FnMut(&str)) -> Result<()> {
    let datasets: &[&str] = match options.dataset.as_str() {
        "wikitext2" => &["wikitext2"],
        "wikitext103" => &["wikitext103"],
        "tinystories" => &["tinystories"],
        "all" => &["wikitext103", "tinystories"],
        _ => return Err("dataset must be wikitext2, wikitext103, tinystories or all".into()),
    };
    let cap = options.max_train_mib.map(|m| m.checked_mul(BLOCK as u64).ok_or("train cap overflow"))
        .transpose()?;
    if options.max_train_mib == Some(0) { return Err("train limit must be at least 1 MiB".into()); }
    let root = options.directory.as_path();
    fs::create_dir_all(root)?;
    let manifest_path = root.join("manifest.json");
    let mut manifest: Manifest = if manifest_path.exists() {
        serde_json::from_reader(File::open(&manifest_path)?)?
    } else { Manifest { schema: 1, ..Manifest::default() } };
    if manifest.schema != 1 { return Err("unsupported manifest schema".into()); }
    for name in datasets {
        match *name {
            "wikitext2" => wiki(root, &mut manifest, "2", "wikitext-2-raw-v1.zip",
                4_721_645, WIKI2_SHA, cap, &mut report)?,
            "wikitext103" => wiki(root, &mut manifest, "103", "wikitext-103-raw-v1.zip",
                191_984_949, WIKI103_SHA, cap, &mut report)?,
            "tinystories" => tiny(root, &mut manifest, cap, &mut report)?,
            _ => unreachable!(),
        }
    }
    report("Corpus ready: use data/train for training and data/validation for evaluation");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dataset_names_and_invalid_limits() {
        let path = std::env::temp_dir().join("synthera-test-nonexistent");
        for key in ["wikitext-103", "", "alll"] {
            assert!(prepare(&DownloadOptions {
                dataset: key.into(), directory: path.clone(), max_train_mib: Some(1)
            }, |_| {}).is_err());
        }
        assert!(prepare(&DownloadOptions {
            dataset: "all".into(), directory: path, max_train_mib: Some(0)
        }, |_| {}).is_err());
    }
    #[test]
    fn verifies_digest() {
        let path = std::env::temp_dir().join(format!("synthera-hash-{}", std::process::id()));
        fs::write(&path, b"test").unwrap();
        assert_eq!(sha256(&path).unwrap(),
            "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08");
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn zip_respects_train_cap() {
        let root = std::env::temp_dir().join(format!("synthera-zip-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let archive = root.join("fixture.zip");
        {
            let mut writer = zip::ZipWriter::new(File::create(&archive).unwrap());
            writer.start_file("wikitext-2-raw/wiki.train.raw",
                zip::write::SimpleFileOptions::default()).unwrap();
            writer.write_all(b"abcdefghijklmnop").unwrap();
            writer.finish().unwrap();
        }
        let mut zipped = zip::ZipArchive::new(File::open(&archive).unwrap()).unwrap();
        let output = root.join("train").join("sample.txt");
        extract_split(&mut zipped, "wikitext-2-raw/wiki.train.raw", &output, Some(5)).unwrap();
        assert_eq!(fs::read(&output).unwrap(), b"abcde");
        fs::remove_dir_all(root).unwrap();
    }
}
