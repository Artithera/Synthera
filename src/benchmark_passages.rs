//! Optional exact-passage audit for the benchmark split.
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use synthera::{train::corpus_files, Result};

const BLOCK: usize = 512;
const MAX_ANCHORS: usize = 65_536;
const BASE: u64 = 257;

#[derive(Clone, Copy)]
struct Anchor {
    file: usize,
    offset: u64,
}

type Index = HashMap<u64, Vec<Anchor>>;

fn roll(hash: u64, old: u8, new: u8, high: u64) -> u64 {
    hash.wrapping_sub(u64::from(old).wrapping_mul(high))
        .wrapping_mul(BASE)
        .wrapping_add(u64::from(new))
}

fn fingerprint(block: &[u8; BLOCK]) -> u64 {
    block.iter().fold(0, |h, &new| roll(h, 0, new, 0))
}

fn anchors(files: &[PathBuf], limit: usize) -> Result<Index> {
    let mut index = Index::new();
    let mut count = 0;
    let mut block = [0; BLOCK];
    for (file, path) in files.iter().enumerate() {
        let mut reader = BufReader::new(File::open(path)?);
        let mut offset = 0;
        loop {
            match reader.read_exact(&mut block) {
                Ok(()) => {}
                Err(err) if err.kind() == ErrorKind::UnexpectedEof => break,
                Err(err) => return Err(err.into()),
            }
            if count == limit {
                return Err(format!(
                    "benchmark passage audit exceeds the {limit}-anchor limit; use a smaller held-out split"
                )
                .into());
            }
            index
                .entry(fingerprint(&block))
                .or_default()
                .push(Anchor { file, offset });
            count += 1;
            offset += BLOCK as u64;
        }
    }
    Ok(index)
}

// Fingerprints propose candidates only. Compare every byte before reporting a
// match, including for collisions and when the training ring wraps.
fn agrees(path: &Path, offset: u64, window: &[u8; BLOCK], head: usize) -> Result<bool> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut block = [0; BLOCK];
    file.read_exact(&mut block)?;
    Ok(window[head..] == block[..BLOCK - head] && window[..head] == block[BLOCK - head..])
}

pub fn reject_shared_passages(train: &Path, heldout: &Path) -> Result<()> {
    let heldout_files = corpus_files(heldout)?;
    let index = anchors(&heldout_files, MAX_ANCHORS)?;
    if index.is_empty() {
        return Ok(());
    }
    let high = BASE.wrapping_pow((BLOCK - 1) as u32);
    let mut chunk = [0; 32 * 1024];
    for path in corpus_files(train)? {
        let mut file = File::open(&path)?;
        let mut window = [0; BLOCK];
        let (mut head, mut total, mut hash) = (0, 0_u64, 0_u64);
        loop {
            let n = match file.read(&mut chunk) {
                Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                result => result?,
            };
            if n == 0 {
                break;
            }
            for &byte in &chunk[..n] {
                hash = roll(hash, window[head], byte, high);
                window[head] = byte;
                head = (head + 1) % BLOCK;
                total += 1;
                if total < BLOCK as u64 {
                    continue;
                }
                if let Some(candidates) = index.get(&hash) {
                    for entry in candidates {
                        let heldout_path = &heldout_files[entry.file];
                        if agrees(heldout_path, entry.offset, &window, head)? {
                            return Err(format!(
                                "benchmark split overlap: training file {} at byte {} and held-out file {} at byte {} share a {BLOCK}-byte passage",
                                path.display(),
                                total - BLOCK as u64,
                                heldout_path.display(),
                                entry.offset
                            )
                            .into());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_limit_fails_closed_and_candidates_require_equal_bytes() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "synthera-benchmark-passage-limit-{}",
            std::process::id()
        ));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = Cleanup(path.clone());
        let block = std::array::from_fn(|i| (i % 251) as u8);
        std::io::Write::write_all(&mut file, &block)?;
        std::io::Write::write_all(&mut file, &block)?;
        std::io::Write::write_all(&mut file, &[0])?;
        drop(file);

        let files = [path];
        let limited = anchors(&files, 1);
        assert!(matches!(limited, Err(e) if e.to_string().contains("1-anchor limit")));
        let full = anchors(&files, 2)?;
        assert_eq!(full[&fingerprint(&block)].len(), 2);
        let mut wrapped = block;
        wrapped.rotate_right(17);
        assert!(agrees(&files[0], BLOCK as u64, &wrapped, 17)?);
        wrapped[17] ^= 1;
        assert!(!agrees(&files[0], BLOCK as u64, &wrapped, 17)?);
        Ok(())
    }
}
