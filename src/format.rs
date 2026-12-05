//! Versioned, checksummed, single-file portable checkpoint format.
//! Inactive groups are seekable without materializing the rest of the model.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write, BufWriter};
use std::path::Path;

use crate::model::{validate_routing_interval, Config, Group, Model, INPUTS, VOCAB};
use crate::Result;

const MAGIC_V3: &[u8; 8] = b"SYNTHR03";
const MAGIC_V4: &[u8; 8] = b"SYNTHR04";
const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;
const MAX_FILE: u64 = 8 * 1024 * 1024 * 1024;

fn hash(bytes: &[u8], state: &mut u64) {
    for b in bytes { *state = (*state ^ *b as u64).wrapping_mul(FNV_PRIME); }
}

struct HashedWriter<W: Write> { writer: W, checksum: u64 }

impl<W: Write> HashedWriter<W> {
    fn new(writer: W) -> Self { Self { writer, checksum: FNV_OFFSET } }
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.writer.write_all(bytes)?;
        hash(bytes, &mut self.checksum);
        Ok(())
    }
    fn u32(&mut self, x: u32) -> Result<()> { self.put(&x.to_le_bytes()) }
    fn u64(&mut self, x: u64) -> Result<()> { self.put(&x.to_le_bytes()) }
    fn floats(&mut self, xs: &[f32]) -> Result<()> {
        for &x in xs {
            if !x.is_finite() { return Err("cannot checkpoint nonfinite parameters".into()); }
            self.put(&x.to_le_bytes())?;
        }
        Ok(())
    }
}

struct HashedReader<'a> { file: &'a mut File, checksum: u64 }

impl<'a> HashedReader<'a> {
    fn new(file: &'a mut File) -> Self { Self { file, checksum: FNV_OFFSET } }
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0u8; N];
        self.file.read_exact(&mut bytes)?;
        hash(&bytes, &mut self.checksum);
        Ok(bytes)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take()?)) }
    fn float(&mut self) -> Result<f32> {
        let x = f32::from_le_bytes(self.take()?);
        if !x.is_finite() { return Err("checkpoint contains nonfinite weights".into()); }
        Ok(x)
    }
}

pub(crate) struct Header {
    pub file: File,
    pub config: Config,
    pub route_every: Option<usize>,
    pub router: Vec<f32>,
    pub bias: [f32; VOCAB],
    pub trained_bytes: u64,
    pub group_offset: u64,
    pub file_bytes: u64,
}

pub(crate) fn open(path: &Path) -> Result<Header> {
    let mut file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    if file_bytes > MAX_FILE { return Err("checkpoint exceeds 8 GiB safety cap".into()); }
    let mut reader = HashedReader::new(&mut file);
    let magic = reader.take::<8>()?;
    let version = reader.u32()?;
    let separate_routing = match (&magic, version) {
        (MAGIC_V3, 3) => false,
        (MAGIC_V4, 4) => true,
        _ => return Err("unsupported Synthera checkpoint version".into()),
    };
    let config = Config {
        groups: reader.u32()? as usize,
        active: reader.u32()? as usize,
        width: reader.u32()? as usize,
        chunk: reader.u32()? as usize,
        seed: reader.u64()?,
    };
    config.validate()?;
    let trained_bytes = reader.u64()?;
    let route_every = if separate_routing {
        let bytes = reader.u32()? as usize;
        validate_routing_interval(bytes)?;
        Some(bytes)
    } else {
        None
    };
    let mut bias = [0.0f32; VOCAB];
    for v in &mut bias { *v = reader.float()?; }
    let mut router = vec![0.0f32; INPUTS * config.groups];
    for v in &mut router { *v = reader.float()?; }
    let group_offset = 8 + 4 + 4 * 4 + 8 + 8 + u64::from(separate_routing) * 4
        + (VOCAB + INPUTS * config.groups) as u64 * 4;
    let group_bytes = (Group::floats(config.width) as u64)
        .checked_mul(4).and_then(|x| x.checked_mul(config.groups as u64))
        .ok_or("checkpoint dimensions overflow")?;
    let expected = group_offset.checked_add(group_bytes)
        .and_then(|x| x.checked_add(8)).ok_or("checkpoint length overflow")?;
    if expected != file_bytes { return Err("checkpoint length does not match dimensions".into()); }
    let mut remaining = group_bytes;
    let mut buffer = [0u8; 65536];
    while remaining != 0 {
        let size = remaining.min(buffer.len() as u64) as usize;
        reader.file.read_exact(&mut buffer[..size])?;
        hash(&buffer[..size], &mut reader.checksum);
        remaining -= size as u64;
    }
    let checksum = reader.checksum;
    let mut tail = [0u8; 8];
    reader.file.read_exact(&mut tail)?;
    if checksum != u64::from_le_bytes(tail) {
        return Err("Synthera checkpoint checksum mismatch".into());
    }
    Ok(Header { file, config, route_every, router, bias, trained_bytes, group_offset, file_bytes })
}

pub(crate) fn read_group(
    file: &mut File,
    config: &Config,
    start: u64,
    index: usize,
) -> Result<Group> {
    let mut group = Group::zero(config.width);
    read_group_into(file, config, start, index, &mut group)?;
    Ok(group)
}

pub(crate) fn read_group_into(
    file: &mut File,
    config: &Config,
    start: u64,
    index: usize,
    group: &mut Group,
) -> Result<()> {
    if index >= config.groups {
        return Err("invalid group index".into());
    }
    let offset = start + (index as u64) * (Group::floats(config.width) as u64) * 4;
    file.seek(SeekFrom::Start(offset))?;
    // Read bounded blocks instead of issuing one file read per weight.
    let mut buffer = [0u8; 8192];
    for array in group.arrays_mut() {
        read_group_array(file, array, &mut buffer)?;
    }
    Ok(())
}

fn read_group_array(
    reader: &mut impl Read,
    weights: &mut [f32],
    buffer: &mut [u8; 8192],
) -> Result<()> {
    for chunk in weights.chunks_mut(buffer.len() / 4) {
        let bytes = &mut buffer[..chunk.len() * 4];
        reader.read_exact(bytes)?;
        for (x, bytes) in chunk.iter_mut().zip(bytes.chunks_exact(4)) {
            let value = f32::from_le_bytes(bytes.try_into().expect("four bytes per weight"));
            if !value.is_finite() {
                return Err("nonfinite group weight in checkpoint".into());
            }
            *x = value;
        }
    }
    Ok(())
}

pub(crate) fn save(model: &Model, path: &Path) -> Result<()> {
    model.config.validate()?;
    if path.exists() { return Err("refusing to overwrite an existing model file".into()); }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() { fs::create_dir_all(parent)?; }
    }
    let tmp = path.with_extension(format!("synthera.{}.tmp", std::process::id()));
    let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| -> Result<()> {
        {
            let mut writer = HashedWriter::new(BufWriter::new(&mut file));
            if model.route_every.is_some() {
                writer.put(MAGIC_V4)?;
                writer.u32(4)?;
            } else {
                writer.put(MAGIC_V3)?;
                writer.u32(3)?;
            }
            writer.u32(model.config.groups as u32)?;
            writer.u32(model.config.active as u32)?;
            writer.u32(model.config.width as u32)?;
            writer.u32(model.config.chunk as u32)?;
            writer.u64(model.config.seed)?;
            writer.u64(model.trained_bytes)?;
            if let Some(bytes) = model.route_every {
                validate_routing_interval(bytes)?;
                writer.u32(bytes as u32)?;
            }
            writer.floats(&model.bias)?;
            writer.floats(&model.router)?;
            for group in &model.groups {
                for array in group.arrays() { writer.floats(array)?; }
            }
            let checksum = writer.checksum;
            writer.writer.write_all(&checksum.to_le_bytes())?;
            writer.writer.flush()?;
        }
        file.sync_all()?;
        fs::hard_link(&tmp, path)?;
        Ok(())
    })();
    drop(file);
    let _ = fs::remove_file(tmp);
    result
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_reads_preserve_bits_and_do_not_consume_the_next_array() {
        let mut buffer = [0; 8192];
        let expected: Vec<_> = (0..buffer.len() / 4 + 2)
            .map(|i| if i % 2 == 0 { -0.0 } else { i as f32 / 3.0 })
            .collect();
        let mut bytes = Vec::new();
        for x in &expected {
            bytes.extend(x.to_le_bytes());
        }
        bytes.push(91);
        let mut read = bytes.as_slice();
        let mut decoded = vec![0.0; expected.len()];
        read_group_array(&mut read, &mut decoded, &mut buffer).unwrap();
        assert_eq!(read, &[91]);
        for (a, b) in decoded.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn chunked_reads_reject_truncation_and_nonfinite_weights() {
        let mut buffer = [0; 8192];
        let mut weights = [0.0, 0.0];
        let mut truncated = &0.0_f32.to_le_bytes()[..];
        assert!(read_group_array(&mut truncated, &mut weights, &mut buffer).is_err());
        let mut invalid = &f32::INFINITY.to_le_bytes()[..];
        assert!(read_group_array(&mut invalid, &mut weights[..1], &mut buffer).is_err());
    }
}
