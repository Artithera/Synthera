use super::*;
use std::fs::{self, OpenOptions};
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC_V2: &[u8; 8] = b"SYNTHRA2";
const APP_ID: &str = "1398361684";
const BLOCK_LIMIT: usize = 24 * 1024 * 1024;

pub(super) fn seal(mut data: Vec<u8>) -> Vec<u8> {
    let crc = hash(&data);
    data.extend(crc.to_le_bytes());
    data
}
fn hash(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf29ce484222325, |h, v| (h ^ u64::from(*v)).wrapping_mul(0x100000001b3))
}
pub(super) fn checked(bytes: &[u8]) -> Result<&[u8]> {
    if bytes.len() < 8 { return Err("Truncated model block".into()); }
    let (data, end) = bytes.split_at(bytes.len() - 8);
    if hash(data) != u64::from_le_bytes(end.try_into().unwrap()) {
        return Err("Model block checksum mismatch".into());
    }
    Ok(data)
}
fn configure(db: &Db) -> Result<()> {
    for s in ["PRAGMA trusted_schema=OFF", "PRAGMA cache_size=-2048",
        "PRAGMA mmap_size=0", "PRAGMA temp_store=FILE"] { db.exec(s, &[])?; }
    Ok(())
}
pub(super) fn temporary() -> Result<Db> {
    let db = Db::open("")?;
    configure(&db)?;
    Ok(db)
}
pub(super) fn init(db: &Db) -> Result<()> {
    for sql in ["PRAGMA application_id=1398361684", "PRAGMA user_version=2",
        "CREATE TABLE core(id INTEGER PRIMARY KEY,value BLOB NOT NULL)",
        "CREATE TABLE bank(slot INTEGER PRIMARY KEY,value BLOB NOT NULL)"] {
        db.exec(sql, &[])?;
    }
    Ok(())
}
struct Cursor<'a>(&'a [u8]);
impl Cursor<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let a = self.0.get(..N).ok_or("Truncated model tensor")?.try_into().unwrap();
        self.0 = &self.0[N..];
        Ok(a)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take()?)) }
    fn f32(&mut self) -> Result<f32> {
        let v = f32::from_le_bytes(self.take()?);
        if !v.is_finite() { return Err("Nonfinite model tensor".into()); }
        Ok(v)
    }
    fn floats(&mut self, dst: &mut [f32]) -> Result<()> {
        for v in dst { *v = self.f32()?; }
        Ok(())
    }
}
fn encode(m: &Model) -> Vec<u8> {
    let c = m.config;
    let mut b = MAGIC_V2.to_vec();
    for x in [2u32, match c.architecture {
        Architecture::Pulse => 1, Architecture::Dense => 2, Architecture::Counts => 3
    }, c.width as u32, c.groups as u32, c.slots, c.rate.to_bits()] {
        b.extend(x.to_le_bytes());
    }
    for x in [c.seed, m.trained, m.updates] { b.extend(x.to_le_bytes()); }
    b.push(m.stream.len as u8);
    b.extend(m.stream.history);
    b.extend(m.stream.surprise.to_le_bytes());
    for v in m.stream.h.iter().chain(&m.stream.trace).chain(&m.net.w).chain(&m.net.rms) {
        b.extend(v.to_le_bytes());
    }
    seal(b)
}
fn lift_pulse_v1(dst: &mut [f32], src: &[f32], width: usize) {
    let embed = (VOCAB + 1) * width;
    dst[..embed].copy_from_slice(&src[..embed]);
    for i in 0..width {
        dst[embed + 6 * i..embed + 6 * i + 4]
            .copy_from_slice(&src[embed + 4 * i..embed + 4 * i + 4]);
    }
    dst[embed + 6 * width..].copy_from_slice(&src[embed + 4 * width..]);
}
pub(super) fn load(path: &Path, mutable: bool, cache: usize) -> Result<Model> {
    let src = Db::readonly(path.to_str().ok_or("Unsupported path")?)?;
    configure(&src)?;
    if src.query("PRAGMA application_id", &[])?[0][0] != APP_ID {
        return Err("Not a Synthera model container".into());
    }
    let db_version = src.query("PRAGMA user_version", &[])?[0][0].clone();
    if db_version != "1" && db_version != "2" {
        return Err("Unsupported Synthera container version".into());
    }
    let tables = src.query("SELECT name,type FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY name", &[])?;
    if tables != [["bank", "table"], ["core", "table"]] {
        return Err("Unexpected model container schema".into());
    }
    let bytes = src.blob("SELECT value FROM core WHERE id=?1", 0, None, BLOCK_LIMIT)?
        .ok_or("Missing checkpoint")?;
    let mut r = Cursor(checked(&bytes)?);
    let magic = r.take::<8>()?;
    let version = r.u32()?;
    let legacy = magic == *b"SYNTHRA1" && version == 1 && db_version == "1";
    let current = magic == *MAGIC_V2 && version == 2 && db_version == "2";
    if !legacy && !current { return Err("Unsupported neural core version".into()); }
    let architecture = match r.u32()? {
        1 => Architecture::Pulse, 2 => Architecture::Dense, 3 => Architecture::Counts,
        _ => return Err("Unknown network architecture".into()),
    };
    let c = Config {
        architecture, width: r.u32()? as usize, groups: r.u32()? as usize,
        slots: r.u32()?, rate: r.f32()?, seed: r.u64()?
    };
    c.validate()?;
    let trained = r.u64()?;
    let updates = r.u64()?;
    let mut stream = Session::empty(c.width);
    stream.len = r.take::<1>()?[0] as usize;
    stream.history = r.take()?;
    stream.surprise = r.f32()?;
    if stream.len > 12 || !(0.0..=1.0).contains(&stream.surprise) {
        return Err("Invalid recurrent state".into());
    }
    r.floats(&mut stream.h)?;
    r.floats(&mut stream.trace)?;
    let mut net = Net::new(c);
    if legacy && architecture == Architecture::Pulse {
        let old_len = (VOCAB + 1) * c.width + 4 * c.width + c.width * VOCAB + VOCAB;
        let mut old_weights = vec![0.0; old_len];
        let mut old_rms = vec![0.0; old_len];
        r.floats(&mut old_weights)?;
        r.floats(&mut old_rms)?;
        lift_pulse_v1(&mut net.w, &old_weights, c.width);
        lift_pulse_v1(&mut net.rms, &old_rms, c.width);
    } else {
        r.floats(&mut net.w)?;
        r.floats(&mut net.rms)?;
    }
    if !r.0.is_empty() || net.rms.iter().any(|&v| v < 0.0)
        || net.w.iter().any(|v| v.abs() > 8.001)
        || stream.h.iter().chain(&stream.trace).any(|v| v.abs() > 1.001) {
        return Err("Invalid checkpoint tensor range or length".into());
    }
    let db = if mutable {
        let dst = temporary()?;
        src.copy_to(&dst)?;
        dst
    } else { src };
    Ok(Model {
        config: c, net, stream, trained, updates,
        bank: Bank::new(c.slots, cache.min(65536)), db, mutable, failed: false
    })
}
struct Staging(std::path::PathBuf);
impl Drop for Staging {
    fn drop(&mut self) { let _ = fs::remove_file(&self.0); }
}
pub(super) fn save(m: &mut Model, path: &Path) -> Result<()> {
    if !m.mutable || m.failed {
        return Err("Only a healthy training session can publish a checkpoint.".into());
    }
    if path.extension().and_then(|s| s.to_str())
        .is_none_or(|s| !s.eq_ignore_ascii_case("synthera")) {
        return Err("Use a .synthera checkpoint filename.".into());
    }
    if path.exists() { return Err("Checkpoint already exists. Choose a new output filename.".into()); }
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let staging = loop {
        let p = parent.join(format!(".synthera-{}-{}.tmp",
            std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        match OpenOptions::new().write(true).create_new(true).open(&p) {
            Ok(_) => break Staging(p),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    };
    // Capture an immutable checkpoint before mutably flushing the separate bank.
    // Splitting the borrows avoids borrowing all of Model through the closure.
    let checkpoint = encode(m);
    let db = &m.db;
    let bank = &mut m.bank;
    let write = db.transaction(|| {
        bank.flush(db)?;
        db.exec("PRAGMA user_version=2", &[])?;
        db.blob("INSERT OR REPLACE INTO core VALUES(?1,?2)", 0, Some(&checkpoint), 0)?;
        Ok(())
    });
    if let Err(e) = write { m.failed = true; return Err(e); }
    {
        let dst = Db::open(staging.0.to_str().ok_or("Unsupported path")?)?;
        m.db.copy_to(&dst)?;
    }
    OpenOptions::new().write(true).open(&staging.0)
        .and_then(|f| f.sync_all()).map_err(|e| e.to_string())?;
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" { fn MoveFileExW(old: *const u16, new: *const u16, flags: u32) -> i32; }
        let wide = |p: &Path| p.as_os_str().encode_wide().chain(Some(0)).collect::<Vec<_>>();
        if unsafe { MoveFileExW(wide(&staging.0).as_ptr(), wide(path).as_ptr(), 8) } == 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
    }
    #[cfg(not(windows))]
    fs::hard_link(&staging.0, path).map_err(|e| e.to_string())?;
    Ok(())
}
