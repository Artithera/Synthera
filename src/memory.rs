use crate::{sql::Db, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

pub const CACHE_KIB: usize = 4096;
#[derive(Debug, Clone)]
pub struct Record {
    pub id: i64,
    pub kind: String,
    pub key: String,
    pub value: String,
    pub revision: u64,
}
impl Record {
    fn row(r: Vec<String>) -> Result<Self> {
        Ok(Self {
            id: r[0].parse().map_err(|_| "Invalid record id.")?,
            kind: r[1].clone(),
            key: r[2].clone(),
            value: r[3].clone(),
            revision: r[4].parse().map_err(|_| "Invalid revision.")?,
        })
    }
}
pub fn normalize(s: &str) -> String {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}
fn record_key(kind: &str, key: &str) -> String {
    // Source paths are identifiers. Distinct punctuation can name distinct files.
    if kind == "note" {
        key.to_owned()
    } else {
        normalize(key)
    }
}
fn terms(s: &str) -> BTreeSet<String> {
    normalize(s)
        .split_whitespace()
        .filter(|w| {
            !matches!(
                *w,
                "a" | "an"
                    | "the"
                    | "is"
                    | "are"
                    | "of"
                    | "in"
                    | "to"
                    | "what"
                    | "where"
                    | "me"
                    | "about"
                    | "please"
                    | "tell"
                    | "does"
                    | "do"
                    | "how"
                    | "my"
            )
        })
        .take(128)
        .map(str::to_owned)
        .collect()
}
pub struct Memory {
    db: Db,
    pub path: PathBuf,
}
impl Memory {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(p) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let db = Db::open(path.to_str().ok_or("Invalid database path.")?)?;
        db.query("PRAGMA journal_mode=WAL", &[])?;
        db.exec("PRAGMA foreign_keys=ON", &[])?;
        db.exec("PRAGMA cache_size=-4096", &[])?;
        db.exec("PRAGMA mmap_size=0", &[])?;
        db.exec("PRAGMA temp_store=FILE", &[])?;
        db.transaction(|| {
            let version=db.query("PRAGMA user_version",&[])?[0][0].clone();
            if version == "1" { return Ok(()); }
            if version != "0" { return Err(format!("Unsupported memory schema {version}.")); }
            for sql in [
                "CREATE TABLE record(id INTEGER PRIMARY KEY,kind TEXT NOT NULL,key TEXT NOT NULL,display TEXT NOT NULL,value TEXT NOT NULL,revision INTEGER NOT NULL DEFAULT 1,UNIQUE(kind,key))",
                "CREATE TABLE posting(term TEXT NOT NULL,id INTEGER NOT NULL REFERENCES record(id) ON DELETE CASCADE,PRIMARY KEY(id,term)) WITHOUT ROWID",
                "CREATE INDEX term_index ON posting(term,id DESC)",
                "CREATE TABLE turn(id INTEGER PRIMARY KEY,prompt TEXT NOT NULL,reply TEXT NOT NULL,route TEXT NOT NULL,micros INTEGER NOT NULL,steps INTEGER NOT NULL)",
                "CREATE TABLE state(key TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID",
                "INSERT INTO state VALUES('records','0')",
                "CREATE TRIGGER count_insert AFTER INSERT ON record BEGIN UPDATE state SET value=CAST(value AS INTEGER)+1 WHERE key='records'; END",
                "PRAGMA user_version=1"] { db.exec(sql,&[])?; }
            Ok(())
        })?;
        Ok(Self {
            db,
            path: path.to_owned(),
        })
    }
    pub fn atomic<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.db.transaction(f)
    }
    pub fn put(&self, kind: &str, key: &str, value: &str) -> Result<()> {
        self.atomic(|| self.write_record(kind, key, value))
    }
    pub(crate) fn write_record(&self, kind: &str, key: &str, value: &str) -> Result<()> {
        let normalized = record_key(kind, key);
        if normalized.is_empty()
            || key.len() > 1024
            || value.trim().is_empty()
            || value.len() > 8192
        {
            return Err("Use a name of 1–1024 bytes and a value of 1–8192 bytes.".into());
        }
        if self
            .get(kind, key)?
            .is_some_and(|r| r.value == value && r.key == key)
        {
            return Ok(());
        }
        self.db.exec("INSERT INTO record(kind,key,display,value) VALUES(?,?,?,?) ON CONFLICT(kind,key) DO UPDATE SET display=excluded.display,value=excluded.value,revision=record.revision+1", &[kind,&normalized,key,value])?;
        let id = self.db.query(
            "SELECT id FROM record WHERE kind=? AND key=?",
            &[kind, &normalized],
        )?[0][0]
            .clone();
        self.db.exec("DELETE FROM posting WHERE id=?", &[&id])?;
        for term in terms(&format!("{key} {value}")) {
            self.db
                .exec("INSERT INTO posting(term,id) VALUES(?,?)", &[&term, &id])?;
        }
        Ok(())
    }
    pub fn get(&self, kind: &str, key: &str) -> Result<Option<Record>> {
        self.db
            .query(
                "SELECT id,kind,display,value,revision FROM record WHERE kind=? AND key=?",
                &[kind, &record_key(kind, key)],
            )?
            .into_iter()
            .next()
            .map(Record::row)
            .transpose()
    }
    pub fn page(&self, before: i64, limit: usize) -> Result<Vec<Record>> {
        self.db.query("SELECT id,kind,display,value,revision FROM record WHERE id<? ORDER BY id DESC LIMIT ?", &[&before.to_string(),&limit.min(100).to_string()])?.into_iter().map(Record::row).collect()
    }
    pub fn by_kind(&self, kind: &str, limit: usize) -> Result<Vec<Record>> {
        self.db.query("SELECT id,kind,display,value,revision FROM record WHERE kind=? ORDER BY key LIMIT ?", &[kind,&limit.min(128).to_string()])?.into_iter().map(Record::row).collect()
    }
    pub fn search(&self, text: &str, limit: usize) -> Result<Vec<Record>> {
        self.ranked(text, limit, None)
    }
    pub fn ranked(&self, text: &str, limit: usize, kind: Option<&str>) -> Result<Vec<Record>> {
        let query = terms(text);
        if query.is_empty() {
            return Ok(vec![]);
        }
        let mut matches = BTreeMap::<i64, i32>::new();
        for t in query.iter().take(16) {
            let rows = if let Some(kind) = kind {
                self.db.query("SELECT hits.id FROM (SELECT id FROM posting WHERE term=? ORDER BY id DESC LIMIT 96) hits JOIN record r ON r.id=hits.id WHERE r.kind=?",&[t,kind])?
            } else {
                self.db.query(
                    "SELECT id FROM posting WHERE term=? ORDER BY id DESC LIMIT 96",
                    &[t],
                )?
            };
            for r in rows {
                *matches
                    .entry(r[0].parse().map_err(|_| "Invalid posting.")?)
                    .or_default() += 1;
            }
        }
        let mut ranked: Vec<_> = matches.into_iter().collect();
        ranked.sort_unstable_by_key(|&(id, score)| std::cmp::Reverse((score, id)));
        let mut found = Vec::new();
        for (id, _) in ranked.into_iter().take(limit.min(100)) {
            if let Some(r) = self
                .db
                .query(
                    "SELECT id,kind,display,value,revision FROM record WHERE id=?",
                    &[&id.to_string()],
                )?
                .into_iter()
                .next()
            {
                found.push(Record::row(r)?);
            }
        }
        Ok(found)
    }
    pub fn state(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .db
            .query("SELECT value FROM state WHERE key=?", &[key])?
            .into_iter()
            .next()
            .map(|mut r| r.remove(0)))
    }
    pub fn set_state(&self, key: &str, value: &str) -> Result<()> {
        self.db.exec(
            "INSERT INTO state VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            &[key, value],
        )
    }
    pub fn log(&self, q: &str, a: &str, route: &str, us: u128, steps: usize) -> Result<()> {
        self.db.exec(
            "INSERT INTO turn(prompt,reply,route,micros,steps) VALUES(?,?,?,?,?)",
            &[q, a, route, &us.to_string(), &steps.to_string()],
        )
    }
    pub fn history(&self, limit: usize) -> Result<Vec<Vec<String>>> {
        let mut rows = self.db.query(
            "SELECT prompt,reply,route,micros,steps FROM turn ORDER BY id DESC LIMIT ?",
            &[&limit.min(128).to_string()],
        )?;
        rows.reverse();
        Ok(rows)
    }
    pub fn bytes(&self) -> Result<u64> {
        Ok(self.pragma_number("PRAGMA page_size")? * self.pragma_number("PRAGMA page_count")?)
    }
    pub fn max_bytes(&self) -> Result<u64> {
        Ok(
            self.pragma_number("PRAGMA page_size")?
                * self.pragma_number("PRAGMA max_page_count")?,
        )
    }
    fn pragma_number(&self, query: &str) -> Result<u64> {
        self.db.query(query, &[])?[0][0]
            .parse::<u64>()
            .map_err(|e| e.to_string())
    }
    pub fn count(&self) -> Result<u64> {
        self.state("records")?
            .ok_or("Missing record counter.")?
            .parse::<u64>()
            .map_err(|e| e.to_string())
    }
    // Stream bounded JSON-free TSV or plain text, committing 128 lines at a time.
    // A failed batch rolls back; replaying identical records preserves revisions.
    pub fn import(&self, path: &Path) -> Result<usize> {
        let mut reader = BufReader::new(std::fs::File::open(path).map_err(|e| e.to_string())?);
        let source = path
            .canonicalize()
            .map_err(|e| e.to_string())?
            .to_string_lossy()
            .into_owned();
        let mut count = 0;
        let mut line_no = 0usize;
        let mut done = false;
        while !done {
            self.atomic(|| {
                for _ in 0..128 {
                    use std::io::Read;
                    let mut bytes = Vec::new();
                    let n = (&mut reader)
                        .take(9218)
                        .read_until(b'\n', &mut bytes)
                        .map_err(|e| e.to_string())?;
                    if n == 0 {
                        done = true;
                        break;
                    }
                    line_no += 1;
                    if n == 9218 && bytes.last() != Some(&b'\n') {
                        return Err(format!("Line {line_no} is too long."));
                    }
                    let line = std::str::from_utf8(&bytes)
                        .map_err(|_| format!("Line {line_no} must be UTF-8."))?
                        .trim_end_matches(['\r', '\n'])
                        .trim_start_matches('\u{feff}');
                    if line.trim().is_empty() {
                        continue;
                    }
                    let result = if let Some((k, v)) = line.split_once('\t') {
                        self.write_record("fact", k.trim(), v.trim())
                    } else {
                        self.write_record("note", &format!("{source} line {line_no}"), line)
                    };
                    result.map_err(|e| format!("Line {line_no}: {e}"))?;
                    count += 1;
                }
                Ok(())
            })?;
        }
        Ok(count)
    }
}
pub fn default_path() -> PathBuf {
    if let Some(path) = std::env::var_os("SYNTHERA_DB") {
        return path.into();
    }
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Synthera")
        .join("memory.sqlite")
}
