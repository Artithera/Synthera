//! Narrow RAII binding to the SQLite runtime shipped with Windows 11.
use crate::Result;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::{cell::RefCell, collections::HashMap};

type Handle = *mut c_void;
#[cfg_attr(windows, link(name = "winsqlite3"))]
#[cfg_attr(not(windows), link(name = "sqlite3"))]
extern "C" {
    fn sqlite3_open_v2(
        name: *const c_char,
        db: *mut Handle,
        flags: c_int,
        vfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close(db: Handle) -> c_int;
    fn sqlite3_errmsg(db: Handle) -> *const c_char;
    fn sqlite3_prepare_v2(
        db: Handle,
        sql: *const c_char,
        len: c_int,
        stmt: *mut Handle,
        tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_step(stmt: Handle) -> c_int;
    fn sqlite3_finalize(stmt: Handle) -> c_int;
    fn sqlite3_reset(stmt: Handle) -> c_int;
    fn sqlite3_clear_bindings(stmt: Handle) -> c_int;
    fn sqlite3_bind_text(
        stmt: Handle,
        i: c_int,
        s: *const c_char,
        len: c_int,
        destructor: Option<unsafe extern "C" fn(*mut c_void)>,
    ) -> c_int;
    fn sqlite3_column_count(stmt: Handle) -> c_int;
    fn sqlite3_column_text(stmt: Handle, i: c_int) -> *const u8;
    fn sqlite3_busy_timeout(db: Handle, ms: c_int) -> c_int;
    fn sqlite3_bind_int64(stmt: Handle, i:c_int, value:i64)->c_int;
    fn sqlite3_bind_blob(stmt:Handle,i:c_int,data:*const c_void,len:c_int,d:Option<unsafe extern "C" fn(*mut c_void)>)->c_int;
    fn sqlite3_column_blob(stmt:Handle,i:c_int)->*const c_void;
    fn sqlite3_column_bytes(stmt:Handle,i:c_int)->c_int;
    fn sqlite3_backup_init(dst:Handle,dest:*const c_char,src:Handle,source:*const c_char)->Handle;
    fn sqlite3_backup_step(backup:Handle,pages:c_int)->c_int;
    fn sqlite3_backup_finish(backup:Handle)->c_int;
}
pub(crate) struct Db(Handle, RefCell<HashMap<String, Statement>>);
struct Statement(Handle);
impl Drop for Db {
    fn drop(&mut self) {
        self.1.get_mut().clear();
        unsafe {
            sqlite3_close(self.0);
        }
    }
}
impl Drop for Statement {
    fn drop(&mut self) {
        unsafe {
            sqlite3_finalize(self.0);
        }
    }
}
struct Reset<'a>(&'a Statement);
impl Drop for Reset<'_> {
    fn drop(&mut self) {
        unsafe {
            sqlite3_reset(self.0 .0);
            sqlite3_clear_bindings(self.0 .0);
        }
    }
}
fn cstr(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| "Text contains a null character.".into())
}
impl Db {
    pub fn open(path: &str) -> Result<Self> {
        Self::open_mode(path,6)
    }
    pub fn readonly(path:&str)->Result<Self>{Self::open_mode(path,1)}
    fn open_mode(path:&str,flags:i32)->Result<Self>{
        let name = cstr(path)?;
        let mut handle = null_mut();
        let rc = unsafe { sqlite3_open_v2(name.as_ptr(), &mut handle, flags, null()) };
        if handle.is_null() {
            return Err("SQLite could not allocate a connection.".into());
        }
        let db = Self(handle, RefCell::new(HashMap::new()));
        db.check(rc)?;
        db.check(unsafe { sqlite3_busy_timeout(db.0, 5000) })?;
        Ok(db)
    }
    fn check(&self, code: i32) -> Result<()> {
        if code == 0 {
            Ok(())
        } else {
            Err(unsafe {
                CStr::from_ptr(sqlite3_errmsg(self.0))
                    .to_string_lossy()
                    .into_owned()
            })
        }
    }
    pub fn query(&self, sql: &str, params: &[&str]) -> Result<Vec<Vec<String>>> {
        // Bound as SQLITE_STATIC. Clear every binding before the input strings drop.
        let values: Vec<CString> = params.iter().map(|s| cstr(s)).collect::<Result<_>>()?;
        let mut cache = self.1.borrow_mut();
        if !cache.contains_key(sql) {
            if cache.len() >= 64 {
                cache.clear();
            }
            let query = cstr(sql)?;
            let mut handle = null_mut();
            self.check(unsafe {
                sqlite3_prepare_v2(self.0, query.as_ptr(), -1, &mut handle, null_mut())
            })?;
            cache.insert(sql.to_owned(), Statement(handle));
        }
        let stmt = &cache[sql];
        let _reset = Reset(stmt);
        for (i, s) in values.iter().enumerate() {
            self.check(unsafe { sqlite3_bind_text(stmt.0, i as i32 + 1, s.as_ptr(), -1, None) })?;
        }
        let mut rows = Vec::new();
        loop {
            match unsafe { sqlite3_step(stmt.0) } {
                101 => return Ok(rows),
                100 => {
                    let mut row = Vec::new();
                    for col in 0..unsafe { sqlite3_column_count(stmt.0) } {
                        let p = unsafe { sqlite3_column_text(stmt.0, col) };
                        row.push(if p.is_null() {
                            String::new()
                        } else {
                            unsafe { CStr::from_ptr(p.cast()).to_string_lossy().into_owned() }
                        });
                    }
                    rows.push(row);
                }
                rc => {
                    self.check(rc)?;
                }
            }
        }
    }
    pub fn exec(&self, sql: &str, args: &[&str]) -> Result<()> {
        self.query(sql, args).map(drop)
    }
    pub fn copy_to(&self,dst:&Db)->Result<()>{
        unsafe{
            let b=sqlite3_backup_init(dst.0,c"main".as_ptr(),self.0,c"main".as_ptr());
            if b.is_null(){return Err(CStr::from_ptr(sqlite3_errmsg(dst.0)).to_string_lossy().into_owned());}
            let rc=loop{let rc=sqlite3_backup_step(b,256);if rc!=0{break rc;}};
            let end=sqlite3_backup_finish(b);
            if rc!=101{dst.check(rc)?;}dst.check(end)
        }
    }
    /// A single integer key and an optional BLOB, with explicit size bounds.
    pub fn blob(&self,sql:&str,key:i64,value:Option<&[u8]>,limit:usize)->Result<Option<Vec<u8>>>{
        let mut cache=self.1.borrow_mut();
        if !cache.contains_key(sql){
            if cache.len()>=64{cache.clear();}
            let query=cstr(sql)?;let mut stmt=null_mut();
            self.check(unsafe{sqlite3_prepare_v2(self.0,query.as_ptr(),-1,&mut stmt,null_mut())})?;
            cache.insert(sql.into(),Statement(stmt));
        }
        let s=&cache[sql];let _reset=Reset(s);
        unsafe{
            self.check(sqlite3_bind_int64(s.0,1,key))?;
            if let Some(v)=value{self.check(sqlite3_bind_blob(s.0,2,v.as_ptr().cast(),v.len().try_into().map_err(|_|"Tensor too large")?,None))?;}
            match sqlite3_step(s.0){
                101=>Ok(None),
                100=>{let n=sqlite3_column_bytes(s.0,0) as usize;
                    if n==0||n>limit{return Err(format!("Invalid model block size {n}"));}
                    let ptr=sqlite3_column_blob(s.0,0).cast::<u8>();
                    if ptr.is_null(){return Err("Missing model block".into());}
                    Ok(Some(std::slice::from_raw_parts(ptr,n).to_vec()))
                }
                rc=>{self.check(rc)?;Err("Unexpected SQLite result".into())}
            }
        }
    }
    pub fn transaction<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.exec("BEGIN IMMEDIATE", &[])?;
        let result = f().and_then(|value| {
            self.exec("COMMIT", &[])?;
            Ok(value)
        });
        if result.is_err() {
            let _ = self.exec("ROLLBACK", &[]);
        }
        result
    }
}
