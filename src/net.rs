//! Native HTTPS download: Windows WinHTTP, without third-party TLS/HTTP crates.
use crate::Result;
use std::path::Path;

#[cfg(windows)]
mod windows {
    use super::*;
    use std::ffi::c_void;
    use std::fs::{self, OpenOptions};
    use std::io::{Seek, SeekFrom, Write};
    use std::ptr::null;

    type H = *mut c_void;
    #[link(name="winhttp")]
    unsafe extern "system" {
        fn WinHttpOpen(agent: *const u16, access: u32, proxy: *const u16, bypass: *const u16, flags: u32) -> H;
        fn WinHttpConnect(session: H, server: *const u16, port: u16, reserved: u32) -> H;
        fn WinHttpOpenRequest(connect: H, verb: *const u16, object: *const u16,
            version: *const u16, referer: *const u16, accept: *const *const u16, flags: u32) -> H;
        fn WinHttpAddRequestHeaders(request: H, headers: *const u16, len: u32, modifiers: u32) -> i32;
        fn WinHttpSendRequest(request: H, headers: *const u16, length: u32,
            optional: *mut c_void, optional_len: u32, total_len: u32, context: usize) -> i32;
        fn WinHttpReceiveResponse(request: H, reserved: *mut c_void) -> i32;
        fn WinHttpQueryHeaders(request: H, level: u32, name: *const u16, buffer: *mut c_void,
            size: *mut u32, index: *mut u32) -> i32;
        fn WinHttpReadData(request: H, buffer: *mut c_void, capacity: u32, received: *mut u32) -> i32;
        fn WinHttpSetTimeouts(session: H, resolve: i32, connect: i32, send: i32, receive: i32) -> i32;
        fn WinHttpCloseHandle(handle: H) -> i32;
    }
    struct Handle(H);
    impl Handle {
        fn new(ptr: H, what: &str) -> Result<Self> {
            if ptr.is_null() {
                return Err(format!("{what}: {}",std::io::Error::last_os_error()).into());
            }
            Ok(Self(ptr))
        }
    }
    impl Drop for Handle {
        fn drop(&mut self) { unsafe { WinHttpCloseHandle(self.0); } }
    }
    fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(Some(0)).collect() }
    fn verify(ok: i32, name: &str) -> Result<()> {
        if ok == 0 { Err(format!("{name}: {}",std::io::Error::last_os_error()).into()) }
        else { Ok(()) }
    }
    fn header(request: H, level: u32, name: Option<&str>) -> Option<String> {
        let key = name.map(wide);
        let mut data = [0u16; 512];
        let mut bytes = (data.len()*2) as u32;
        let mut index=0u32;
        let ptr = key.as_ref().map_or(null(), |v| v.as_ptr());
        let ok=unsafe { WinHttpQueryHeaders(request,level,ptr,data.as_mut_ptr().cast(),
            &mut bytes,&mut index) };
        if ok==0 {return None;}
        let chars = (bytes as usize / 2).min(data.len());
        let slice = &data[..chars];
        let len = slice.iter().position(|x| *x==0).unwrap_or(slice.len());
        Some(String::from_utf16_lossy(&slice[..len]))
    }
    fn status(request: H) -> Result<u32> {
        let mut number=0u32;
        let mut length=4u32;
        let mut index=0u32;
        verify(unsafe { WinHttpQueryHeaders(request,19|0x20000000,null(),
            (&mut number as *mut u32).cast(),&mut length,&mut index) }, "WinHTTP status")?;
        Ok(number)
    }
    /// Parse only https: and optional HTTPS ports; redirects stay inside WinHTTP.
    fn url_parts(url: &str) -> Result<(String,u16,String)> {
        let tail=url.strip_prefix("https://").ok_or("only HTTPS corpus sources are permitted")?;
        let (host_port,path)=tail.split_once('/').unwrap_or((tail,""));
        let (host,port)=match host_port.rsplit_once(':') {
            Some((name,p)) if !name.contains(':') => (name,p.parse::<u16>()?),
            _ => (host_port,443)
        };
        if host.is_empty() || host.contains('@') || host.contains('#') || host.contains(' ') {
            return Err("invalid corpus host".into());
        }
        Ok((host.into(),port,format!("/{path}")))
    }
    fn parse_range(range: &str, start: u64) -> Result<Option<u64>> {
        let (left,total) = range.trim().strip_prefix("bytes ").ok_or("invalid Content-Range")?
            .split_once('/').ok_or("invalid Content-Range")?;
        let (first,last)=left.split_once('-').ok_or("invalid Content-Range")?;
        let first: u64=first.parse()?;
        let last: u64=last.parse()?;
        if first!=start || last<first { return Err("unexpected Content-Range offset".into()); }
        Ok(if total=="*" { None } else { Some(total.parse()?) })
    }

    pub(super) fn download(
        url: &str, dest: &Path, cap: Option<u64>,
        progress: &mut impl FnMut(u64, Option<u64>) -> Result<()>,
    ) -> Result<()> {
        let (host,port,path)=url_parts(url)?;
        if let Some(parent)=dest.parent() { fs::create_dir_all(parent)?; }
        let partial=dest.with_extension("part");
        let mut attempts=0;
        loop {
            attempts+=1;
            if attempts>5 {return Err(format!("failed to retrieve {url} after 5 attempts").into());}
            let mut offset=partial.metadata().map(|m|m.len()).unwrap_or(0);
            if cap.is_some_and(|max|offset>=max) {
                if let Some(max)=cap {
                    OpenOptions::new().write(true).open(&partial)?.set_len(max)?;
                }
                break;
            }
            let session=Handle::new(unsafe {
                WinHttpOpen(wide("Synthera/0.3").as_ptr(),0,null(),null(),0)
            },"WinHttpOpen")?;
            unsafe { WinHttpSetTimeouts(session.0,20000,20000,60000,90000); }
            let connect=Handle::new(unsafe {
                WinHttpConnect(session.0,wide(&host).as_ptr(),port,0)
            },"WinHttpConnect")?;
            let request=Handle::new(unsafe {
                WinHttpOpenRequest(connect.0,wide("GET").as_ptr(),wide(&path).as_ptr(),
                    null(),null(),null(),0x00800000)
            },"WinHttpOpenRequest")?;
            let mut fields=String::from("Accept-Encoding: identity\r\n");
            if offset>0 || cap.is_some() {
                let last=cap.map(|m|m.saturating_sub(1).to_string()).unwrap_or_default();
                fields.push_str(&format!("Range: bytes={offset}-{last}\r\n"));
            }
            verify(unsafe {
                WinHttpAddRequestHeaders(request.0,wide(&fields).as_ptr(),u32::MAX,0x20000000)
            },"WinHTTP request headers")?;
            verify(unsafe {
                WinHttpSendRequest(request.0,null(),0,std::ptr::null_mut(),0,0,0)
            },"WinHttpSendRequest")?;
            verify(unsafe {
                WinHttpReceiveResponse(request.0,std::ptr::null_mut())
            },"WinHttpReceiveResponse")?;
            let code=status(request.0)?;
            let total = if code==206 {
                let content_range=header(request.0,0xffff,Some("Content-Range"))
                    .ok_or("HTTP partial response omitted Content-Range")?;
                parse_range(&content_range,offset)?
            } else if code==200 {
                offset=0;
                header(request.0,0xffff,Some("Content-Length")).and_then(|x|x.trim().parse().ok())
            } else {
                return Err(format!("server returned HTTP {code} for {url}").into());
            };
            let expected=match(cap,total) {
                (Some(c),Some(t)) => Some(c.min(t)),
                (Some(c),None)=>Some(c),
                (None,other)=>other,
            };
            let mut file=OpenOptions::new().create(true).write(true).open(&partial)?;
            file.set_len(offset)?;
            file.seek(SeekFrom::Start(offset))?;
            let mut buf=[0u8;64*1024];
            let mut received=offset;
            let mut failed=false;
            loop {
                let count=cap.map(|m|m.saturating_sub(received).min(buf.len() as u64) as u32)
                    .unwrap_or(buf.len() as u32);
                if count==0 {break;}
                let mut bytes=0u32;
                if unsafe {WinHttpReadData(request.0,buf.as_mut_ptr().cast(),count,&mut bytes)}==0 {
                    failed=true;break;
                }
                if bytes==0 {break;}
                file.write_all(&buf[..bytes as usize])?;
                received+=bytes as u64;
                progress(received,expected)?;
            }
            file.flush()?;
            drop(file);
            if failed || expected.is_some_and(|n|received<n) {
                continue; // resume verified bytes on the next attempt
            }
            if received==0 {return Err("corpus source is empty".into());}
            break;
        }
        if dest.exists() {fs::remove_file(dest)?;}
        fs::rename(&partial,dest)?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn url_and_ranges() {
            assert_eq!(url_parts("https://example.com/a/b").unwrap().2,"/a/b");
            assert!(url_parts("http://example.com").is_err());
            assert_eq!(parse_range("bytes 0-99/1000",0).unwrap(),Some(1000));
            assert!(parse_range("bytes 1-99/1000",0).is_err());
        }
    }
}
/// Streams public corpus bytes over TLS via native Windows WinHTTP.
pub fn download(
    url: &str, dest: &Path, cap: Option<u64>,
    mut progress: impl FnMut(u64, Option<u64>) -> Result<()>,
) -> Result<()> {
    #[cfg(windows)]
    { windows::download(url,dest,cap,&mut progress) }
    #[cfg(not(windows))]
    {
        let _=(url,dest,cap,&mut progress);
        Err("WinHTTP downloader requires Windows; model training remains cross-platform".into())
    }
}
