//! Portable SHA-256 in Rust's standard library, avoiding OpenSSL and external crates.
use std::fs::File;
use std::io::Read;
use std::path::Path;

const K: [u32; 64] = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
];
const INITIAL: [u32; 8] = [
    0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
    0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19,
];

pub struct Sha256 {
    h: [u32; 8],
    chunk: [u8; 64],
    buffered: usize,
    length: u64,
}
impl Default for Sha256 {
    fn default() -> Self { Self { h: INITIAL, chunk: [0;64], buffered: 0, length: 0 } }
}
impl Sha256 {
    pub fn update(&mut self, mut data: &[u8]) {
        self.length = self.length.checked_add(data.len() as u64).expect("SHA256 length overflow");
        if self.buffered > 0 {
            let n = (64 - self.buffered).min(data.len());
            self.chunk[self.buffered..self.buffered+n].copy_from_slice(&data[..n]);
            self.buffered += n;
            data = &data[n..];
            if self.buffered == 64 {
                let block = self.chunk;
                self.compress(&block);
                self.buffered = 0;
            } else {
                return; // preserve buffered bytes until an entire block is available
            }
        }
        while data.len() >= 64 {
            self.compress((&data[..64]).try_into().expect("64-byte block"));
            data = &data[64..];
        }
        self.chunk[..data.len()].copy_from_slice(data);
        self.buffered = data.len();
    }
    fn compress(&mut self, chunk: &[u8;64]) {
        let mut w = [0u32;64];
        for (i, bytes) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(bytes.try_into().expect("4 bytes"));
        }
        for t in 16..64 {
            let a = w[t-15];
            let b = w[t-2];
            w[t] = w[t-16].wrapping_add(a.rotate_right(7)^a.rotate_right(18)^(a>>3))
                .wrapping_add(w[t-7])
                .wrapping_add(b.rotate_right(17)^b.rotate_right(19)^(b>>10));
        }
        let [mut a,mut b,mut c,mut d,mut e,mut f,mut g,mut h] = self.h;
        for t in 0..64 {
            let x = e.rotate_right(6)^e.rotate_right(11)^e.rotate_right(25);
            let y = (e & f)^(!e & g);
            let z = a.rotate_right(2)^a.rotate_right(13)^a.rotate_right(22);
            let q = (a&b)^(a&c)^(b&c);
            let t1 = h.wrapping_add(x).wrapping_add(y).wrapping_add(K[t]).wrapping_add(w[t]);
            let t2 = z.wrapping_add(q);
            h=g;g=f;f=e;e=d.wrapping_add(t1);d=c;c=b;b=a;a=t1.wrapping_add(t2);
        }
        for (old, increment) in self.h.iter_mut().zip([a,b,c,d,e,f,g,h]) {
            *old=old.wrapping_add(increment);
        }
    }
    pub fn finalize(mut self) -> [u8;32] {
        let bits = self.length.checked_mul(8).expect("SHA256 message too long");
        self.update(&[0x80]);
        while self.buffered != 56 {
            self.update(&[0]);
        }
        self.update(&bits.to_be_bytes());
        let mut output=[0u8;32];
        for (word,buf) in self.h.iter().zip(output.chunks_exact_mut(4)) {
            buf.copy_from_slice(&word.to_be_bytes());
        }
        output
    }
    pub fn hex(self) -> String {
        let mut s = String::with_capacity(64);
        for x in self.finalize() { use std::fmt::Write; write!(s,"{x:02x}").expect("format"); }
        s
    }
}
pub fn file(path: &Path) -> std::io::Result<String> {
    let mut reader=File::open(path)?;
    let mut buffer=[0u8;65536];
    let mut sha=Sha256::default();
    loop {
        let n=reader.read(&mut buffer)?;
        if n==0 { break; }
        sha.update(&buffer[..n]);
    }
    Ok(sha.hex())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vectors_and_incremental() {
        let cases = [
            (b"".as_slice(),"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (b"abc".as_slice(),"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (b"test".as_slice(),"9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"),
        ];
        for (data,expected) in cases {
            let mut whole=Sha256::default();
            whole.update(data);
            assert_eq!(whole.hex(),expected);
            let mut split=Sha256::default();
            for byte in data { split.update(&[*byte]); }
            assert_eq!(split.hex(),expected);
        }
    }
}
