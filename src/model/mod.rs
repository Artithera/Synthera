//! Standalone autoregressive models. The model consumes bytes and returns distributions
//! over the next byte. There is no dependency on Studio, the command grammar or user memory.
mod bank;
mod format;
mod network;
pub mod workflow;
use crate::{sql::Db,Result};
use bank::Bank;
use network::Net;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

pub const VOCAB:usize=256;
pub const UNROLL:usize=32;
pub const DEFAULT_CACHE_ROWS:usize=16384;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub enum Architecture{Pulse,Dense,Counts}
#[derive(Clone,Copy,Debug)]
pub struct Config{pub architecture:Architecture,pub width:usize,pub groups:usize,pub slots:u32,pub rate:f32,pub seed:u64}
impl Default for Config{
    fn default()->Self{Self{architecture:Architecture::Pulse,width:48,groups:3,slots:16384,rate:0.002,seed:42}}
}
impl Config{
    pub fn validate(&self)->Result<()>{
        if !(8..=1024).contains(&self.width)||!self.width.is_multiple_of(8){return Err("Width must be a multiple of eight in 8..1024.".into());}
        if self.groups==0||self.groups>self.width/8{return Err("Active groups must be between one and width / 8.".into());}
        if self.slots!=0&&!(1024..=536_870_912).contains(&self.slots){return Err("Use zero bank slots or 1024..536870912.".into());}
        if self.architecture==Architecture::Counts&&self.slots==0{return Err("The count control requires associative slots.".into());}
        if !(0.00001..=0.05).contains(&self.rate){return Err("Learning rate must be in 0.00001..0.05.".into());}Ok(())
    }
}
#[derive(Clone)]
pub struct Session{h:Vec<f32>,trace:Vec<f32>,history:[u8;12],len:usize,surprise:f32}
impl Session{
    fn empty(width:usize)->Self{Self{h:vec![0.;width],trace:vec![0.;width],history:[0;12],len:0,surprise:0.5}}
    fn prev(&self)->usize{if self.len==0{VOCAB}else{self.history[self.len-1] as usize}}
    fn observe(&mut self,y:u8,p:f32){
        if self.len==12{self.history.copy_within(1..,0);}else{self.len+=1;}
        self.history[self.len-1]=y;
        self.surprise=0.72*self.surprise+0.28*(-p.max(1e-30).log2()/8.).clamp(0.,1.);
    }
}
#[derive(Default,Debug,Clone)]
pub struct Metrics{pub bytes:u64,pub bits:f64,pub correct:u64,pub active:u64,pub seconds:f64}
impl Metrics{
    pub fn bpb(&self)->f64{self.bits/self.bytes.max(1) as f64}
    pub fn summary(&self)->String{format!("{} bytes | {:.4} bits/byte | {:.2}% next-byte accuracy | {:.0} bytes/s | {:.1} active cells/byte",self.bytes,self.bpb(),100.*self.correct as f64/self.bytes.max(1) as f64,self.bytes as f64/self.seconds.max(1e-9),self.active as f64/self.bytes.max(1) as f64)}
    pub fn merge(&mut self,o:&Self){self.bytes+=o.bytes;self.bits+=o.bits;self.correct+=o.correct;self.active+=o.active;self.seconds+=o.seconds;}
    fn record(&mut self,p:&[f32;VOCAB],y:u8,n:usize){
        self.bytes+=1;self.bits-=f64::from(p[y as usize].max(1e-30)).log2();self.active+=n as u64;
        let mut best=0;for i in 1..VOCAB{if p[i]>p[best]{best=i;}}self.correct+=u64::from(best==y as usize);
    }
}
pub struct Model{config:Config,net:Net,bank:Bank,db:Db,stream:Session,trained:u64,updates:u64,mutable:bool,failed:bool}
impl Model{
    pub fn create(c:Config)->Result<Self>{Self::create_cached(c,DEFAULT_CACHE_ROWS)}
    pub fn create_cached(c:Config,cache:usize)->Result<Self>{
        c.validate()?;let db=format::temporary()?;format::init(&db)?;
        Ok(Self{config:c,net:Net::new(c),bank:Bank::new(c.slots,cache.min(65536)),db,stream:Session::empty(c.width),trained:0,updates:0,mutable:true,failed:false})
    }
    pub fn load(path:&Path)->Result<Self>{Self::open_cached(path,false,DEFAULT_CACHE_ROWS)}
    pub fn resume(path:&Path)->Result<Self>{Self::open_cached(path,true,DEFAULT_CACHE_ROWS)}
    pub fn open_cached(path:&Path,writable:bool,cache_rows:usize)->Result<Self>{format::load(path,writable,cache_rows)}
    pub fn save(&mut self,path:&Path)->Result<()>{format::save(self,path)}
    pub fn config(&self)->Config{self.config}
    pub fn trained_bytes(&self)->u64{self.trained}
    pub fn updates(&self)->u64{self.updates}
    pub fn parameters(&self)->usize{self.net.w.len()}
    pub fn session(&self)->Session{Session::empty(self.config.width)}
    pub fn saved_session(&self)->Session{self.stream.clone()}
    pub fn reset_document(&mut self){self.stream=self.session();}
    pub fn describe(&self)->String{format!("{:?} recurrent model  •  format 1\n{} cells  /  {} neural parameters  /  {} associative slots\n{} training bytes  /  {} optimizer steps  /  seed {}\nByte vocabulary 256  /  unroll {}  /  learning rate {}",self.config.architecture,self.config.width,self.parameters(),self.config.slots,self.trained,self.updates,self.config.seed,UNROLL,self.config.rate)}
    /// A training call starts at the saved stream position. Call reset_document for an independent text.
    pub fn train(&mut self,input:impl Read)->Result<Metrics>{
        if !self.mutable||self.failed{return Err("Training requires a healthy writable model. Use Model::resume for an artifact.".into());}
        self.db.exec("BEGIN",&[])?;
        let run=self.process(input,true).and_then(|m|{self.db.exec("COMMIT",&[])?;Ok(m)});
        if run.is_err(){self.failed=true;let _=self.db.exec("ROLLBACK",&[]);}run
    }
    pub fn evaluate(&mut self,input:impl Read)->Result<Metrics>{self.process(input,false)}
    fn process(&mut self,mut input:impl Read,training:bool)->Result<Metrics>{
        let started=Instant::now();let mut m=Metrics::default();
        let mut s=if training{self.stream.clone()}else{self.session()};
        let mut buf=[0u8;UNROLL];
        loop{
            let mut n=0;while n<UNROLL{match input.read(&mut buf[n..]){Ok(0)=>break,Ok(k)=>n+=k,Err(e) if e.kind()==std::io::ErrorKind::Interrupted=>continue,Err(e)=>return Err(e.to_string())}}
            if n==0{break;}
            let mut tape=Vec::with_capacity(if training{n}else{0});
            for &y in &buf[..n]{
                let mut f=self.net.forward(&mut s);let mut p=f.error;
                let share=self.bank.mix(&self.db,&s,&mut p,training.then_some(y))?;
                m.record(&p,y,f.active.len());s.observe(y,p[y as usize]);
                if training{
                    // Equal weight on the neural-only and joint predictive losses.
                    let gain=0.5+0.5*(share*f.error[y as usize]/p[y as usize].max(1e-30)).clamp(0.,1.);
                    f.error[y as usize]-=1.;for d in &mut f.error{*d*=gain;}tape.push(f);
                }
            }
            if training{if self.config.architecture!=Architecture::Counts{self.net.update(&tape);self.updates+=1;}self.trained+=n as u64;}
            if n<UNROLL{break;}
        }
        if training{self.stream=s;}m.seconds=started.elapsed().as_secs_f64();Ok(m)
    }
    fn forward(&mut self,s:&mut Session)->Result<[f32;VOCAB]>{
        if s.h.len()!=self.config.width{return Err("Session width differs from the model.".into());}
        let mut p=self.net.forward(s).error;self.bank.mix(&self.db,s,&mut p,None)?;Ok(p)
    }
    /// Observe a supplied byte and return its pre-observation probability. Weights remain frozen.
    pub fn feed(&mut self,s:&mut Session,y:u8)->Result<f32>{let p=self.forward(s)?[y as usize];s.observe(y,p);Ok(p)}
    pub fn probabilities(&mut self,s:&Session)->Result<[f32;VOCAB]>{self.forward(&mut s.clone())}
    pub fn generate(&mut self,s:&mut Session,prompt:&[u8],length:usize,temperature:f32,seed:u64)->Result<Vec<u8>>{
        if !temperature.is_finite()||!(0.0..=5.0).contains(&temperature)||length>1_048_576{return Err("Use 0..5 temperature and at most 1048576 generated bytes.".into());}
        for &b in prompt{self.feed(s,b)?;}
        let mut rng=seed;let mut out=Vec::with_capacity(length);
        for _ in 0..length{
            let p=self.forward(s)?;
            let best=(0..VOCAB).max_by(|&a,&b|p[a].total_cmp(&p[b])).unwrap();
            let mut y=best;
            if temperature>0.{
                let weights=p.map(|v|(v/p[best]).powf(1./temperature));let mut threshold=network::random(&mut rng)*weights.iter().sum::<f32>();
                for (i,w) in weights.into_iter().enumerate(){threshold-=w;if threshold<0.{y=i;break;}}
            }
            out.push(y as u8);s.observe(y as u8,p[y]);
        }Ok(out)
    }
}

