use super::{Session,VOCAB};
use crate::{sql::Db,Result};

pub(super) const ORDERS:[usize;6]=[1,2,3,5,8,12];
#[derive(Clone)]
struct Row{tag:u64,counts:[u16;VOCAB],total:u32,distinct:u16}
impl Row{
    fn empty(tag:u64)->Self{Self{tag,counts:[0;VOCAB],total:0,distinct:0}}
    fn observe(&mut self,y:usize){
        if self.total>=32768{self.total=0;self.distinct=0;for c in &mut self.counts{*c/=2;self.total+=u32::from(*c);self.distinct+=u16::from(*c>0);}}
        self.distinct+=u16::from(self.counts[y]==0);self.counts[y]+=1;self.total+=1;
    }
    fn encode(&self)->Vec<u8>{
        let mut bytes=self.tag.to_le_bytes().to_vec();
        for (b,&v) in self.counts.iter().enumerate(){if v>0{bytes.push(b as u8);bytes.extend(v.to_le_bytes());}}
        super::format::seal(bytes)
    }
    fn decode(bytes:&[u8])->Result<Self>{
        let mut data=super::format::checked(bytes)?;
        if data.len()<8{return Err("Truncated synaptic row".into());}
        let tag=u64::from_le_bytes(data[..8].try_into().unwrap());data=&data[8..];
        if !data.len().is_multiple_of(3){return Err("Invalid synaptic row".into());}
        let mut r=Self::empty(tag);for entry in data.chunks_exact(3){
            let i=entry[0] as usize;let c=u16::from_le_bytes([entry[1],entry[2]]);
            if c==0||r.counts[i]!=0{return Err("Invalid synaptic count".into());}
            r.counts[i]=c;r.total+=u32::from(c);r.distinct+=1;
        }
        if r.total>32768{return Err("Invalid synaptic mass".into());}Ok(r)
    }
}
struct Slot{address:u32,row:Option<Row>,dirty:bool}
pub(super) struct Bank{slots:u32,cache:Vec<Option<Slot>>}
impl Bank{
    pub fn new(slots:u32,cache_rows:usize)->Self{
        let n=(slots as usize).min(cache_rows.max(1));
        Self{slots,cache:(0..n).map(|_|None).collect()}
    }
    fn write(db:&Db,slot:&mut Slot)->Result<()>{
        if slot.dirty{
            let blob=slot.row.as_ref().unwrap().encode();
            db.blob("INSERT OR REPLACE INTO bank(slot,value) VALUES(?1,?2)",i64::from(slot.address),Some(&blob),0)?;
            slot.dirty=false;
        }Ok(())
    }
    pub fn flush(&mut self,db:&Db)->Result<()>{
        for slot in self.cache.iter_mut().flatten(){Self::write(db,slot)?;}Ok(())
    }
    fn slot(&mut self,db:&Db,address:u32)->Result<&mut Slot>{
        let i=address as usize%self.cache.len();
        if self.cache[i].as_ref().is_none_or(|s|s.address!=address){
            if let Some(old)=&mut self.cache[i]{Self::write(db,old)?;}
            let bytes=db.blob("SELECT value FROM bank WHERE slot=?1",i64::from(address),None,800)?;
            self.cache[i]=Some(Slot{address,row:bytes.as_deref().map(Row::decode).transpose()?,dirty:false});
        }
        Ok(self.cache[i].as_mut().unwrap())
    }
    // Prediction always uses evidence from before the target. Only a trainer supplies a label.
    pub fn mix(&mut self,db:&Db,s:&Session,p:&mut [f32;VOCAB],label:Option<u8>)->Result<f32>{
        let mut neural_share=1.;
        if self.slots==0{return Ok(neural_share);}
        let per=(self.slots-256)/(ORDERS.len() as u32-1);
        let mut hash=0xcbf29ce484222325u64;let mut order=0;
        for (n,&b) in s.history[..s.len].iter().rev().enumerate(){
            hash=(hash^u64::from(b)).wrapping_mul(0x100000001b3);
            if n+1!=ORDERS[order]{continue;}
            let tag=hash^(hash>>32);let address=if order==0{u32::from(b)}else{256+(order as u32-1)*per+(tag%u64::from(per)) as u32};
            let slot=self.slot(db,address)?;
            if let Some(r)=slot.row.as_ref().filter(|r|r.tag==tag){
                let prior=3.+1.5*f32::from(r.distinct);let inv=1./(prior+r.total as f32);
                neural_share*=prior*inv;
                for (pr,&c) in p.iter_mut().zip(&r.counts){*pr=(*pr*prior+f32::from(c))*inv;}
            }
            if let Some(y)=label{
                if slot.row.as_ref().is_none_or(|r|r.tag!=tag){slot.row=Some(Row::empty(tag));}
                slot.row.as_mut().unwrap().observe(y as usize);slot.dirty=true;
            }
            order+=1;if order==ORDERS.len(){break;}
        }
        Ok(neural_share)
    }
}

