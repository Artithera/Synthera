use super::{Metrics,Model};
use crate::Result;
use std::{fs::{self,File},io::{BufReader,BufRead},path::{Path,PathBuf}};

pub fn files(path:&Path)->Result<Vec<PathBuf>>{
    if path.is_file(){return Ok(vec![path.into()]);}
    let mut dirs=vec![path.to_owned()];let mut out=Vec::new();
    while let Some(dir)=dirs.pop(){
        for e in fs::read_dir(&dir).map_err(|e|format!("{}: {e}",dir.display()))?{
            let e=e.map_err(|e|e.to_string())?;let t=e.file_type().map_err(|e|e.to_string())?;let p=e.path();
            if t.is_dir(){dirs.push(p);}
            else if t.is_file() && p.extension().and_then(|e|e.to_str()).is_some_and(|ext|matches!(ext.to_ascii_lowercase().as_str(),"txt"|"md"|"jsonl"|"json"|"rs"|"csv"|"tsv"|"py"|"html"|"xml"|"c"|"h"|"cpp"|"js"|"toml"|"log")){out.push(p);}
        }
    }
    out.sort();if out.is_empty(){return Err(format!("No text files in {}",path.display()));}Ok(out)
}
pub fn train_corpus(m:&mut Model,path:&Path,epochs:usize,carry:bool,mut report:impl FnMut(usize,&Path,&Metrics))->Result<Metrics>{
    if !(1..=10000).contains(&epochs){return Err("Epochs must be in 1..10000".into());}
    let paths=files(path)?;let mut total=Metrics::default();
    for epoch in 0..epochs{for (i,p) in paths.iter().enumerate(){
        if !(carry&&epoch==0&&i==0){m.reset_document();}
        let f=File::open(p).map_err(|e|format!("{}: {e}",p.display()))?;
        let score=m.train(BufReader::with_capacity(65536,f))?;total.merge(&score);report(epoch+1,p,&score);
    }}
    if total.bytes==0{return Err("The corpus contains no bytes.".into());}Ok(total)
}
pub fn evaluate(m:&mut Model,path:&Path)->Result<Metrics>{
    let mut total=Metrics::default();for p in files(path)?{total.merge(&m.evaluate(BufReader::new(File::open(&p).map_err(|e|e.to_string())?))?);}
    if total.bytes==0{return Err("Empty evaluation corpus".into());}Ok(total)
}
pub struct Choices{pub total:u64,pub wins:u64,pub ties:u64}
impl Choices{pub fn accuracy(&self)->f64{(self.wins as f64+0.5*self.ties as f64)/self.total.max(1) as f64}}
/// TSV columns are prompt, correct completion, foil. Rank by summed log probability.
pub fn choices(m:&mut Model,path:&Path)->Result<Choices>{
    let mut r=Choices{total:0,wins:0,ties:0};
    for line in BufReader::new(File::open(path).map_err(|e|e.to_string())?).lines(){
        let line=line.map_err(|e|e.to_string())?;if line.is_empty(){continue;}
        let cols:Vec<_>=line.split('\t').collect();
        if cols.len()!=3||cols[1].is_empty()||cols[1].len()!=cols[2].len()||cols[1]==cols[2]{return Err(format!("Probe {} requires a prompt and two distinct equal-byte-length completions.",r.total+1));}
        let mut s=m.session();for b in cols[0].bytes(){m.feed(&mut s,b)?;}
        let mut score=|a:&str|->Result<f64>{let mut s=s.clone();let mut sum=0.;for b in a.bytes(){sum+=f64::from(m.feed(&mut s,b)?).ln();}Ok(sum)};
        let delta=score(cols[1])?-score(cols[2])?;r.total+=1;if delta>1e-9{r.wins+=1;}else if delta.abs()<=1e-9{r.ties+=1;}
    }
    if r.total==0{return Err("No probe items".into());}Ok(r)
}

