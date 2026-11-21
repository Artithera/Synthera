//! Prepare fixed byte splits from public-domain source text. See research/FOUNDATION.md.
use std::{env,fs,path::Path};
fn next(r:&mut u64)->u64{*r=r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);*r>>32}
fn letters(r:&mut u64,n:usize)->String{(0..n).map(|_|(b'k'+(next(r)%15) as u8) as char).collect()}
fn binding(r:&mut u64,gap:usize,flip:bool)->(String,u8){
    let k=(next(r)%2) as u8;let query=(next(r)%2) as u8;let names=[['a','b'],['c','d'],['e','f']][(next(r)%3) as usize];
    let order=next(r)%2;let a=k^u8::from(flip);let b=1-a;let filler=letters(r,gap);
    let prefix=if order==0{format!("{}{} {}{}",names[0],a,names[1],b)}else{format!("{}{} {}{}",names[1],b,names[0],a)};
    (format!("{prefix} / {filler} / {}=",names[query as usize]),if query==0{a}else{b})
}
fn paragraphs<'a>(s:&'a str,start:&str,end:Option<&str>)->Result<&'a str,String>{let s=&s[s.find(start).ok_or("Start marker missing")?..];Ok(if let Some(end)=end{&s[..s.find(end).ok_or("End marker missing")?]}else{s})}
fn text(p:&Path)->Result<String,String>{Ok(fs::read_to_string(p).map_err(|e|e.to_string())?.replace("\r\n","\n"))}
fn main()->Result<(),String>{
    let args:Vec<_>=env::args().collect();if args.len()!=3{return Err("prepare_study RAW_DIRECTORY OUTPUT_DIRECTORY".into());}
    let raw=Path::new(&args[1]);let out=Path::new(&args[2]);fs::create_dir_all(out.join("heldout")).map_err(|e|e.to_string())?;
    let alice=text(&raw.join("alice.txt"))?;let alice=paragraphs(&alice,"CHAPTER I. Down",Some("THE END"))?;
    let split=alice.find("CHAPTER XII.").ok_or("Chapter XII missing")?;
    let play=text(&raw.join("shakespeare.txt"))?;let cut=180000+play.get(180000..).ok_or("Short plays file")?.find("\n\n").ok_or("No paragraph")?;
    let end=cut+16000+play[cut+16000..].find("\n\n").ok_or("No paragraph")?;
    let time=text(&raw.join("time.txt"))?;let time=paragraphs(&time,"The Time Traveller (for so",None)?;
    let write=|p:&str,b:&[u8]|fs::write(out.join(p),b).map_err(|e|e.to_string());
    write("heldout/alice.txt",alice[split..].as_bytes())?;write("heldout/plays.txt",play[cut..end].as_bytes())?;
    write("transfer.txt",&time.as_bytes()[..16384])?;
    let mut rng=298301u64;
    let mut lines=Vec::new();let mut tags=std::collections::BTreeSet::new();
    for _ in 0..4096{let (q,y)=binding(&mut rng,5,false);tags.insert(q.clone());lines.push(format!("{q}{y}\n"));}
    let chunks=|s:&str|{let mut v=Vec::new();let mut buf=String::new();for line in s.split_inclusive('\n'){buf.push_str(line);if buf.len()>=1500{v.push(std::mem::take(&mut buf));}}if !buf.is_empty(){v.push(buf);}v};
    let mut segments=chunks(&alice[..split]);segments.extend(chunks(&play[..cut]));segments.extend(chunks(&lines.concat()));
    for i in (1..segments.len()).rev(){let j=(next(&mut rng) as usize)%(i+1);segments.swap(i,j);}
    write("train.txt",segments.join("\n\n").as_bytes())?;
    for (gap,name) in [(5,"binding.tsv"),(17,"binding-long.tsv")]{
        let mut probes=String::new();
        for _ in 0..256{
            loop{let backup=rng;let (q,y)=binding(&mut rng,gap,false);
                let (other,y2)=binding(&mut backup.clone(),gap,true);
                if tags.contains(&q)||tags.contains(&other){continue;}
                probes.push_str(&format!("{q}\t{y}\t{}\n{other}\t{y2}\t{}\n",1-y,1-y2));break;
            }
        }
        write(name,probes.as_bytes())?;
    }
    Ok(())
}

