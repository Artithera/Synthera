//! Bounded local corpus preparation. No network, external dependencies, or repeated padding.
use super::*;
use std::{collections::HashSet,io::{Seek,SeekFrom}};

const STYLE:&str=include_str!("voice_examples.txt");
const CONCEPTS:&str=include_str!("concept_examples.txt");
const MIB:usize=1024*1024;

fn section(path:&Path,offset:u64,limit:usize)->Result<String>{
    let mut file=File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes=Vec::new();
    file.take(limit as u64+8192).read_to_end(&mut bytes)?;
    if bytes.len()<limit {return Err(format!("{} needs at least {} bytes after offset {offset}",path.display(),limit).into());}
    let start=if offset==0 {0}else{bytes.iter().position(|&b|b==b'\n').ok_or("no record boundary after offset")?+1};
    if bytes.len()<start+limit {return Err("insufficient complete source records".into());}
    let end=bytes[..start+limit].iter().rposition(|&b|b==b'\n').ok_or("no complete source record")?+1;
    if end<=start {return Err("empty complete source section".into());}
    Ok(std::str::from_utf8(&bytes[start..end])?.to_owned())
}

// Preserve complete records and internal formatting. For sources without
// explicit story delimiters, use contiguous blocks of roughly 8 KiB.
// Exact duplicate records are removed, not individual recurring sentences.
fn records(source:&str)->Vec<&str>{
    const END:&str="<|endoftext|>";
    if source.contains(END) {
        return source.split_inclusive(END)
            .filter(|s|s.ends_with(END)&&!s.trim_start_matches(END).trim().is_empty()).collect();
    }
    let mut out=Vec::new();let mut start=0;let mut end=0;
    for line in source.split_inclusive('\n') {
        end+=line.len();
        if end-start>=8192 {
            out.push(&source[start..end]);start=end;
        }
    }
    if start<source.len(){out.push(&source[start..]);}
    out
}
fn merge(sources:&[&str])->String{
    let mut it:Vec<_>=sources.iter().map(|s|records(s).into_iter()).collect();
    let mut seen=HashSet::new();let mut out=String::new();
    loop {
        let mut progress=false;
        for lines in &mut it {
            let Some(record)=lines.next() else{continue;};
            progress=true;
            let key=record.trim();
            if !key.is_empty()&&seen.insert(key){
                out.push_str(record);
                if !record.ends_with('\n'){out.push('\n');}
                out.push('\n');
            }
        }
        if !progress {break;}
    }
    out
}
fn distinct(a:&str,b:&str)->bool{
    let seen:HashSet<_>=a.lines().filter(|x|!x.trim().is_empty()&&x.len()>=80).collect();
    !b.lines().any(|x|seen.contains(x))
}

pub(super) fn run(args:&[String])->Result<()>{
    if !(2..=4).contains(&args.len()){return Err("prepare-corpus DATA_DIRECTORY NEW_DIRECTORY [train_KiB [PRIVATE_STYLE_FILE]]".into());}
    let root=Path::new(&args[0]);let out=Path::new(&args[1]);
    let kib:usize=args.get(2).map(|s|s.parse()).transpose()?.unwrap_or(4096);
    if !(1024..=32768).contains(&kib){return Err("corpus size must be 1024 to 32768 KiB".into());}
    if out.exists(){return Err("output directory already exists".into());}
    let tiny=root.join("train/tinystories-v2.txt");
    let wiki=root.join("train/wikitext103.txt");
    let target=kib*1024;
    // Replay a small part of the original prefix; the rest of the stories
    // come strictly after the first MiB used by the 250M pilot.
    let replay=section(&tiny,0,target.min(MIB)/8)?;
    let prose=section(&tiny,MIB as u64,target*5/8)?;
    // The offset is not a guaranteed story boundary; drop its first partial record.
    let prose=if let Some(i)=prose.find("<|endoftext|>"){&prose[i+"<|endoftext|>".len()..]}else{prose.as_str()};
    let factual=section(&wiki,0,target/2)?;
    let personal=if let Some(path)=args.get(3){
        let path=Path::new(path);
        if path.metadata()?.len()>MIB as u64{return Err("private style input exceeds 1 MiB".into());}
        fs::read_to_string(path)?
    }else{String::new()};
    let train=merge(&[prose,&factual,&replay,STYLE,CONCEPTS,&personal]);
    // These are development data, not an untouched final test.
    let v_story=section(&root.join("validation/tinystories-v2.txt"),0,32768)?;
    let v_wiki=section(&root.join("validation/wikitext103.txt"),0,32768)?;
    let valid=merge(&[&v_story,&v_wiki]);
    if !distinct(&train,&valid){return Err("exact long line shared across train and validation".into());}
    fs::create_dir(out)?;
    fs::create_dir(out.join("train"))?;fs::create_dir(out.join("validation"))?;
    let t=out.join("train/mixed.txt");let v=out.join("validation/mixed.txt");
    fs::write(&t,train.as_bytes())?;fs::write(&v,valid.as_bytes())?;
    benchmark_passages::reject_shared_passages(&t,&v)?;
    let mut manifest=File::create(out.join("manifest.txt"))?;
    for (name,path,offset,bytes) in [
        ("new_story",tiny.as_path(),MIB as u64,prose.len()),
        ("wiki",wiki.as_path(),0,factual.len()),
        ("replay",tiny.as_path(),0,replay.len())] {
        writeln!(manifest,"source={name} path={:?} offset={offset} selected_bytes={bytes}",path)?;
    }
    writeln!(manifest,"original_style_bytes={} private_style_bytes={} train_bytes={} train_sha256={} validation_bytes={} validation_sha256={}",
        STYLE.len(),personal.len(),train.len(),hash::file(&t)?,valid.len(),hash::file(&v)?)?;
    writeln!(manifest,"original_concept_bytes={}",CONCEPTS.len())?;
    writeln!(manifest,"Source extents are pre-deduplication; offset sections start after the next newline, and the first partial delimited story is dropped. Complete records are interleaved. Train and validation are not final test data. No near-duplicate guarantee. Private inputs remain local. WikiText-103: CC BY-SA 4.0; TinyStories: CDLA Sharing 1.0. See data/README.md for upstream sources.")?;
    println!("Prepared {} train bytes, {} development bytes; original style {} bytes. {}",train.len(),valid.len(),STYLE.len(),out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixture_preserves_records_and_removes_duplicate_records(){
        let a="first\nshared\nlast\n";let b="shared\nother\n";
        let out=merge(&[a,b,a,"my voice\n"]);
        assert_eq!(out.matches(a).count(),1);
        assert!(out.contains(b));assert!(out.contains("my voice"));
        assert_eq!(out.lines().filter(|s|*s=="shared").count(),2);
        let stories="one\nsecond line<|endoftext|>another story<|endoftext|>partial";
        let out=merge(&[stories,"style"]);
        assert!(out.contains("one\nsecond line<|endoftext|>"));
        assert!(!out.contains("partial"));
    }
}
