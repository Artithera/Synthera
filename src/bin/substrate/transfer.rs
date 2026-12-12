//! Episodic binding: infer a new mapping from observations, not rule labels.
use super::*;
use synthera::substrate::Architecture;
const EXAMPLES:usize=1024;
const TEST:usize=128;
struct Random(u64);
impl Random{
    fn next(&mut self,n:usize)->usize{
        self.0=self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0>>32)as usize)%n
    }
}
#[derive(Clone,Copy)]
struct Mapping{a:usize,b:usize,x:usize,y:usize,query:bool}
impl Mapping{
    fn new(r:&mut Random,held:bool)->Self{
        let a=r.next(8);let mut b=r.next(4)*2+a%2;
        if b==a{b=(b+2)%8;}
        let parity=(a%2)^usize::from(held);
        let x=r.next(4)*2+parity;let mut y=r.next(4)*2+parity;
        if y==x{y=(y+2)%8;}
        Self{a,b,x,y,query:r.next(2)==1}
    }
    fn held_combination(self)->bool{(self.a/2+self.b/2+self.x/2+self.y/2)%4==0}
    fn swap(self)->Self{Self{x:self.y,y:self.x,..self}}
    fn sequence(self,continuous:bool,offset:u8)->[Signal;6]{
        let encode=|i:usize|{
            if continuous{let mut f=[0.;D];f[i]=1.;Signal::Channels(f)}
            else{Signal::Symbol(offset+i as u8)}
        };
        [encode(self.a),encode(8+self.x),encode(self.b),encode(8+self.y),
            encode(if self.query{self.b}else{self.a}),encode(8+if self.query{self.y}else{self.x})]
    }
}
fn pairs(seq:[Signal;6])->[(Signal,Signal);6]{
    let mut prev=Signal::Start;
    seq.map(|s|(std::mem::replace(&mut prev,s),s))
}
fn score(net:&Network,continuous:bool,offset:u8,seed:u64,split:&str)->Result<(f64,f64)>{
    let mut random=Random(seed);let mut state=net.state();
    let mut both=0;let mut exact=0;
    for _ in 0..TEST{
        let mapping=loop{
            let m=Mapping::new(&mut random,split=="reversed");
            if split=="reversed"||m.held_combination()==(split=="combination"){break m;}
        };
        let mut correct=true;
        for m in [mapping,mapping.swap()]{
            let seq=m.sequence(continuous,offset);
            state.reset();net.observe(&mut state,Signal::Start)?;
            for &x in &seq[..5]{net.observe(&mut state,x)?;}
            let alt=m.swap().sequence(continuous,offset)[5];
            match(seq[5],alt){
                (Signal::Symbol(a),Signal::Symbol(b))=>{
                    let p=net.symbols(&state);
                    correct&=p[a as usize]>p[b as usize];
                    exact+=usize::from(p.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap().0==a as usize);
                }
                (Signal::Channels(a),Signal::Channels(b))=>{
                    let p=net.channels(&state);
                    let dist=|v:[f32;D]|p.iter().zip(v).map(|(&x,y)|(x-y).powi(2)).sum::<f32>();
                    correct&=dist(a)<dist(b);
                    let best=p.iter().enumerate().max_by(|a,b|a.1.total_cmp(b.1)).unwrap().0;
                    exact+=usize::from(a[best]==1.);
                }
                _=>unreachable!(),
            }
        }
        both+=usize::from(correct);
    }
    Ok((both as f64/TEST as f64,exact as f64/(2*TEST)as f64))
}
fn train_stage(net:&mut Network,learner:&mut Learner,continuous:bool,scrambled:bool,count:usize,seed:u64,deadline:Instant)->Result<()>{
    let mut random=Random(seed);let mut order=Random(seed^0x9e3779b97f4a7c15);let mut state=net.state();
    for i in 0..count{
        if i%32==0&&Instant::now()>=deadline{return Err("transfer study time bound".into());}
        let mapping=loop{let m=Mapping::new(&mut random,false);if !m.held_combination(){break m;}};
        let mut seq=mapping.sequence(continuous,0);
        if scrambled{for j in (1..seq.len()).rev(){seq.swap(j,order.next(j+1));}}
        state.reset();learner.train(net,&mut state,&pairs(seq),0.4)?;
    }
    Ok(())
}
pub(super) fn study(args:&[String])->Result<()>{
    if args.len()!=1{return Err("transfer-study NEW_DIRECTORY".into());}
    let out=Path::new(&args[0]);fs::create_dir(out)?;
    let mut csv=File::create(out.join("transfer.csv"))?;
    writeln!(csv,"seed,arm,source_examples,target_examples,source_before_pairs,source_after_pairs,target_before_pairs,target_after_pairs,target_exact,remapped_pairs,remapped_exact,wall_ms,cpu_ms,familiar_pairs,familiar_exact,combination_pairs,combination_exact")?;
    let deadline=Instant::now()+std::time::Duration::from_secs(60);
    for seed in SEEDS{
        for arm in ["target","target-extra","ordered","scrambled","relation-ordered","relation-scrambled","binding-ordered","binding-scrambled"]{
            let mut net=Network::with_architecture(Config{seed,growth_window:0,..Config::default()},
                Architecture{relational:arm.starts_with("relation"),binding:arm.starts_with("binding"),..Architecture::default()})?;
            let mut learner=Learner::default();
            let source=usize::from(!arm.starts_with("target"))*EXAMPLES;
            let extra=usize::from(arm=="target-extra")*EXAMPLES;
            let now=Instant::now();let c=train::process_cpu_time();
            if source>0{train_stage(&mut net,&mut learner,true,arm.ends_with("scrambled"),source,911,deadline)?;}
            if extra>0{train_stage(&mut net,&mut learner,false,false,extra,193,deadline)?;}
            let first_wall=now.elapsed();
            let first_cpu=train::process_cpu_time().zip(c).and_then(|(a,b)|a.checked_sub(b));
            let before=score(&net,true,0,1237,"reversed")?.0;
            let target_before=score(&net,false,0,1237,"reversed")?.0;
            let now=Instant::now();let c=train::process_cpu_time();
            train_stage(&mut net,&mut learner,false,false,EXAMPLES,617,deadline)?;
            let wall=(first_wall+now.elapsed()).as_secs_f64()*1000.;
            let second_cpu=train::process_cpu_time().zip(c).and_then(|(a,b)|a.checked_sub(b));
            let cpu=first_cpu.zip(second_cpu).map(|(a,b)|format!("{:.4}",(a+b).as_secs_f64()*1000.)).unwrap_or_default();
            let after=score(&net,true,0,1237,"reversed")?.0;
            let (target,exact)=score(&net,false,0,1237,"reversed")?;
            let (remapped,rexact)=score(&net,false,64,1237,"reversed")?;
            let (familiar,fexact)=score(&net,false,0,1237,"familiar")?;
            let (combination,cexact)=score(&net,false,0,1237,"combination")?;
            writeln!(csv,"{seed},{arm},{source},{},{before:.6},{after:.6},{target_before:.6},{target:.6},{exact:.6},{remapped:.6},{rexact:.6},{wall:.4},{cpu},{familiar:.6},{fexact:.6},{combination:.6},{cexact:.6}",EXAMPLES+extra)?;
            csv.flush()?;println!("{arm} {seed}: paired={target:.3} exact={exact:.3}");
        }
    }
    Ok(())
}
#[test]
fn binding_splits_and_counterfactual_pairs(){
    let mut r=Random(123);
    for held in [false,true]{
        for _ in 0..128{
            let m=Mapping::new(&mut r,held);
            assert_ne!(m.a,m.b);assert_ne!(m.x,m.y);
            assert_eq!((m.a+m.x)%2,usize::from(held));assert_eq!((m.b+m.y)%2,usize::from(held));
            let a=m.sequence(false,0);let b=m.swap().sequence(false,0);
            assert_eq!(a[4],b[4]);assert_ne!(a[5],b[5]);
            assert_eq!(m.held_combination(),m.swap().held_combination());
        }
    }
}
