//! CPU comparison. Every seed, model and domain has an isolated worker.
//! Calibration uses only the training split and is separate from timed runs.
use super::transformer::Transformer;
use super::*;
use std::time::Duration;
use synthera::substrate::{Architecture,Credit,Fabric,FabricState,Frame,Rates,Trainer};
const ARMS: [&str; 7] = [
    "adaptive",
    "fixed",
    "horizon",
    "local",
    "selective",
    "tf1",
    "tf2",
];
const RULE_ARMS: [&str; 9] = ["adaptive","fixed","reset","forecast","combined","shared-local","slow-recurrent","tf1","tf2"];
const CAPACITY_ARMS: [&str; 7] = ["fixed","fixed16","stored1024","all64","all256","all1024","tf2"];
const RELATION_ARMS:[&str;9]=["adaptive","fixed","combined","relational","relation-smooth","relation-forecast","smooth","forecast-sampled","tf2"];
const WIDTH_ARMS:[&str;5]=["fixed","wide32","wide64","wide128","tf2"];
const ROUTE_ARMS:[&str;7]=["fixed","all256","all1024","hier256","hier1024","grow-double","grow-gradual"];
const NEXT_ARMS:[&str;8]=["fixed","relation-forecast","binding","factor32","factor64","hier1024","balanced1024","grow-mature"];
const LONG_ARMS:[&str;4]=["fixed","combined","relation-forecast","tf2"];
const EXPOSURE: usize = 16 * 1024;
const POOL: usize = 128 * 1024;
const BUDGET: Duration = Duration::from_millis(125);
const GRID: [f32; 3] = [0.04, 0.15, 0.4];
type Episode = [(Signal, Signal); LEN];

fn inputs(task: &str, episode: &[u8]) -> Episode {
    let mut x = Signal::Start;
    std::array::from_fn(|t| {
        let y = sensor(task, episode[t]);
        (std::mem::replace(&mut x, y), y)
    })
}
trait FabricCandidate {
    fn train(&mut self,pairs:&Episode,rate:f32)->Result<usize>;
    fn reset(&mut self);
    fn observe(&mut self,input:Signal)->Result<()>;
    fn selected(&self)->usize;
    fn channels(&self)->Frame;
    fn symbols(&self)->[f32;256];
    fn rollout(&self,task:&str,data:&[u8])->Result<[String;2]>;
    fn counts(&self,task:&str)->(usize,usize,usize);
    fn width(&self)->usize;
    fn keys(&self)->usize;
}
struct Run<const W:usize>{net:Fabric<W>,learner:Trainer<W>,state:FabricState<W>}
impl<const W:usize> FabricCandidate for Run<W>{
    fn train(&mut self,pairs:&Episode,rate:f32)->Result<usize>{
        self.state.reset();
        Ok(self.learner.train(&mut self.net,&mut self.state,pairs,rate)?.population_updates)
    }
    fn reset(&mut self){self.state.reset();}
    fn observe(&mut self,input:Signal)->Result<()>{self.net.observe(&mut self.state,input)}
    fn selected(&self)->usize{self.state.selected().unwrap()}
    fn channels(&self)->Frame{self.net.channels(&self.state)}
    fn symbols(&self)->[f32;256]{self.net.symbols(&self.state)}
    fn width(&self)->usize{W}
    fn keys(&self)->usize{self.net.routing_keys()}
    fn counts(&self,task:&str)->(usize,usize,usize){
        let head=if continuous(task){D*W}else{W+256*(W+1)};
        (self.net.parameter_count(),self.net.recurrent_projection_parameters()+7*W+(self.net.routing_keys()-1)*W+W*W+head,self.net.eligible())
    }
    fn rollout(&self,task:&str,data:&[u8])->Result<[String;2]>{
        let mut fields=[String::new(),String::new()];
        if !continuous(task){return Ok(fields);}
        let mut state=self.net.state();
        let mut errors=[0f64;2];
        for episode in data.chunks_exact(LEN){
            state.reset();
            let pairs=inputs(task,episode);
            for(i,&(x,_))in pairs.iter().enumerate(){
                self.net.observe(&mut state,x)?;
                for(j,k)in [2,4].into_iter().enumerate(){
                    if let Some((_,Signal::Channels(y)))=pairs.get(i+k-1){
                        let p=self.net.predict_latent(&state,k)?;
                        errors[j]+=0.5*f64::from((p[0]-y[0]).powi(2)+(p[1]-y[1]).powi(2));
                    }
                }
            }
        }
        for(j,k)in [2,4].into_iter().enumerate(){
            let count=(data.len()/LEN)*(LEN+1-k);
            fields[j]=format!("{:.7}",(errors[j]/count as f64).sqrt());
        }
        Ok(fields)
    }
}
fn fabric<const W:usize>(arm:&str,config:Config,architecture:Architecture,credit:Credit,horizon:usize)->Result<Candidate>{
    let net=Fabric::<W>::with_architecture(config,architecture)?;
    let state=net.state();
    let learner=Trainer::<W>::with_policy(credit,horizon)?
        .with_shared_reset(if matches!(arm,"reset"|"combined"){8}else{0})?
        .with_forecast_decode(if matches!(arm,"forecast"|"combined"|"relation-forecast"|"forecast-sampled"){0.25}else{0.})?
        .with_forecast_stride(if matches!(arm,"relation-forecast"|"forecast-sampled"){2}else{1})?
        .with_smoothing(if matches!(arm,"smooth"|"relation-smooth"){0.05}else{0.})?
        .with_rates(if arm=="slow-recurrent"{Rates{recurrent:0.5,..Rates::default()}}else{Rates::default()})?;
    Ok(Candidate::Fabric(Box::new(Run{net,learner,state})))
}
enum Candidate {
    Fabric(Box<dyn FabricCandidate>),
    Control(Box<Transformer>),
}
impl Candidate {
    fn new(arm:&str,seed:u64)->Result<Self>{
        let (credit,horizon)=match arm{
            "tf1"|"tf2"=>return Ok(Self::Control(Box::new(Transformer::new(seed,if arm=="tf1"{1}else{2})))),
            "horizon"=>(Credit::Full,4),
            "local"=>(Credit::Local,1),
            "shared-local"=>(Credit::SharedLocal,1),
            "selective"=>(Credit::Selective,1),
            _=>(Credit::Full,1),
        };
        let mut config=Config{seed,..Config::default()};
        let architecture=Architecture{
            relational:matches!(arm,"relational"|"relation-smooth"|"relation-forecast"),
            hierarchical:matches!(arm,"hier256"|"hier1024"|"grow-double"|"grow-gradual"|"balanced1024"|"grow-mature"),
            gradual_growth:arm=="grow-gradual",
            binding:arm=="binding",
            factorized:matches!(arm,"factor32"|"factor64"),
            balanced:matches!(arm,"balanced1024"|"grow-mature"),
            mature_growth:arm=="grow-mature",
        };
        match arm{
            "fixed"|"wide32"|"wide64"|"wide128"|"factor32"|"factor64"|"binding" => config.growth_window=0,
            "fixed16"=>{config.initial=16;config.growth_window=0;}
            "stored1024"=>{config.populations=1024;config.growth_window=0;}
            "all64"|"all256"|"all1024"|"hier256"|"hier1024"|"balanced1024"=>{
                config.populations=match arm{"all64"=>64,"all256"|"hier256"=>256,_=>1024};
                config.initial=config.populations;config.growth_window=0;
            }
            "grow-double"|"grow-gradual"|"grow-mature"=>{config.populations=256;config.growth_window=2048;}
            _=>{}
        }
        match arm{
            "wide32"|"factor32"=>fabric::<32>(arm,config,architecture,credit,horizon),
            "wide64"|"factor64"=>fabric::<64>(arm,config,architecture,credit,horizon),
            "wide128"=>fabric::<128>(arm,config,architecture,credit,horizon),
            _=>fabric::<16>(arm,config,architecture,credit,horizon),
        }
    }
    fn train(&mut self, pairs: &Episode, rate: f32) -> Result<usize> {
        match self {
            Self::Control(m) => {
                m.train(pairs, rate)?;
                Ok(LEN)
            }
            Self::Fabric(m)=>m.train(pairs,rate),
        }
    }
    fn evaluate(&mut self, task: &str, data: &[u8]) -> Result<Score> {
        let mut score = Score::default();
        for episode in data.chunks_exact(LEN) {
            if let Self::Fabric(m)=self{m.reset();}
            let mut x = Signal::Start;
            for (t, &b) in episode.iter().enumerate() {
                let y = sensor(task, b);
                match self {
                    Self::Fabric(m)=>{
                        m.observe(x)?;
                        score.visit(m.selected());
                        match y{
                            Signal::Channels(f)=>vector(&mut score,m.channels(),f,b,t),
                            _=>score.symbol_at(task,t,b,&m.symbols()),
                        }
                    }
                    Self::Control(m) => {
                        m.forward(t, x);
                        match y {
                            Signal::Channels(f) => vector(&mut score, m.channels(t), f, b,t),
                            _ => score.symbol_at(task,t,b, &m.symbols(t)),
                        }
                    }
                }
                x = y;
            }
        }
        Ok(score)
    }
    fn rollout(&self,task:&str,data:&[u8])->Result<[String;2]>{
        match self{Self::Fabric(m)=>m.rollout(task,data),_=>Ok([String::new(),String::new()])}
    }
    fn width_keys(&self)->(usize,usize){
        match self{Self::Fabric(m)=>(m.width(),m.keys()),_=>(D,0)}
    }
    fn counts(&self, task: &str) -> (usize, usize, usize) {
        let head = if continuous(task) {
            D * D
        } else {
            D + 256 * (D + 1)
        };
        match self {
            Self::Control(m) => {
                let common = (257 + LEN + 256 + 16 + D) * D;
                (m.parameters(), m.parameters() - common + D + head, 0)
            }
            Self::Fabric(m)=>m.counts(task),
        }
    }
}
fn vector(score: &mut Score, p: Frame, y: Frame, b: u8,t:usize) {
    let bin = |x: f32| ((x + 1.) * 3.5).round().clamp(0., 7.) as u8;
    let correct=usize::from(bin(p[0]) + 8 * bin(p[1]) == b);
    let squared=0.5 * f64::from((p[0] - y[0]).powi(2) + (p[1] - y[1]).powi(2));
    score.correct+=correct;
    score.squared+=squared;
    score.vectors+=1;
    if t>=2 {score.late_count+=1;score.late_correct+=correct;score.late_squared+=squared;}
}
fn metric(score: &Score, n: usize) -> f64 {
    if score.vectors == 0 {
        score.bits / n as f64
    } else {
        (score.squared / n as f64).sqrt()
    }
}
fn goal(task: &str) -> f64 {
    match task {
        "language" => 5.,
        "symbols" => 4.5,
        "motion" => 0.55,
        "math" => 0.65,
        _ => unreachable!(),
    }
}
fn cpu() -> Result<Duration> {
    train::process_cpu_time().ok_or_else(|| "comparison requires a process CPU clock".into())
}

pub(super) fn study(args: &[String]) -> Result<()> {study_variant(args,"original")}
pub(super) fn study_variant(args:&[String],kind:&str)->Result<()> {
    if args.len()!=3{return Err("comparison studies require TRAIN VALID NEW_DIRECTORY".into());}
    let (arms,tasks):(&[&str],&[&str])=match kind {
        "original"=>(&ARMS,&TASKS),
        "rules"=>(&RULE_ARMS,&["symbols","math","language"]),
        "capacity"=>(&CAPACITY_ARMS,&TASKS),
        "relation"=>(&RELATION_ARMS,&TASKS),
        "width"=>(&WIDTH_ARMS,&TASKS),
        "routing"=>(&ROUTE_ARMS,&TASKS),
        "next"=>(&NEXT_ARMS,&TASKS),
        "language-long"=>(&LONG_ARMS,&["language"]),
        _=>return Err("invalid study kind".into()),
    };
    cpu()?;
    let out=prepare(args,POOL)?;
    if kind!="original"{reference_report(out,tasks)?;}
    let mut csv = File::create(out.join("comparison.csv"))?;
    writeln!(csv,"seed,task,arm,rate,endpoint,examples,metric,goal,met,accuracy,wall_ms,cpu_ms,eval_ms,peak_bytes,stored,active,eligible,credit_fraction,rmse2,rmse4,alphabet_mass,conditional_symbol_bits,conditional_symbol_accuracy,after_two_metric,after_two_accuracy,visited,effective_populations,seen_replay_metric,seen_replay_accuracy,seen_alphabet_mass,seen_conditional_bits,width,routing_key_upper_bound")?;
    let mut tuning = File::create(out.join("calibration.csv"))?;
    writeln!(tuning, "task,arm,rate,metric,wall_ms,cpu_ms")?;
    let start = Instant::now();
    for &task in tasks {
        let train = fs::read(out.join(format!("{task}.train")))?;
        let mut rates = [0.; 3];
        // One calibration per family. All fabric ablations inherit the same
        // rate. No validation input is used to pick steps or hyperparameters.
        for (slot, arm) in ["adaptive", "tf1", "tf2"].into_iter().enumerate() {
            let mut best = f64::INFINITY;
            for rate in GRID {
                let mut m = Candidate::new(arm, SEEDS[0])?;
                let now = Instant::now();
                let c = cpu()?;
                for e in train[..4096].chunks_exact(LEN) {
                    m.train(&inputs(task, e), rate)?;
                }
                let wall=ms(now.elapsed());
                let cpu_ms=ms(cpu()? - c);
                let loss = metric(&m.evaluate(task, &train[4096..5120])?, 1024);
                writeln!(
                    tuning,
                    "{task},{arm},{rate},{loss},{},{}",
                    wall,
                    cpu_ms
                )?;
                if loss < best {
                    best = loss;
                    rates[slot] = rate;
                }
            }
        }
        for (k, seed) in SEEDS.into_iter().enumerate() {
            for i in 0..arms.len() {
                if start.elapsed().as_secs() >= 180 {
                    return Err("comparison time limit".into());
                }
                let arm = arms[(i + 3 * k) % arms.len()];
                let rate = rates[match arm {
                    "tf1" => 1,
                    "tf2" => 2,
                    _ => 0,
                }];
                let result = Command::new(env::current_exe()?)
                    .arg("compare-worker")
                    .arg(out)
                    .arg(task)
                    .arg(arm)
                    .arg(seed.to_string())
                    .arg(rate.to_string())
                    .arg(if kind=="language-long"{"long"}else{"short"})
                    .output()?;
                if !result.status.success() {
                    return Err(format!(
                        "{task}/{arm}/{seed}: {}",
                        String::from_utf8_lossy(&result.stderr)
                    )
                    .into());
                }
                csv.write_all(&result.stdout)?;
                csv.flush()?;
            }
            println!("completed {task} seed {seed}");
        }
    }
    Ok(())
}
fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}
pub(super) fn worker(args: &[String]) -> Result<()> {
    if !matches!(args.len(),5|6){
        return Err("invalid comparison worker".into());
    }
    let long=match args.get(5).map(String::as_str).unwrap_or("short"){
        "short"=>false,"long"=>true,_=>return Err("invalid comparison endpoint".into())
    };
    let exposure_limit=if long{POOL}else{EXPOSURE};
    let cpu_budget=if long{Duration::from_secs(1)}else{BUDGET};
    let root = Path::new(&args[0]);
    let (task, arm) = (args[1].as_str(), args[2].as_str());
    let seed = args[3].parse()?;
    let rate = args[4].parse()?;
    if !TASKS.contains(&task)
        || !(ARMS.contains(&arm)||RULE_ARMS.contains(&arm)||CAPACITY_ARMS.contains(&arm)||RELATION_ARMS.contains(&arm)||WIDTH_ARMS.contains(&arm)||ROUTE_ARMS.contains(&arm)||NEXT_ARMS.contains(&arm))
        || !SEEDS.contains(&seed)
        || !GRID.contains(&rate)
    {
        return Err("invalid comparison settings".into());
    }
    let read = |suffix: &str, len| {
        prefix(
            root.join(format!("{task}.{suffix}"))
                .to_str()
                .ok_or("invalid path")?,
            len,
        )
    };
    let data = read("train", POOL)?;
    let valid = read("valid", VALID)?;
    audit(&data, &valid)?;
    let mut m = Candidate::new(arm, seed)?;
    let mut updates = 0;
    let mut timed = false;
    let (mut elapsed, mut spent) = (Duration::ZERO, Duration::ZERO);
    let worker_start=Instant::now();
    let (mut clock, mut c) = (Instant::now(), cpu()?);
    for (i, e) in data.chunks_exact(LEN).enumerate() {
        updates += m.train(&inputs(task, e), rate)?;
        let n = (i + 1) * LEN;
        let current = spent + (cpu()? - c);
        if current >= Duration::from_secs(5) || worker_start.elapsed()>=Duration::from_secs(30) {
            return Err("worker time limit".into());
        }
        let budget = !timed && current >= cpu_budget;
        let exposure = n <= exposure_limit && n % (if long{16384}else{4096}) == 0;
        if !(exposure || budget) {
            continue;
        }
        elapsed += clock.elapsed();
        spent = current;
        let now = Instant::now();
        let s = m.evaluate(task, &valid)?;
        let eval = ms(now.elapsed());
        let [two, four] = m.rollout(task, &valid)?;
        let loss = metric(&s, VALID);
        if !loss.is_finite() {
            return Err("nonfinite validation score".into());
        }
        let (stored, active, eligible) = m.counts(task);
        let (width,keys)=m.width_keys();
        let diagnostic=diagnostic_fields(&s);
        let replay=m.evaluate(task,&data[n.saturating_sub(VALID)..n])?;
        let replay_count=n.min(VALID);
        let replay_field=|v:f64|if replay.alphabet_count==0{String::new()}else{format!("{:.7}",v/replay.alphabet_count as f64)};
        let seen=format!("{:.7},{:.7},{},{}",metric(&replay,replay_count),replay.accuracy(),replay_field(replay.alphabet_mass),replay_field(replay.alphabet_bits));
        let peak = train::estimated_peak_rss_bytes()
            .map(|p| p.to_string())
            .unwrap_or_default();
        for (record, label) in [(budget, "cpu"), (exposure, "data")] {
            if !record {
                continue;
            }
            println!("{seed},{task},{arm},{rate},{label},{n},{loss:.7},{},{},{:.7},{:.4},{:.4},{eval:.4},{peak},{stored},{active},{eligible},{:.5},{two},{four},{diagnostic},{seen},{width},{keys}",
                goal(task),loss<=goal(task),s.accuracy(),ms(elapsed),ms(spent),updates as f64/n as f64);
        }
        timed |= budget;
        if timed && n >= exposure_limit {
            return Ok(());
        }
        clock = Instant::now();
        c = cpu()?;
    }
    // A fast candidate may finish the whole finite corpus before the clock
    // reaches the requested CPU endpoint. Report that missing endpoint rather
    // than treating its equal-exposure results as a failed model.
    if !timed{eprintln!("warning: {task}/{arm}/{seed} exhausted training pool before CPU endpoint");}
    Ok(())
}

fn diagnostic_fields(s:&Score)->String{
    let optional=|v:f64,n:usize|if n==0{String::new()}else{format!("{:.7}",v/n as f64)};
    let late=if s.late_count==0{String::new()}else if s.vectors>0{
        format!("{:.7}",(s.late_squared/s.late_count as f64).sqrt())
    }else{optional(s.late_bits,s.late_count)};
    let count=s.visits.iter().sum::<u64>().max(1) as f64;
    let entropy=s.visits.iter().filter(|&&n|n>0).map(|&n|{
        let p=n as f64/count;-p*p.ln()
    }).sum::<f64>();
    let visited=s.visits.iter().filter(|&&n|n>0).count();
    let effective=if visited==0{String::new()}else{format!("{:.5}",entropy.exp())};
    format!("{},{},{},{late},{},{visited},{effective}",
        optional(s.alphabet_mass,s.alphabet_count),
        optional(s.alphabet_bits,s.alphabet_count),
        optional(s.alphabet_correct as f64,s.alphabet_count),
        optional(s.late_correct as f64,s.late_count))
}

// A causal reference deliberately knows the rule family, but not its
// episode-specific parameters. It infers them only from two past inputs.
fn rule_prediction(task:&str,a:u8,b:u8)->Option<u8>{
    match task{
        "symbols"=>{
            if !(b'a'..=b'p').contains(&a)||!(b'a'..=b'p').contains(&b){return None;}
            let rot=|x:u8|((x<<1)&15)|(x>>3);
            let mask=rot(a-b'a')^(b-b'a');
            Some(b'a'+(rot(b-b'a')^mask))
        }
        "math"=>{
            let x=(2*i32::from(b%8)-i32::from(a%8)).rem_euclid(8);
            let y=(2*i32::from(b/8)-i32::from(a/8)).rem_euclid(8);
            Some((x+8*y) as u8)
        }
        _=>None
    }
}
fn reference_report(out:&Path,tasks:&[&str])->Result<()> {
    let mut csv=File::create(out.join("references.csv"))?;
    writeln!(csv,"task,reference,metric,accuracy,alphabet_mass,conditional_symbol_bits,conditional_symbol_accuracy,after_two_metric,after_two_accuracy,visited,effective_populations")?;
    for &task in tasks{
        let data=fs::read(out.join(format!("{task}.train")))?;
        let valid=fs::read(out.join(format!("{task}.valid")))?;
        let mut counts=vec![[1u32;256];257];
        for e in data[..EXPOSURE].chunks_exact(LEN){
            let mut prev=256;
            for &b in e{counts[prev][b as usize]+=1;prev=b as usize;}
        }
        let names: &[&str]=if continuous(task){
            if task=="math"{&["mean","copy","rule_family"]}else{&["mean","copy"]}
        }else if task=="symbols"{
            &["uniform256","uniform16","bigram","copy","rule_family"]
        }else{&["uniform256","bigram","copy"]};
        for &name in names{
            let mut s=Score::default();
            for e in valid.chunks_exact(LEN){
                for (t,&b) in e.iter().enumerate(){
                    let last=t.checked_sub(1).map(|i|e[i]);
                    let predicted=match name {
                        "copy"=>last,
                        "rule_family" if t>=2=>rule_prediction(task,e[t-2],e[t-1]),
                        _=>None
                    };
                    if continuous(task){
                        let y=match sensor(task,b){Signal::Channels(x)=>x,_=>unreachable!()};
                        let p=match predicted.map(|x|sensor(task,x)){Some(Signal::Channels(x))=>x,_=>[0.;D]};
                        vector(&mut s,p,y,b,t);
                    }else{
                        let mut p=[1./256.;256];
                        if name=="bigram"{
                            let row=&counts[last.map(usize::from).unwrap_or(256)];
                            let total=row.iter().sum::<u32>() as f32;
                            for (x,&n) in p.iter_mut().zip(row){*x=n as f32/total;}
                        }else if name=="uniform16" || (name=="rule_family"&&predicted.is_none()){
                            p.fill(0.);
                            for x in &mut p[b'a' as usize..=b'p' as usize]{*x=1./16.;}
                        }
                        if let Some(x)=predicted{p.fill(0.001/256.);p[x as usize]+=0.999;}
                        s.symbol_at(task,t,b,&p);
                    }
                }
            }
            let diag=diagnostic_fields(&s);
            writeln!(csv,"{task},{name},{:.7},{:.7},{diag}",metric(&s,valid.len()),s.accuracy())?;
        }
    }
    Ok(())
}

#[test]
fn rule_reference_is_causal_and_solves_held_out_transitions(){
    for task in ["math","symbols"]{
        let valid=series(task,VALID,true);
        for e in valid.chunks_exact(LEN){
            for t in 2..LEN{assert_eq!(rule_prediction(task,e[t-2],e[t-1]),Some(e[t]));}
        }
    }
}
#[test]
fn conditional_symbol_diagnostic_separates_vocabulary_mass(){
    let mut s=Score::default();
    let mut p=[0.8/240.;256];
    for x in &mut p[b'a' as usize..=b'p' as usize]{*x=0.2/16.;}
    s.symbol_at("symbols",2,b'a',&p);
    assert!((s.alphabet_mass-0.2).abs()<1e-6);
    assert!((s.alphabet_bits-4.).abs()<1e-6);
    assert!(s.bits>6.);
    assert_eq!(s.late_count,1);
    s.visit(1023);assert_eq!(s.visits[1023],1);
}
