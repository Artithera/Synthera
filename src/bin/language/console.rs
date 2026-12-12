//! Plain, compact console presentation. No terminal control sequences or dependencies.
use super::*;
use synthera::train::{Metrics,TrainingSnapshot};

pub(super) fn count(n:u64)->String {
    let s=n.to_string();
    let mut out=String::with_capacity(s.len()+s.len()/3);
    for (i,c) in s.chars().enumerate() {
        if i>0 && (s.len()-i)%3==0 {out.push(',');}
        out.push(c);
    }
    out
}
pub(super) fn size(n:u64)->String {
    if n>=1<<30 {format!("{:.2} GiB",n as f64/(1u64<<30) as f64)}
    else if n>=1<<20 {format!("{:.2} MiB",n as f64/(1u64<<20) as f64)}
    else if n>=1<<10 {format!("{:.2} KiB",n as f64/1024.)}
    else {format!("{n} B")}
}
pub(super) fn duration(d:Duration)->String {
    let s=d.as_secs();
    format!("{:02}:{:02}:{:02}",s/3600,s/60%60,s%60)
}
pub(super) fn heading(s:&str) {
    println!("\n{:=<66}\n  {s}\n{:=<66}","","");
}
pub(super) fn field(name:&str,value:impl std::fmt::Display){
    println!("  {name:<22} {value}");
}
pub(super) fn stage(s:&str){println!("  > {s}");}
fn bar(done:u64,total:u64)->String {
    let filled=(done.min(total) as u128*24/total.max(1) as u128) as usize;
    format!("[{}{}]","#".repeat(filled),"-".repeat(24-filled))
}
pub(super) struct Progress {
    last:Instant,
    last_done:u64,
}
impl Progress {
    pub(super) fn new()->Self {Self{last:Instant::now(),last_done:0}}
    pub(super) fn update(&mut self,s:&TrainingSnapshot) {
        // At most one persistent line per five seconds; works in Git Bash,
        // Windows terminals, redirected files, and CI without escape codes.
        if s.epoch_bytes<=self.last_done || s.epoch_bytes>=s.epoch_total_bytes ||
            self.last.elapsed()<Duration::from_secs(5){return;}
        self.last=Instant::now();self.last_done=s.epoch_bytes;
        let p=100.*s.epoch_bytes as f64/s.epoch_total_bytes.max(1) as f64;
        let eta=s.eta().map(duration).unwrap_or_else(||"--:--:--".into());
        println!("  {} {:5.1}%  {} B/s  BPB {:.4}  ETA {}",
            bar(s.epoch_bytes,s.epoch_total_bytes),p,
            count(s.epoch_metrics.bytes_per_second().round() as u64),
            s.epoch_metrics.bits_per_byte(),eta);
    }
}
pub(super) fn training(s:&TrainingSnapshot) {
    println!("  {} 100.0%  {}",bar(s.epoch_bytes,s.epoch_total_bytes),duration(s.epoch_metrics.elapsed));
    field("Training BPB",format!("{:.4}",s.epoch_metrics.bits_per_byte()));
    field("Training accuracy",format!("{:.2}%",100.*s.epoch_metrics.accuracy()));
    field("Training perplexity",format!("{:.2}",s.epoch_metrics.perplexity()));
    field("Throughput",format!("{} B/s",count(s.epoch_metrics.bytes_per_second().round() as u64)));
    field("Processed",format!("{} / {}",size(s.epoch_bytes),size(s.epoch_total_bytes)));
    field("Lifetime exposure",size(s.trained_bytes));
    field("Optimizer updates",count(s.optimizer_steps));
    field("Gradients (avg / max)",format!("{:.3} / {:.3}",s.average_gradient_norm,s.maximum_gradient_norm));
    field("Clipping",format!("{:.2}%",100.*s.clipped_steps as f64/s.optimizer_steps.max(1) as f64));
    field("Learning rate",format!("{:.6} ({} adaptive reductions)",s.effective_learning_rate,s.adaptive_reductions));
}
pub(super) fn validation(score:&Metrics,previous:f64,baseline:f64,is_best:bool){
    println!("\n  VALIDATION{}",if is_best {"  |  NEW BEST"}else{""});
    let loss=score.bits_per_byte();
    field("Bits per byte",format!("{loss:.6} ({:+.6} vs previous)",loss-previous));
    field("Accuracy",format!("{:.2}%",score.accuracy()*100.));
    field("Perplexity",format!("{:.2}",score.perplexity()));
    field("Bigram reference",format!("{baseline:.6} ({:+.2}% improvement)",100.*(baseline-loss)/baseline.max(1e-9)));
}
pub(super) fn semantic(row:&str){
    let v:Vec<_>=row.split(',').collect();
    if v.len()==5 {
        field("Semantic questions",format!("{} / {}",v[0],v[1]));
        field("Contextual pairs",format!("{} / {}",v[2],v[3]));
        field("Mean log margin",v[4]);
    }else{field("Semantic results",row);}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn readable_units_and_bars(){
        assert_eq!(count(249972886),"249,972,886");
        assert_eq!(count(0),"0");
        assert_eq!(size(1048576),"1.00 MiB");
        assert_eq!(duration(Duration::from_secs(3661)),"01:01:01");
        assert_eq!(bar(0,100),"[------------------------]");
        assert_eq!(bar(50,100),"[############------------]");
        assert_eq!(bar(101,100),"[########################]");
    }
}
