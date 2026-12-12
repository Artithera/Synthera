//! Causal chunk content encoder. Dense coarse transforms run only at events,
//! including during training. Boundary choices are detached; confidence
//! smoothing and a mean-rate regularizer train the cosine router.
use super::{Rng,INPUTS,VOCAB,sigmoid};
pub(crate) const D:usize=32;
const EMB:usize=INPUTS*D;
const STAGE:usize=1+2*D+2*D*D;
const HEAD:usize=EMB+2*STAGE;
pub(crate) const PARAMS:usize=HEAD+VOCAB*D;
const SCALE:f32=0.176776695;
const TARGET:f32=0.25;
const RATIO:f32=0.03;
pub(crate) type V=[f32;D];

/// Optional controller for a stage pinned at its forced maximum length.
/// Only optional decisions can move across the threshold. Forced events
/// consume part of the target event budget. Use the previous window only.
pub(crate) fn calibrate_slow<'a>(weights:&mut [f32], traces:impl Iterator<Item=&'a Trace>, lr:f32) {
    let mut logits=Vec::new();
    let (mut inputs,mut forced,mut actual)=(0usize,0usize,0usize);
    for e in traces.filter_map(|trace|trace.slow.as_ref()) {
        inputs+=1;
        actual+=usize::from(e.event);
        if e.old.count>=8 {forced+=1;}
        else if e.old.count>=2 {
            let p=e.p.clamp(1e-6,1.-1e-6);
            logits.push((p/(1.-p)).ln());
        }
    }
    if logits.is_empty() || inputs<8 || lr==0. {return;}
    let target=(inputs as f32*TARGET).round() as usize;
    if target==actual {return;}
    logits.sort_unstable_by(|a,b|b.total_cmp(a));
    let wanted=target.saturating_sub(forced).min(logits.len());
    let offset=if actual<target {
        (-logits[wanted.saturating_sub(1)]+0.01).max(0.)
    }else{
        (-logits[wanted.min(logits.len()-1)]-0.01).min(0.)
    };
    // Bound the direct bias step separately from gradient momentum.
    weights[EMB+STAGE]+=offset.clamp(-0.25,0.25)*lr.min(1.);
}
#[derive(Clone,Copy,Default,Debug)]
struct Stage {
    prev:V,sum:V,h:V,smooth:V,count:usize,
}
#[derive(Clone,Default,Debug)]
pub(crate) struct State {
    x:V,stages:[Stage;2],
    pub steps:u64,pub writes:[f64;2],pub boundaries:[u64;2],
    pub decisions:[u64;2],
}
#[derive(Clone,Debug)]
struct Event {
    old:Stage,input:V,h:V,p:f32,event:bool,eligible:bool,
}
#[derive(Clone,Debug)]
pub(crate) struct Trace {
    x:V,features:V,prior_context:V,
    medium:Option<Event>,slow:Option<Event>,
}
impl Trace {
    pub(crate) fn event_rates(&self)->[Option<f32>;2] {
        [&self.medium,&self.slow].map(|t|t.as_ref().map(|e|u8::from(e.event) as f32))
    }
    pub(crate) fn probabilities(&self)->[Option<f32>;2] {
        [&self.medium,&self.slow].map(|t|t.as_ref().filter(|e|e.eligible).map(|e|e.p))
    }
}
#[derive(Clone,Copy,PartialEq,Eq)]
pub(crate) enum Mode { Learned,Fixed,Local,Ordered,Integrated,Semantic,Stable,Wide }
impl Mode {
    pub(crate) fn ordered(self)->bool {matches!(self,Self::Ordered|Self::Integrated|Self::Semantic|Self::Stable|Self::Wide)}
    pub(crate) fn integrated(self)->bool {matches!(self,Self::Integrated|Self::Semantic|Self::Stable|Self::Wide)}
    pub(crate) fn semantic(self)->bool {matches!(self,Self::Semantic|Self::Stable|Self::Wide)}
    pub(crate) fn stable(self)->bool {matches!(self,Self::Stable|Self::Wide)}
    pub(crate) fn wide(self)->bool {self==Self::Wide}
    fn learned(self)->bool {self!=Self::Fixed && self!=Self::Local}
}
impl State {
    pub(crate) fn reset_slow(&mut self) { self.stages[1]=Stage::default(); }
    pub(crate) fn context(&self)->V {
        std::array::from_fn(|j|self.x[j]+0.5*self.stages[0].smooth[j]+0.5*self.stages[1].smooth[j])
    }
}
impl Trace {
    pub(crate) fn prior_context(&self)->&V {&self.prior_context}
}
pub(crate) fn embedding(w:&[f32],input:u16)->&[f32] {&w[input as usize*D..(input as usize+1)*D]}
fn lane(j:usize,pos:usize,mode:Mode)->usize {if mode.ordered(){(j+pos*7)%D}else{j}}
pub(crate) fn extend(w:&mut Vec<f32>,width:usize,banks:usize,mode:Mode,seed:u64){
    if !mode.integrated(){return;}
    w.resize(PARAMS+2*width,0.);
    if mode.semantic() {
        let mut rng=Rng::new(seed^0x8a7b5913);
        w.extend((0..banks*D).map(|_|(rng.float()-0.5)*0.2));
    }
    if mode.wide(){w.extend(initialize(seed^0x191c727a));}
}
pub(crate) fn bank_score(w:&[f32],width:usize,bank:usize,input:u16,context:&V)->f32 {
    let at=PARAMS+2*width+bank*D;
    let e=embedding(w,input);
    w[at..at+D].iter().zip(e.iter().zip(context)).map(|(k,(a,b))|k*(a+b)).sum::<f32>()*SCALE
}
pub(crate) fn wide_offset(width:usize,banks:usize)->usize {PARAMS+2*width+banks*D}
pub(crate) fn bounded_bank_score(w:&[f32],width:usize,bank:usize,input:u16,context:&V,mode:Mode)->f32 {
    let raw=bank_score(w,width,bank,input,context);if mode.stable(){raw.tanh()}else{raw}
}
pub(crate) fn bounded_drive(w:&[f32],width:usize,j:usize,input:u16,context:&V,mode:Mode)->f32 {
    if !mode.stable(){return drive(w,width,j,input,context);}
    0.25*(w[PARAMS+j].tanh()*embedding(w,input)[j%D].tanh()+w[PARAMS+width+j].tanh()*context[j%D])
}
pub(crate) fn bounded_drive_reverse(w:&[f32],grad:&mut[f32],width:usize,j:usize,input:u16,context:&V,delta:f32,prior:&mut V,mode:Mode){
    if !mode.stable(){drive_reverse(w,grad,width,j,input,context,delta,prior);return;}
    let lane=j%D;let e=input as usize*D+lane;
    let a=w[PARAMS+j].tanh();let b=w[PARAMS+width+j].tanh();let d=0.25*delta;
    let x=w[e].tanh();
    grad[PARAMS+j]+=d*(1.-a*a)*x;grad[PARAMS+width+j]+=d*(1.-b*b)*context[lane];
    grad[e]+=d*a*(1.-x*x);prior[lane]+=d*b;
}
pub(crate) fn drive(w:&[f32],width:usize,j:usize,input:u16,context:&V)->f32 {
    w[PARAMS+j]*embedding(w,input)[j%D]+w[PARAMS+width+j]*context[j%D]
}
pub(crate) fn drive_reverse(w:&[f32],grad:&mut[f32],width:usize,j:usize,input:u16,context:&V,delta:f32,prior:&mut V){
    let lane=j%D;let e=input as usize*D+lane;
    grad[PARAMS+j]+=delta*w[e];grad[PARAMS+width+j]+=delta*context[lane];
    grad[e]+=delta*w[PARAMS+j];prior[lane]+=delta*w[PARAMS+width+j];
}
pub(crate) fn bank_reverse(w:&[f32],grad:&mut[f32],width:usize,bank:usize,input:u16,context:&V,delta:f32,prior:&mut V){
    let at=PARAMS+2*width+bank*D;
    for j in 0..D {
        let e=input as usize*D+j;
        grad[at+j]+=delta*SCALE*(w[e]+context[j]);
        let d=delta*SCALE*w[at+j];grad[e]+=d;prior[j]+=d;
    }
}
pub(crate) fn initialize(seed:u64)->Vec<f32>{
    let mut rng=Rng::new(seed^0xb8ac_4213);
    let mut w=vec![0.;PARAMS];
    for x in &mut w[..EMB] {*x=(rng.float()-0.5)*0.6;}
    for k in 0..2 {
        let at=EMB+k*STAGE;
        w[at]=-0.5;
        for x in &mut w[at+1..at+1+2*D] {*x=1.+(rng.float()-0.5)*0.1;}
        let a=at+1+2*D;
        for x in &mut w[a..a+2*D*D] {*x=(rng.float()-0.5)*0.1;}
        for j in 0..D {w[a+j*D+j]+=0.8;w[a+D*D+j*D+j]+=0.7;}
    }
    // Neutral residual head makes upgrading an existing checkpoint safe.
    w
}
fn similarity(w:&[f32],x:&V,prev:&V)->(V,V,f32,f32,f32){
    let mut q=[0.;D];let mut k=[0.;D];
    let(mut qq,mut kk,mut dot)=(1e-6,1e-6,0.);
    for j in 0..D {
        q[j]=w[1+j]*x[j];k[j]=w[1+D+j]*prev[j];
        qq+=q[j]*q[j];kk+=k[j]*k[j];dot+=q[j]*k[j];
    }
    let (qn,kn)=(qq.sqrt(),kk.sqrt());
    (q,k,qn,kn,dot/(qn*kn))
}
fn step(w:&[f32],st:&mut Stage,input:&V,mode:Mode,max:usize)->Event {
    let old=*st;
    let eligible=old.count>=1;
    let p=if mode==Mode::Fixed {TARGET}
        else if eligible {sigmoid(w[0]+4.*(0.5-similarity(w,input,&old.prev).4))}
        else {0.};
    let event=if mode==Mode::Fixed {old.count>=4}
        else {old.count>=max || (old.count>=2 && p>=0.5)};
    let mut h=old.h;
    if event {
        let a=1+2*D;let inv=1./old.count as f32;
        for j in 0..D {
            let mut z=0.;
            for i in 0..D {
                z+=w[a+j*D+i]*old.sum[i]*inv+w[a+D*D+j*D+i]*old.h[i];
            }
            h[j]=z.tanh();
        }
        let alpha=0.5+0.5*p;
        for j in 0..D {st.smooth[j]=old.smooth[j]+alpha*(h[j]-old.smooth[j]);}
        st.h=h;st.sum=*input;st.count=1;
    } else {
        // Position-dependent permutation preserves order at linear cost.
        for j in 0..D {st.sum[lane(j,old.count,mode)]+=input[j];}
        st.count+=1;
    }
    st.prev=*input;
    Event{old,input:*input,h,p,event,eligible}
}
pub(crate) fn forward(w:&[f32],st:&mut State,input:u16,bus:&[f32],
    logits:&mut[f32;VOCAB],mode:Mode,record:bool)->Option<Box<Trace>> {
    let prior_context=if mode.integrated(){st.context()}else{[0.;D]};
    let old_x=st.x;let mut x=[0.;D];
    for j in 0..D {
        x[j]=(w[input as usize*D+j]+0.6*old_x[j]+0.2*old_x[(j+D-1)%D]+2.*bus[j%bus.len()]).tanh();
    }
    let mut medium=None;let mut slow=None;
    if mode!=Mode::Local {
        let m=step(&w[EMB..EMB+STAGE],&mut st.stages[0],&x,mode,12);
        if m.event {
            let value=st.stages[0].smooth;
            slow=Some(step(&w[EMB+STAGE..HEAD],&mut st.stages[1],&value,mode,8));
        }
        medium=Some(m);
    }
    for (i,e) in [&medium,&slow].into_iter().enumerate() {
        if let Some(e)=e {
            if e.eligible {st.writes[i]+=f64::from(e.p);st.decisions[i]+=1;}
            st.boundaries[i]+=u64::from(e.event);
        }
    }
    let mut features=x;
    for j in 0..D {features[j]+=0.5*st.stages[0].smooth[j]+0.5*st.stages[1].smooth[j];}
    for (row,logit) in w[HEAD..PARAMS].chunks_exact(D).zip(logits.iter_mut()) {
        *logit+=SCALE*row.iter().zip(features).map(|(a,b)|a*b).sum::<f32>();
    }
    st.x=x;st.steps+=1;
    record.then(||Box::new(Trace{x,features,prior_context,medium,slow}))
}
#[derive(Clone,Copy,Default)]
struct Adj {prev:V,sum:V,h:V,smooth:V}
#[derive(Default)]
pub(crate) struct Backward {x:V,stages:[Adj;2],pub slow_scale:Option<f32>}
fn reverse_step(w:&[f32],grad:&mut[f32],e:&Event,adj:&mut Adj,mode:Mode,mean:f32,limit:usize,scale:Option<f32>)->V {
    let d=*adj;let mut old=Adj::default();
    let mut dx=[0.;D];let mut dp=0.;
    for j in 0..D {dx[j]=d.prev[j]+d.sum[lane(j,if e.event{0}else{e.old.count},mode)];}
    if e.event {
        let alpha=0.5+0.5*e.p;
        let a=1+2*D;let inv=1./e.old.count as f32;
        for j in 0..D {
            dp+=0.5*d.smooth[j]*(e.h[j]-e.old.smooth[j]);
            old.smooth[j]=(1.-alpha)*d.smooth[j];
            let dh=(d.h[j]+alpha*d.smooth[j])*(1.-e.h[j]*e.h[j]);
            for i in 0..D {
                let ai=a+j*D+i;let bi=a+D*D+j*D+i;
                grad[ai]+=dh*e.old.sum[i]*inv;grad[bi]+=dh*e.old.h[i];
                old.sum[i]+=dh*w[ai]*inv;old.h[i]+=dh*w[bi];
            }
        }
    } else {old.sum=d.sum;old.h=d.h;old.smooth=d.smooth;}
    if e.eligible && mode.learned() {
        // Smoothing supplies the task gradient at actual boundaries. The
        // mean-rate objective supplies a gradient at every eligible input.
        let mut calibration=0.;
        if mode.stable() {
            // Straight-through derivative of squared observed event-rate error.
            // Mandatory minimum/maximum events do not have a learnable choice.
            if e.old.count>=2 && e.old.count<limit {
                let error=2.*RATIO*(mean-TARGET);
                if let Some(scale)=scale {
                    // Straight through logit correction. Normalize by actual
                    // slow inputs instead of bytes. Only the rate term gets
                    // the bounded surrogate slope, never the task gradient.
                    calibration=error*scale*(e.p*(1.-e.p)).max(0.1);
                }else{dp+=error;}
            }
        }else{dp+=2.*RATIO*(mean-TARGET);}
        let (q,k,qn,kn,cos)=similarity(w,&e.input,&e.old.prev);
        let dz=dp*e.p*(1.-e.p)+calibration;
        grad[0]+=dz;
        for j in 0..D {
            let dq=-4.*dz*(k[j]/(qn*kn)-cos*q[j]/(qn*qn));
            let dk=-4.*dz*(q[j]/(qn*kn)-cos*k[j]/(kn*kn));
            grad[1+j]+=dq*e.input[j];grad[1+D+j]+=dk*e.old.prev[j];
            dx[j]+=dq*w[1+j];old.prev[j]+=dk*w[1+D+j];
        }
    }
    *adj=old;dx
}
impl Backward {
    pub(crate) fn add_prior_context(&mut self,prior:&V){
        for j in 0..D {self.x[j]+=prior[j];self.stages[0].smooth[j]+=0.5*prior[j];self.stages[1].smooth[j]+=0.5*prior[j];}
    }
    pub(crate) fn reverse(&mut self,w:&[f32],grad:&mut[f32],tr:&Trace,input:u16,
        error:&[f32;VOCAB],dbus:&mut[f32],detach:bool,mode:Mode,means:[f32;2]){
        if detach {self.x=[0.;D];self.stages=[Adj::default();2];}
        let mut dx=self.x;
        let mut shared=[0.;D];
        // Contiguous output rows; accumulate a single shared adjoint.
        for ((row,drow),&e) in w[HEAD..PARAMS].chunks_exact(D).zip(grad[HEAD..PARAMS].chunks_exact_mut(D)).zip(error) {
            let d=e*SCALE;
            for (g,&x) in drow.iter_mut().zip(&tr.features){*g+=d*x;}
            for ((a,b),&v) in dx.iter_mut().zip(&mut shared).zip(row){let z=d*v;*a+=z;*b+=z;}
        }
        if mode!=Mode::Local {for j in 0..D {self.stages[0].smooth[j]+=0.5*shared[j];self.stages[1].smooth[j]+=0.5*shared[j];}}
        if let Some(s)=&tr.slow {
            let ds=reverse_step(&w[EMB+STAGE..HEAD],&mut grad[EMB+STAGE..HEAD],
                s,&mut self.stages[1],mode,means[1],8,self.slow_scale);
            for j in 0..D {self.stages[0].smooth[j]+=ds[j];}
        }
        if let Some(m)=&tr.medium {
            let dm=reverse_step(&w[EMB..EMB+STAGE],&mut grad[EMB..EMB+STAGE],
                m,&mut self.stages[0],mode,means[0],12,None);
            for j in 0..D {dx[j]+=dm[j];}
        }
        let mut old=[0.;D];
        for j in 0..D {
            let d=dx[j]*(1.-tr.x[j]*tr.x[j]);
            grad[input as usize*D+j]+=d;
            old[j]+=0.6*d;old[(j+D-1)%D]+=0.2*d;
            let lane=j%dbus.len();dbus[lane]+=2.*d;
        }
        self.x=old;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slow_calibration_moves_only_bias_and_ignores_forced_events() {
        let mut weights=initialize(73);
        let old=weights.clone();
        let mut state=State::default();
        let steps:Vec<_>=(0..512).map(|_|forward(&weights,&mut state,65,&[0.;8],
            &mut [0.;VOCAB],Mode::Stable,true).unwrap()).collect();
        let traces=||steps.iter().map(Box::as_ref);
        calibrate_slow(&mut weights,traces().filter(|t|t.slow.as_ref().is_some_and(|e|e.old.count==8)),1.);
        assert_eq!(weights,old);
        calibrate_slow(&mut weights,traces(),0.);
        assert_eq!(weights,old);
        calibrate_slow(&mut weights,traces(),1.);
        let change=weights[EMB+STAGE]-old[EMB+STAGE];
        assert!(change>0. && change<=0.25);
        assert_eq!(weights.iter().zip(old).filter(|(x,y)|**x!=*y).count(),1);
    }
    #[test]
    fn coarse_transforms_execute_only_on_events_and_trace_matches(){
        let mut w=initialize(73);w[HEAD..].fill(0.01);
        let(mut a,mut b)=(State::default(),State::default());
        for i in 0..128 {
            let(mut x,mut y)=([0.;VOCAB],[0.;VOCAB]);
            let t=forward(&w,&mut a,(i%7) as u16,&[0.01;8],&mut x,Mode::Learned,true).unwrap();
            forward(&w,&mut b,(i%7) as u16,&[0.01;8],&mut y,Mode::Learned,false);
            assert_eq!(x,y);
            let m=t.medium.unwrap();
            if !m.event {assert_eq!(m.old.h,a.stages[0].h);assert_eq!(m.old.smooth,a.stages[0].smooth);}
            assert_eq!(t.slow.is_some(),m.event);
        }
        assert!(a.boundaries[0]>0 && a.boundaries[0]<a.steps);
        assert!(a.boundaries[1]>0 && a.boundaries[1]<a.boundaries[0]);
        assert_eq!(a.boundaries,b.boundaries);
    }
    #[test]
    fn fixed_event_gradients_match_finite_difference(){
        let mut w=initialize(73);
        for (i,x) in w[HEAD..].iter_mut().enumerate(){*x=((i%17) as f32-8.)*0.01;}
        let inputs:Vec<u16>=(0..24).map(|i|65+(i%3) as u16).collect();
        let loss=|w:&[f32]|{
            let mut st=State::default();let mut total=0.;
            for &input in &inputs {
                let mut logits=[0.;VOCAB];
                forward(w,&mut st,input,&[0.01;8],&mut logits,Mode::Fixed,false);
                total+=logits[3];
            }
            total
        };
        let mut st=State::default();let mut traces=Vec::new();
        for &input in &inputs {
            traces.push(forward(&w,&mut st,input,&[0.01;8],&mut [0.;VOCAB],Mode::Fixed,true).unwrap());
        }
        let mut grad=vec![0.;PARAMS];let mut b=Backward::default();let mut error=[0.;VOCAB];error[3]=1.;
        for (t,&input) in traces.iter().zip(&inputs).rev(){
            b.reverse(&w,&mut grad,t,input,&error,&mut [0.;8],false,Mode::Fixed,[0.;2]);
        }
        for i in [65*D,66*D+7,EMB+1+2*D,EMB+STAGE+1+2*D,HEAD+3*D+2]{
            let old=w[i];w[i]=old+0.002;let a=loss(&w);w[i]=old-0.002;let c=loss(&w);w[i]=old;
            assert!(((a-c)/0.004-grad[i]).abs()<0.0003,"parameter {i}: {} vs {}",(a-c)/0.004,grad[i]);
        }
    }
}

#[cfg(test)]
#[test]
fn ordered_pool_distinguishes_permutations(){
    let w=initialize(73);let mut a=Stage::default();let mut b=Stage::default();
    let mut x=[0.;D];x[0]=1.;let mut y=[0.;D];y[1]=1.;
    // Test the ordered accumulator directly, independently of the router.
    for j in 0..D {a.sum[j]+=x[j];b.sum[j]+=y[j];}
    for j in 0..D {a.sum[lane(j,1,Mode::Ordered)]+=y[j];b.sum[lane(j,1,Mode::Ordered)]+=x[j];}
    assert_ne!(a.sum,b.sum);
    assert_eq!(w.len(),PARAMS);
}

#[cfg(test)]
#[test]
fn integrated_drive_and_bank_gradients_match_numeric(){
    let mut w=initialize(73);extend(&mut w,8,3,Mode::Semantic,73);
    w[PARAMS+2]=0.3;w[PARAMS+8+2]=-0.2;
    let context=[0.15;D];let mut grad=vec![0.;w.len()];let mut prior=[0.;D];
    drive_reverse(&w,&mut grad,8,2,65,&context,0.7,&mut prior);
    bank_reverse(&w,&mut grad,8,1,65,&context,0.4,&mut prior);
    let loss=|w:&[f32],c:&V|0.7*drive(w,8,2,65,c)+0.4*bank_score(w,8,1,65,c);
    for i in [65*D+2,PARAMS+2,PARAMS+8+2,PARAMS+16+D+2]{
        let old=w[i];w[i]=old+0.001;let a=loss(&w,&context);
        w[i]=old-0.001;let b=loss(&w,&context);w[i]=old;
        assert!(((a-b)/0.002-grad[i]).abs()<2e-5);
    }
    let mut c=context;c[2]+=0.001;let a=loss(&w,&c);c[2]-=0.002;let b=loss(&w,&c);
    assert!(((a-b)/0.002-prior[2]).abs()<2e-5);
}

#[cfg(test)]
#[test]
fn stable_coupling_is_bounded_and_gradient_matches(){
    let mut w=initialize(73);extend(&mut w,8,3,Mode::Stable,73);
    w[PARAMS+2]=0.3;w[PARAMS+8+2]=-0.2;
    let context=[0.15;D];let mut grad=vec![0.;w.len()];let mut prior=[0.;D];
    bounded_drive_reverse(&w,&mut grad,8,2,65,&context,0.7,&mut prior,Mode::Stable);
    let loss=|w:&[f32],c:&V|0.7*bounded_drive(w,8,2,65,c,Mode::Stable);
    for i in [65*D+2,PARAMS+2,PARAMS+8+2]{
        let old=w[i];w[i]=old+0.001;let a=loss(&w,&context);
        w[i]=old-0.001;let b=loss(&w,&context);w[i]=old;
        assert!(((a-b)/0.002-grad[i]).abs()<2e-5);
    }
    w[65*D+2]=1000.;w[PARAMS+2]=1000.;w[PARAMS+8+2]=1000.;
    assert!(bounded_drive(&w,8,2,65,&[2.;D],Mode::Stable)<=0.75);
}
