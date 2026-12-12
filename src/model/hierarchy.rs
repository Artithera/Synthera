//! Shared, causal, differentiable multirate state. Inspired by H-Net's
//! hierarchy and learned boundaries; soft writes, not discrete downsampling.
use super::{Rng,INPUTS,VOCAB,sigmoid};

pub(crate) const D:usize=32;
const EMB:usize=INPUTS*D;
const GATE:usize=EMB;
const HEAD:usize=GATE+2*(D+1);
pub(crate) const PARAMS:usize=HEAD+VOCAB*2*D;
const SCALE:f32=0.125; // sqrt(2*D)^-1
const TARGET:[f32;2]=[0.25,0.0625];
const RATIO:f32=0.03;
type V=[f32;D];

#[derive(Clone,Default,Debug)]
pub(crate) struct State {
    x:V,m:V,s:V,
    pub steps:u64,
    pub writes:[f64;2],
    pub boundaries:[u64;2],
    phase:[f32;2],
}
#[derive(Clone,Debug)]
pub(crate) struct Trace {
    old:State,
    x:V,m:V,s:V,
    mc:V,sc:V,
    pub gates:[f32;2],
    writes:[f32;2],
}
pub(crate) fn initialize(seed:u64)->Vec<f32>{
    let mut w=vec![0.;PARAMS];
    let mut rng=Rng::new(seed^0x4c98ca13);
    for x in &mut w[..EMB] {*x=(rng.float()-0.5)*0.4;}
    for k in 0..2 {
        let at=GATE+k*(D+1);
        w[at]=(TARGET[k]/(1.-TARGET[k])).ln();
        for x in &mut w[at+1..at+1+D] {*x=(rng.float()-0.5)*0.1;}
    }
    // A zero shared decoder is exactly neutral on existing checkpoints.
    w
}
fn gate(w:&[f32],k:usize,x:&V,old:&V,fixed:bool)->f32 {
    if fixed{return TARGET[k];}
    let at=GATE+k*(D+1);
    sigmoid(w[at]+(0..D).map(|j|w[at+1+j]*(x[j]-old[j])).sum::<f32>()*SCALE)
}
pub(crate) fn forward(w:&[f32],st:&mut State,input:u16,bus:&[f32],
    logits:&mut [f32;VOCAB],fixed:bool,hard:bool,record:bool)->Option<Box<Trace>> {
    let old=st.clone();
    let mut x=[0.;D];let mut mc=[0.;D];let mut m=[0.;D];
    let mut sc=[0.;D];let mut s=[0.;D];
    for j in 0..D {
        let n=(j+D-1)%D;
        x[j]=(w[input as usize*D+j]+0.45*old.x[j]+0.25*old.x[n]+4.*bus[j%bus.len()]).tanh();
        // Coarse candidate is evaluated below only when needed.
    }
    let p=gate(w,0,&x,&old.x,fixed);
    // A causal learned phase accumulator emits variable length events.
    // It avoids the all-off collapse of a threshold initialized below 0.5.
    // Gradients through the discrete phase and event decision are surrogate,
    // not exact; the soft control retains exact differentiability.
    let mp=if hard {
        st.phase[0]+=p;
        if st.phase[0]>=1. {st.phase[0]-=1.;1.}else{0.}
    }else{p};
    if mp>0. || record {
        for j in 0..D {mc[j]=(x[j]+0.5*old.m[j]+0.3*old.m[(j+D-1)%D]).tanh();}
    }
    for j in 0..D {m[j]=old.m[j]+mp*(mc[j]-old.m[j]);}
    let q=gate(w,1,&m,&old.m,fixed);
    let sp=if hard {
        st.phase[1]=(st.phase[1]+q).min(2.);
        // A higher level event can only consume a completed lower level event.
        if mp==1. && st.phase[1]>=1. {st.phase[1]-=1.;1.}else{0.}
    }else{q};
    if sp>0. || record {
        for j in 0..D {sc[j]=(m[j]+0.5*old.s[j]+0.3*old.s[(j+D-1)%D]).tanh();}
    }
    for j in 0..D {s[j]=old.s[j]+sp*(sc[j]-old.s[j]);}
    for (row,logit) in w[HEAD..].chunks_exact(2*D).zip(logits.iter_mut()){
        let mut sum=0.;
        for j in 0..D {sum+=row[j]*m[j]+row[D+j]*s[j];}
        *logit+=SCALE*sum;
    }
    st.x=x;st.m=m;st.s=s;st.steps+=1;
    for (k,v) in [p,q].into_iter().enumerate(){
        st.writes[k]+=f64::from(v);st.boundaries[k]+=u64::from(if hard {[mp,sp][k]==1.}else{v>=0.5});
    }
    record.then(||Box::new(Trace{old,x,m,s,mc,sc,gates:[p,q],writes:[mp,sp]}))
}

#[derive(Default)]
pub(crate) struct Backward { x:V,m:V,s:V }
fn reverse_gate(w:&[f32],grad:&mut[f32],k:usize,p:f32,up:f32,
    x:&V,old:&V,dx:&mut V,dold:&mut V,fixed:bool){
    if fixed{return;}
    let at=GATE+k*(D+1);
    let d=up*p*(1.-p);
    grad[at]+=d;
    for j in 0..D {
        grad[at+1+j]+=d*(x[j]-old[j])*SCALE;
        let z=d*w[at+1+j]*SCALE;
        dx[j]+=z;dold[j]-=z;
    }
}
impl Backward {
    pub(crate) fn reverse(&mut self,w:&[f32],grad:&mut[f32],tr:&Trace,input:u16,
        error:&[f32;VOCAB],dbus:&mut[f32],detach:bool,fixed:bool,means:[f32;2]){
        if detach {*self=Self::default();}
        let mut dx=self.x;let mut dm=self.m;let mut ds=self.s;
        for (y,&e) in error.iter().enumerate(){
            let at=HEAD+y*2*D;let d=e*SCALE;
            for j in 0..D {
                grad[at+j]+=d*tr.m[j];grad[at+D+j]+=d*tr.s[j];
                dm[j]+=d*w[at+j];ds[j]+=d*w[at+D+j];
            }
        }
        let [p,q]=tr.gates;
        let [mp,sp]=tr.writes;
        let mut ox=[0.;D];let mut om=[0.;D];let mut os=[0.;D];
        let mut dq=2.*RATIO*(means[1]-TARGET[1]);
        for j in 0..D {
            dq+=ds[j]*(tr.sc[j]-tr.old.s[j]);
            let d=ds[j]*sp*(1.-tr.sc[j]*tr.sc[j]);
            dm[j]+=d;os[j]+=ds[j]*(1.-sp)+0.5*d;os[(j+D-1)%D]+=0.3*d;
        }
        reverse_gate(w,grad,1,q,dq,&tr.m,&tr.old.m,&mut dm,&mut om,fixed);
        let mut dp=2.*RATIO*(means[0]-TARGET[0]);
        for j in 0..D {
            dp+=dm[j]*(tr.mc[j]-tr.old.m[j]);
            let d=dm[j]*mp*(1.-tr.mc[j]*tr.mc[j]);
            dx[j]+=d;om[j]+=dm[j]*(1.-mp)+0.5*d;om[(j+D-1)%D]+=0.3*d;
        }
        reverse_gate(w,grad,0,p,dp,&tr.x,&tr.old.x,&mut dx,&mut ox,fixed);
        for j in 0..D {
            let d=dx[j]*(1.-tr.x[j]*tr.x[j]);
            grad[input as usize*D+j]+=d;
            ox[j]+=0.45*d;ox[(j+D-1)%D]+=0.25*d;
            let lane=j%dbus.len();dbus[lane]+=4.*d;
        }
        self.x=ox;self.m=om;self.s=os;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn soft_hierarchy_gradients_match_finite_differences(){
        let mut w=initialize(73);
        for (i,x) in w[HEAD..].iter_mut().enumerate(){*x=((i%19) as f32-9.)*0.007;}
        let inputs=[65u16,66,67,65,66];
        let loss=|w:&[f32]|{
            let mut st=State::default();let mut loss=0.;
            for input in inputs {
                let mut logits=[0.;VOCAB];
                forward(w,&mut st,input,&[0.01;8],&mut logits,false,false,false);
                loss+=logits[3];
            }
            loss+inputs.len() as f32*RATIO*(0..2).map(|k|
                (st.writes[k] as f32/inputs.len() as f32-TARGET[k]).powi(2)).sum::<f32>()
        };
        let mut st=State::default();let mut traces=Vec::new();
        for input in inputs {
            traces.push(forward(&w,&mut st,input,&[0.01;8],&mut [0.;VOCAB],false,false,true).unwrap());
        }
        let means=st.writes.map(|s|(s/inputs.len() as f64) as f32);
        let mut backward=Backward::default();let mut grad=vec![0.;PARAMS];
        let mut error=[0.;VOCAB];error[3]=1.;
        for (tr,input) in traces.iter().zip(inputs).rev(){
            backward.reverse(&w,&mut grad,tr,input,&error,&mut [0.;8],false,false,means);
        }
        for i in [65*D,66*D+7,GATE,GATE+1,GATE+D+1,GATE+D+3,HEAD+3*2*D,HEAD+3*2*D+D+3]{
            let old=w[i];w[i]=old+0.002;let a=loss(&w);w[i]=old-0.002;let b=loss(&w);w[i]=old;
            assert!(((a-b)/0.004-grad[i]).abs()<2e-5,"parameter {i}: numerical {} analytic {}",(a-b)/0.004,grad[i]);
        }
    }
}

#[cfg(test)]
#[test]
fn hard_events_skip_and_nest_without_changing_traced_predictions(){
    let w=initialize(73);
    let mut a=State::default();let mut b=State::default();
    for i in 0..256 {
        let mut x=[0.;VOCAB];let mut y=[0.;VOCAB];
        let tr=forward(&w,&mut a,(i%8) as u16,&[0.1;8],&mut x,false,true,true).unwrap();
        forward(&w,&mut b,(i%8) as u16,&[0.1;8],&mut y,false,true,false);
        assert_eq!(x,y);
        assert_eq!(a.m,b.m);assert_eq!(a.s,b.s);
        if tr.writes[0]==0. {assert_eq!(tr.old.m,tr.m);}
        if tr.writes[1]==0. {assert_eq!(tr.old.s,tr.s);}
        assert!(tr.writes[1]<=tr.writes[0]);
    }
    assert!((55..=75).contains(&a.boundaries[0]));
    assert!((12..=20).contains(&a.boundaries[1]));
}
