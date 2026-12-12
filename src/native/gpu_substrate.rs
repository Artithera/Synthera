use super::*;
use crate::substrate::{Network, Signal};

/// Immutable resident snapshot. Each call starts independent empty sessions.
/// Outputs are episode major, then time, then channel or symbol probability.
pub struct DeviceNetwork<'a> {
    net: &'a Network,
    kernel: Kernel,
    shader: Com,
    inputs: Vec<f32>,
}

impl<'a> DeviceNetwork<'a> {
    pub fn new(net: &'a Network) -> Result<Self> {
        if net.architecture()!=crate::substrate::Architecture::default(){return Err("GPU inference currently supports the original width 16 architecture only".into());}
        if net.eligible() > 64 {
            return Err("GPU substrate supports up to 64 eligible populations".into());
        }
        let kernel = Kernel::new()?;
        let shader = create_shader(&kernel.device, c"substrate_main")?;
        Ok(Self {
            net,
            kernel,
            shader,
            inputs: Vec::new(),
        })
    }

    pub fn channels(&mut self, inputs: &[Signal], steps: usize, output: &mut [f32]) -> Result<()> {
        self.dispatch(inputs, steps, 16, output)
    }
    pub fn symbols(&mut self, inputs: &[Signal], steps: usize, output: &mut [f32]) -> Result<()> {
        self.dispatch(inputs, steps, 256, output)
    }
    fn dispatch(
        &mut self,
        inputs: &[Signal],
        steps: usize,
        outputs: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if !(1..=256).contains(&steps)
            || inputs.is_empty()
            || inputs.len() > 16384
            || inputs.len() % steps != 0
            || out.len() != inputs.len() * outputs
        {
            return Err("invalid episode shape or output length".into());
        }
        self.inputs.clear();
        for &signal in inputs {
            signal.validate()?;
            let (tag, frame) = match signal {
                Signal::Channels(x) => (257., x),
                Signal::Start => (256., [0.; 16]),
                Signal::Symbol(b) => (f32::from(b), [0.; 16]),
            };
            self.inputs.push(tag);
            self.inputs.extend_from_slice(&frame);
        }
        let cfg = self.net.config();
        let k = &mut self.kernel;
        let base = crate::substrate::BASE;
        let block = crate::substrate::LOCAL;
        let weights = &self.net.weights[..base + self.net.eligible() * block];
        let dest = weights.len() + self.inputs.len();
        let count = dest + out.len();
        let upload_weights = count > k.capacity;
        k.reserve(count)?;
        let flags = u32::from(cfg.retention) + 2 * u32::from(cfg.latent_weight > 0.);
        let shape = [
            steps as u32,
            self.net.eligible() as u32,
            weights.len() as u32,
            dest as u32,
            flags,
            outputs as u32,
            base as u32,
            block as u32,
        ];
        // SAFETY: Kernel is exclusively owned, the immutable network outlives
        // its buffer and reserve bounds both default and staging allocations.
        // Each thread group has exactly one independent input and output range.
        unsafe {
            let ctx = k.context.0;
            let update = method!(k.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->());
            for (at, x) in [(0, weights), (weights.len(), &self.inputs[..])] {
                if at == 0 && !upload_weights {
                    continue;
                }
                let region = Region {
                    left: (at * 4) as u32,
                    right: ((at + x.len()) * 4) as u32,
                    top: 0,
                    bottom: 1,
                    front: 0,
                    back: 1,
                };
                update(ctx, k.storage.0, 0, &region, x.as_ptr().cast(), 0, 0);
                k.upload_bytes += (x.len() * 4) as u64;
            }
            update(ctx, k.bounds.0, 0, null(), shape.as_ptr().cast(), 0, 0);
            method!(k.context,71,(u32,u32,*const Raw)->())(ctx, 0, 1, &k.bounds.0);
            let bind = method!(k.context,68,(u32,u32,*const Raw,*const u32)->());
            bind(ctx, 0, 1, &k.view.0, null());
            method!(k.context,69,(Raw,Raw,u32)->())(ctx, self.shader.0, null_mut(), 0);
            method!(k.context,41,(u32,u32,u32)->())(ctx, (inputs.len() / steps) as u32, 1, 1);
            bind(ctx, 0, 1, &null_mut(), null());
            let region = Region {
                left: (dest * 4) as u32,
                right: (count * 4) as u32,
                top: 0,
                bottom: 1,
                front: 0,
                back: 1,
            };
            method!(k.context,46,(Raw,u32,u32,u32,u32,Raw,u32,*const Region)->())(
                ctx,
                k.staging.0,
                0,
                0,
                0,
                0,
                k.storage.0,
                0,
                &region,
            );
            let mut mapped = Data {
                data: null_mut(),
                row: 0,
                depth: 0,
            };
            check(
                method!(k.context,14,(Raw,u32,u32,u32,*mut Data)->Status)(
                    ctx,
                    k.staging.0,
                    0,
                    1,
                    0,
                    &mut mapped,
                ),
                "substrate readback",
            )?;
            let len = out.len();
            out.copy_from_slice(std::slice::from_raw_parts(mapped.data.cast(), len));
            method!(k.context,15,(Raw,u32)->())(ctx, k.staging.0, 0);
        }
        k.upload_bytes += 32;
        k.readback_bytes += (4 * out.len()) as u64;
        k.dispatches += 1;
        if out.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite GPU prediction".into());
        }
        Ok(())
    }
}


/// Experimental resident trainer for the shared symbol readout only.
/// A bounded fixed buffer stays resident across updates. Recurrent and
/// forecast parameters are frozen, and only finish reads the adapter back.
pub struct DeviceReadout {
    model:Network,
    kernel:Kernel,
    forward:Com,
    update:Com,
    reduce:Option<Com>,
    partial_at:usize,
    input_at:usize,
    target_at:usize,
    hidden_at:usize,
    scratch:Vec<f32>,
}
impl DeviceReadout{
    pub fn new(model:Network)->Result<Self>{Self::with_parallel(model,true)}
    pub fn with_parallel(model:Network,parallel:bool)->Result<Self>{
        if model.architecture()!=crate::substrate::Architecture::default()
            || model.eligible()>64 || model.config().growth_window!=0{
            return Err("GPU readout training requires width 16, original architecture and fixed 1..=64 eligible populations".into());
        }
        let mut kernel=Kernel::new()?;
        let forward=create_shader(&kernel.device,c"substrate_main")?;
        let update=create_shader(&kernel.device,if parallel{c"substrate_readout_partial"}else{c"substrate_readout_train"})?;
        let reduce=if parallel{Some(create_shader(&kernel.device,c"substrate_readout_reduce")?)}else{None};
        let input_at=crate::substrate::BASE+model.eligible()*crate::substrate::LOCAL;
        let target_at=input_at+17*512;
        let hidden_at=target_at+512;
        let partial_at=hidden_at+16*512;
        kernel.reserve(partial_at+if parallel{32*4352}else{0})?;
        // SAFETY: reserve covers the resident eligible weights and all scratch.
        unsafe{Self::upload(&mut kernel,0,&model.weights[..input_at]);}
        Ok(Self{model,kernel,forward,update,reduce,partial_at,input_at,target_at,hidden_at,scratch:Vec::with_capacity(17*512)})
    }
    unsafe fn upload(k:&mut Kernel,at:usize,x:&[f32]){
        let region=Region{left:(at*4)as u32,right:((at+x.len())*4)as u32,top:0,bottom:1,front:0,back:1};
        method!(k.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
            k.context.0,k.storage.0,0,&region,x.as_ptr().cast(),0,0);
        k.upload_bytes+=(4*x.len())as u64;
    }
    unsafe fn launch(k:&mut Kernel,shader:&Com,shape:[u32;8],groups:u32){
        let ctx=k.context.0;
        method!(k.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
            ctx,k.bounds.0,0,null(),shape.as_ptr().cast(),0,0);
        method!(k.context,71,(u32,u32,*const Raw)->())(ctx,0,1,&k.bounds.0);
        let bind=method!(k.context,68,(u32,u32,*const Raw,*const u32)->());
        bind(ctx,0,1,&k.view.0,null());
        method!(k.context,69,(Raw,Raw,u32)->())(ctx,shader.0,null_mut(),0);
        method!(k.context,41,(u32,u32,u32)->())(ctx,groups,1,1);
        bind(ctx,0,1,&null_mut(),null());
        k.upload_bytes+=32;k.dispatches+=1;
    }
    pub fn train(&mut self,inputs:&[Signal],targets:&[u8],steps:usize,lr:f32)->Result<()>{
        let n=inputs.len();
        if !(1..=256).contains(&steps)||n==0||n>512||n!=targets.len()||n%steps!=0
            ||!(0.0..=1.0).contains(&lr)||lr==0.{
            return Err("invalid GPU readout batch".into());
        }
        let total=self.model.steps.checked_add(n as u64).ok_or("readout exposure overflow")?;
        let compact=inputs.iter().all(|x|!matches!(x,Signal::Channels(_)));
        self.scratch.clear();
        for &x in inputs{
            x.validate()?;
            let(tag,frame)=match x{
                Signal::Channels(v)=>(257.,v),
                Signal::Start=>(256.,[0.;16]),
                Signal::Symbol(b)=>(f32::from(b),[0.;16]),
            };
            self.scratch.push(tag);
            if !compact{self.scratch.extend_from_slice(&frame);}
        }
        let k=&mut self.kernel;
        let cfg=self.model.config();
        // SAFETY: fixed offsets have disjoint bounded regions. Dispatch order
        // on the immediate context establishes the forward/update dependency.
        unsafe{
            Self::upload(k,self.input_at,&self.scratch);
            self.scratch.clear();
            self.scratch.extend(targets.iter().map(|&b|f32::from(b)));
            Self::upload(k,self.target_at,&self.scratch);
            Self::launch(k,&self.forward,[steps as u32,self.model.eligible()as u32,self.input_at as u32,self.hidden_at as u32,
                4|8*u32::from(compact)|u32::from(cfg.retention)|2*u32::from(cfg.latent_weight>0.),16,crate::substrate::BASE as u32,crate::substrate::LOCAL as u32],(n/steps)as u32);
            if let Some(reduce)=&self.reduce{
                let tiles=n.div_ceil(16)as u32;
                let shape=[n as u32,tiles,self.target_at as u32,self.hidden_at as u32,lr.to_bits(),0,self.partial_at as u32,0];
                Self::launch(k,&self.update,shape,tiles);
                Self::launch(k,reduce,shape,1);
            }else{
                Self::launch(k,&self.update,[n as u32,0,self.target_at as u32,self.hidden_at as u32,lr.to_bits(),0,0,0],1);
            }
        }
        self.model.steps=total;
        Ok(())
    }
    pub fn finish(mut self)->Result<(Network,u64,u64,u64)>{
        let k=&mut self.kernel;
        let start=crate::substrate::DECODE;
        let end=crate::substrate::VECTOR;
        // SAFETY: copy only the shared symbol adapter. Mapping synchronizes all
        // queued updates and mapped bytes are consumed before unmapping.
        unsafe{
            let ctx=k.context.0;
            let region=Region{left:(start*4)as u32,right:(end*4)as u32,top:0,bottom:1,front:0,back:1};
            method!(k.context,46,(Raw,u32,u32,u32,u32,Raw,u32,*const Region)->())(
                ctx,k.staging.0,0,0,0,0,k.storage.0,0,&region);
            let mut mapped=Data{data:null_mut(),row:0,depth:0};
            check(method!(k.context,14,(Raw,u32,u32,u32,*mut Data)->Status)(ctx,k.staging.0,0,1,0,&mut mapped),"substrate readout finish")?;
            self.model.weights[start..end].copy_from_slice(std::slice::from_raw_parts(mapped.data.cast(),end-start));
            method!(k.context,15,(Raw,u32)->())(ctx,k.staging.0,0);
        }
        if self.model.weights[start..end].iter().any(|x|!x.is_finite()){
            return Err("nonfinite GPU readout weights".into());
        }
        k.readback_bytes+=((end-start)*4)as u64;
        Ok((self.model,k.upload_bytes,k.readback_bytes,k.dispatches))
    }
}
