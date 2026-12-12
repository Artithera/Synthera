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
