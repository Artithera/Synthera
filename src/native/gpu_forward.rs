//! Forward state and FP32 parameters live on the same D3D device as the
//! adjoint kernels. Only completed windows cross the synchronization point.
use super::*;
use crate::model::{CellTrace, Group, Model, Trace, START, VOCAB};

pub(crate) struct Forward {
    storage: Com,
    staging: Com,
    view: Com,
    shader: Com,
    layout: [u32; 8],
    lanes: usize,
    scratch: Vec<f32>,
    output: Vec<f32>,
    dirty: Vec<bool>,
    // A sparse momentum step can change any previously visited row of
    // the active group, even if this window did not contain that input.
    embeddings: Vec<[bool; 257]>,
    initialized: bool,
    previous: Vec<u16>,
}

impl Forward {
    pub(crate) fn new(
        kernel: &mut Kernel,
        model: &Model,
        lanes: usize,
        credit: usize,
    ) -> Result<Self> {
        let cfg = &model.config;
        let (g, w) = (cfg.groups, cfg.width);
        if model.pathways() != "electric,banked"
            || cfg.active != 1
            || model.routing_interval() != 1
            || w > 256
            || model.has_memory()
            || model.development().is_some()
            || !(1..=8).contains(&lanes)
            || !(1..=512 / lanes).contains(&credit)
        {
            return Err("resident forward requires electric,banked, one active group, route every byte, width <=256, no retrieval or development, total credit <=512".into());
        }
        let state = model.parameter_count();
        let input = state + lanes * (3 + w + 3 * w * g);
        let output = input + credit * lanes;
        let count = credit * lanes * (258 + 11 * w);
        if output + count > 32 * 1024 * 1024 {
            return Err("resident forward exceeds 128 MiB device buffer".into());
        }
        let desc = Buffer {
            bytes: ((output + count) * 4) as u32,
            usage: 0,
            bind: 128,
            cpu: 0,
            misc: 64,
            stride: 4,
        };
        let read = Buffer {
            bytes: (4 * count) as u32,
            usage: 3,
            bind: 0,
            cpu: 0x20000,
            misc: 0,
            stride: 0,
        };
        let (mut storage, mut view, mut staging) = (Com::default(), Com::default(), Com::default());
        // SAFETY: output and readback dimensions are bounded above and all
        // references own one COM count. Null buffer data is filled below.
        unsafe {
            let create = method!(kernel.device,3,(*const Buffer,*const Data,*mut Raw)->Status);
            check(
                create(kernel.device.0, &desc, null(), &mut storage.0),
                "forward buffer",
            )?;
            check(
                create(kernel.device.0, &read, null(), &mut staging.0),
                "forward staging",
            )?;
            check(
                method!(kernel.device,8,(Raw,Raw,*mut Raw)->Status)(
                    kernel.device.0,
                    storage.0,
                    null_mut(),
                    &mut view.0,
                ),
                "forward view",
            )?;
        }
        let shader = create_shader(&kernel.device, c"forward_main")?;
        let layout = [
            w as u32,
            g as u32,
            g.div_ceil(64) as u32,
            0,
            state as u32,
            input as u32,
            output as u32,
            credit as u32,
        ];
        let f = Self {
            storage,
            view,
            staging,
            shader,
            layout,
            lanes,
            scratch: Vec::new(),
            output: vec![0.; count],
            dirty: vec![true; g],
            embeddings: vec![[false; 257]; g],
            initialized: false,
            previous: vec![START; lanes],
        };
        let mut zero = vec![0.; input - state];
        for lane in zero.chunks_exact_mut((input - state) / lanes) {
            lane[1] = START as f32;
        }
        f.upload(kernel, state, &zero);
        kernel.sample_local();
        Ok(f)
    }
    fn upload(&self, k: &mut Kernel, at: usize, data: &[f32]) {
        assert!(at + data.len() <= self.layout[6] as usize);
        let bounds = Region {
            left: (4 * at) as u32,
            top: 0,
            front: 0,
            right: (4 * (at + data.len())) as u32,
            bottom: 1,
            back: 1,
        };
        // SAFETY: UpdateSubresource copies precisely the checked slice.
        unsafe {
            method!(k.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                k.context.0,
                self.storage.0,
                0,
                &bounds,
                data.as_ptr().cast(),
                0,
                0,
            );
        }
        k.upload_bytes += (4 * data.len()) as u64;
    }
    pub(crate) fn carry_optimizer(&mut self, velocity: &[Option<Group>], width: usize) {
        for (rows, v) in self.embeddings.iter_mut().zip(velocity) {
            if let Some(v) = v {
                for (seen, row) in rows.iter_mut().zip(v.embed.chunks_exact(width)) {
                    *seen = row.iter().any(|&x| x != 0.);
                }
            }
        }
    }

    fn refresh_group(&mut self, k: &mut Kernel, g: usize, group: &Group, at: usize, width: usize) {
        let rows = &self.embeddings[g];
        let mut i = 0;
        while i < rows.len() {
            if !rows[i] {
                i += 1;
                continue;
            }
            let begin = i;
            while i < rows.len() && rows[i] {
                i += 1;
            }
            self.upload(
                k,
                at + begin * width,
                &group.embed[begin * width..i * width],
            );
        }
        let head = at + group.embed.len();
        let slot = k.resident.as_ref().and_then(|cache| {
            cache
                .slots
                .iter()
                .position(|&entry| entry == Some(g))
                .filter(|&slot| cache.valid[slot] && cache.head_size == group.head.len())
                .map(|slot| (cache, slot))
        });
        if let Some((cache, slot)) = slot {
            let start = slot * 2 * cache.head_size;
            let region = Region {
                left: (4 * start) as u32,
                top: 0,
                front: 0,
                right: (4 * (start + cache.head_size)) as u32,
                bottom: 1,
                back: 1,
            };
            // SAFETY: both resources are unbound buffers on the same device.
            // The slot contains the updated head followed by its velocity.
            // Copy only its head to the corresponding model block.
            unsafe {
                method!(k.context,46,(Raw,u32,u32,u32,u32,Raw,u32,*const Region)->())(
                    k.context.0,
                    self.storage.0,
                    0,
                    (4 * head) as u32,
                    0,
                    0,
                    cache.storage.0,
                    0,
                    &region,
                );
            }
        } else {
            self.upload(k, head, &group.head);
        }
        self.scratch.clear();
        for lane in &group.arrays()[2..] {
            self.scratch.extend_from_slice(lane);
        }
        self.upload(k, head + group.head.len(), &self.scratch);
    }

    pub(crate) fn window(
        &mut self,
        k: &mut Kernel,
        m: &Model,
        bytes: &[&[u8]],
        starts: &mut Vec<usize>,
    ) -> Result<Vec<Trace>> {
        let credit = self.layout[7] as usize;
        let width = self.layout[0] as usize;
        let steps = bytes.iter().map(|s| s.len()).max().unwrap_or(0);
        if bytes.len() != self.lanes
            || steps == 0
            || steps > credit
            || m.config.width != width
            || m.config.groups != self.dirty.len()
        {
            return Err("invalid resident forward window".into());
        }
        self.layout[3] = steps as u32;
        self.upload(k, 0, &m.bias);
        self.upload(k, VOCAB, &m.router);
        // Sparse momentum leaves every untouched population exactly unchanged.
        for (g, group) in m.groups.iter().enumerate() {
            if !self.dirty[g] {
                continue;
            }
            let at = VOCAB + m.router.len() + g * Group::floats(width);
            if self.initialized {
                self.refresh_group(k, g, group, at, width);
            } else {
                self.scratch.clear();
                for a in group.arrays() {
                    self.scratch.extend_from_slice(a);
                }
                self.upload(k, at, &self.scratch);
            }
            self.dirty[g] = false;
        }
        self.initialized = true;
        self.scratch.clear();
        self.scratch.resize(self.lanes * credit, 0.);
        for (slot, seq) in self.scratch.chunks_exact_mut(credit).zip(bytes) {
            for (x, &b) in slot.iter_mut().zip(*seq) {
                *x = f32::from(b);
            }
        }
        self.upload(k, self.layout[5] as usize, &self.scratch);
        let src = self.layout[6] * 4;
        let region = Region {
            left: src,
            top: 0,
            front: 0,
            right: src + 4 * self.output.len() as u32,
            bottom: 1,
            back: 1,
        };
        // SAFETY: the dispatch uses one group per lane, the constant buffer
        // contains eight u32 values and the staging buffer matches output.
        // Unbind before copying and finish the CPU copy before Unmap.
        unsafe {
            let ctx = k.context.0;
            method!(k.context,48,(Raw,u32,*const Region,*const c_void,u32,u32)->())(
                ctx,
                k.bounds.0,
                0,
                null(),
                self.layout.as_ptr().cast(),
                0,
                0,
            );
            method!(k.context,71,(u32,u32,*const Raw)->())(ctx, 0, 1, &k.bounds.0);
            let bind = method!(k.context,68,(u32,u32,*const Raw,*const u32)->());
            bind(ctx, 0, 1, &self.view.0, null());
            method!(k.context,69,(Raw,Raw,u32)->())(ctx, self.shader.0, null_mut(), 0);
            method!(k.context,41,(u32,u32,u32)->())(ctx, self.lanes as u32, 1, 1);
            bind(ctx, 0, 1, &null_mut(), null());
            method!(k.context,46,(Raw,u32,u32,u32,u32,Raw,u32,*const Region)->())(
                ctx,
                self.staging.0,
                0,
                0,
                0,
                0,
                self.storage.0,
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
                    self.staging.0,
                    0,
                    1,
                    0,
                    &mut mapped,
                ),
                "forward readback",
            )?;
            let n = self.output.len();
            self.output
                .copy_from_slice(std::slice::from_raw_parts(mapped.data.cast(), n));
            method!(k.context,15,(Raw,u32)->())(ctx, self.staging.0, 0);
        }
        k.dispatches += 1;
        k.upload_bytes += 32;
        k.readback_bytes += (4 * self.output.len()) as u64;
        starts.clear();
        let mut traces = Vec::with_capacity(self.lanes * steps);
        let stride = 258 + 11 * width;
        for (lane, seq) in bytes.iter().enumerate() {
            if seq.is_empty() {
                continue;
            }
            starts.push(traces.len());
            for (i, &target) in seq.iter().enumerate() {
                let row = &self.output[(lane * credit + i) * stride..][..stride];
                let index = row[0] as usize;
                let probabilities: [f32; VOCAB] = row[2..258].try_into()?;
                if index >= self.dirty.len()
                    || row.iter().any(|x| !x.is_finite())
                    || probabilities.iter().any(|&x| x < 0.)
                    || (probabilities.iter().sum::<f32>() - 1.).abs() > 1e-4
                {
                    return Err("invalid GPU forward result".into());
                }
                self.dirty[index] = true;
                let vector = |j: usize| row[258 + j * width..][..width].to_vec();
                let input = std::mem::replace(&mut self.previous[lane], u16::from(target));
                self.embeddings[index][input as usize] = true;
                let cell = CellTrace {
                    index,
                    gain: row[1],
                    old_v: vector(1),
                    old_c: vector(2),
                    old_p: vector(3),
                    new_v: vector(4),
                    features: vector(5),
                    new_c: vector(6),
                    activation: vector(7),
                    activation_slope: None,
                    gate: vector(8),
                    rc: vector(9),
                    rp: vector(10),
                };
                traces.push(Trace {
                    input,
                    target,
                    cells: vec![cell],
                    old_bus: vector(0),
                    probabilities,
                    hierarchy: None,
                    chunk: None,
                    wide_chunk: None,
                    slow: Vec::new(),
                    memory: None,
                });
            }
        }
        Ok(traces)
    }
}
