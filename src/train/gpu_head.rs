//! Bounded output adjoints and optional device resident byte recurrence.
use crate::{model::{Group, Model, Trace, VOCAB}, Result};

#[cfg(windows)]
#[path = "../native/gpu_train.rs"]
mod native;
#[cfg(windows)]
pub(super) use native::Kernel;
#[cfg(windows)]
pub(super) use native::Forward;
#[cfg(windows)]
pub use native::{DeviceNetwork,DeviceReadout};
#[cfg(not(windows))]
pub(super) struct Kernel;
#[cfg(not(windows))]
impl Kernel {
    pub fn new() -> Result<Self> { Err("GPU training requires Windows Direct3D 11".into()) }
    fn submit(&mut self, _: &[f32], _: usize, _: usize, _: usize, _: usize) -> Result<()> {
        Err("GPU training requires Windows Direct3D 11".into())
    }
    fn finish(&mut self, _: &mut [f32]) -> Result<()> {
        Err("GPU training requires Windows Direct3D 11".into())
    }
    pub fn enable_resident(&mut self,_:usize,_:usize)->Result<()> {Err("resident GPU heads require Windows".into())}
    pub fn resident_enabled(&self)->bool {false}
    pub fn enable_packed(&mut self)->Result<()> {Err("packed GPU gradients require Windows".into())}
    fn packed_enabled(&self)->bool {false}
    pub fn invalidate_resident(&mut self) {}
    fn invalidate_cpu_groups(&mut self,_:&[usize],_:&[usize]) {}
    fn prepare_head(&mut self,_:usize,_:&[usize],_:&[f32],_:Option<&[f32]>)->Result<usize> {Err("resident GPU heads require Windows".into())}
    pub fn replay_resident(&mut self,_:usize,_:f32,_:f32)->Result<()> {Ok(())}
}

const MAX_FLOATS: usize = 8 * 1024 * 1024;
const HEADER: usize = 5;

pub(super) struct Batch {
    data: Vec<f32>,
    heads: Vec<Option<usize>>,
    states: Vec<Vec<usize>>,
    width: usize,
    inputs: usize,
}

// Rank by reuse, then fit the exact staging and resident-cache bounds.
// Large banked models frequently touch many one-record heads: keep these
// on CPU rather than transfer a full matrix for a single outer product.
fn choose_groups(counts:&[usize],width:usize,hybrid:bool,resident:bool,packed:bool)->Vec<usize>{
    let mut order:Vec<_>=counts.iter().enumerate().filter_map(|(g,&n)|
        (n>=if hybrid{4}else{1}).then_some(g)).collect();
    order.sort_unstable_by_key(|&g|(std::cmp::Reverse(counts[g]),g));
    let head=VOCAB*width;
    let cap=if resident {256.min((16*1024*1024)/(2*head))}else{256};
    let mut used=1;let mut chosen=Vec::new();
    for g in order {
        let n=counts[g];
        let state=n*(width+width.div_ceil(8));
        let cost=HEADER+head*(if resident{1}else{2})+n*(2+width+VOCAB)+state+if packed{head/2+state}else{0};
        if chosen.len()==cap || used+cost>MAX_FLOATS {continue;}
        used+=cost;chosen.push(g);
    }
    chosen.sort_unstable();chosen
}

impl Batch {
    #[cfg(test)]
    fn pack(model:&Model,window:&[Trace])->Result<(Self,usize,usize,usize)> {
        Self::pack_mode(model,window,None,None)
    }
    fn pack_mode(model: &Model, window: &[Trace], resident_offsets:Option<&[Option<usize>]>, selected:Option<&[usize]>) -> Result<(Self, usize, usize, usize)> {
        let width = model.config.width;
        let head_size = VOCAB * width;
        let mut records = vec![Vec::new(); model.config.groups];
        let mut states: Vec<Vec<usize>> = window.iter().map(|t| vec![usize::MAX; t.cells.len()]).collect();
        for (t, step) in window.iter().enumerate().rev() {
            for (slot, cell) in step.cells.iter().enumerate() { records[cell.index].push((t,slot)); }
        }
        let mut order: Vec<_> = (0..records.len()).filter(|&g| !records[g].is_empty() && selected.is_none_or(|s|s.binary_search(&g).is_ok())).collect();
        order.sort_unstable_by_key(|&g| (records[g].len(), g));
        let groups = order.len();
        let gain_tiles = width.div_ceil(8);
        let state_stride = width + gain_tiles;
        let mut data = vec![0.0; 1 + HEADER * groups];
        data[0] = width as f32;
        let mut heads = vec![None; model.config.groups];
        let mut max_records = 0;
        let mut output_floats = 0;
        let mut group_slot = 0;
        for g in order {
            let entries = &records[g];
            let n = entries.len();
            let needed = head_size * (if resident_offsets.is_some(){1}else{2}) + n * (2 + width + VOCAB + state_stride);
            if needed > MAX_FLOATS - data.len() - output_floats {
                return Err("GPU adjoint batch exceeds 32 MiB staging limit; reduce credit, width or active groups".into());
            }
            let head = if let Some(offsets)=resident_offsets {offsets[g].ok_or("missing resident head offset")?}
            else {let at=data.len();data.extend_from_slice(&model.groups[g].head);at};
            let input = data.len();
            for &(t, slot) in entries {
                let step = &window[t];
                let cell = &step.cells[slot];
                let scale = ((step.cells.len() * width) as f32).sqrt().recip();
                let mut delta = step.probabilities;
                delta[step.target as usize] -= 1.0;
                data.extend([cell.gain, scale]);
                data.extend_from_slice(cell.readout());
                data.extend_from_slice(&delta);
            }
            let output = output_floats;
            output_floats += head_size + n * state_stride;
            let at = 1 + HEADER * group_slot;
            data[at..at+HEADER].copy_from_slice(&[n as f32, head as f32, input as f32, output as f32, (output+head_size) as f32]);
            heads[g] = Some(output);
            for (i, &(t, slot)) in entries.iter().enumerate() {
                states[t][slot] = output + head_size + i * state_stride;
            }
            max_records = max_records.max(n);
            group_slot += 1;
        }
        // All inputs precede all outputs; upload only the inputs and copy
        // back only outputs. Offsets remain exactly representable as FP32.
        let input_floats = data.len();
        for h in data[1..1+HEADER*groups].chunks_exact_mut(HEADER) {
            h[3] += input_floats as f32;
            h[4] += input_floats as f32;
        }
        for h in heads.iter_mut().flatten() { *h += input_floats; }
        for offset in states.iter_mut().flatten() { if *offset!=usize::MAX {*offset += input_floats;} }
        data.resize(input_floats + output_floats, 0.0);
        Ok((Self { data, heads, states, width, inputs: input_floats }, groups, max_records, input_floats))
    }

    pub(super) fn submit(kernel: &mut Kernel, model: &Model, window: &[Trace], velocity:&[Option<Group>]) -> Result<Option<Self>> {
        let mut counts=vec![0usize;model.config.groups];
        for step in window {for cell in &step.cells {counts[cell.index]+=1;}}
        let touched:Vec<_>=counts.iter().enumerate().filter_map(|(g,&n)|(n>0).then_some(g)).collect();
        let selected=choose_groups(&counts,model.config.width,model.config.groups>256,kernel.resident_enabled(),kernel.packed_enabled());
        if selected.is_empty(){return Ok(None);}
        let offsets=if kernel.resident_enabled() {
            let mut offsets=vec![None;model.config.groups];
            for &g in &selected {
                offsets[g]=Some(kernel.prepare_head(g,&selected,&model.groups[g].head,
                    velocity.get(g).and_then(|v|v.as_ref()).map(|v|v.head.as_slice()))?);
            }
            Some(offsets)
        }else{None};
        let (batch,groups,records,inputs)=Self::pack_mode(model,window,offsets.as_deref(),Some(&selected))?;
        kernel.submit(&batch.data,groups,records,model.config.width,inputs)?;
        // CPU-only heads change on the host; invalidate precisely those mirrors.
        kernel.invalidate_cpu_groups(&touched,&selected);
        Ok(Some(batch))
    }

    pub(super) fn finish(&mut self, kernel: &mut Kernel) -> Result<()> {
        kernel.finish(&mut self.data[self.inputs..])?;
        if self.data[self.inputs..].iter().any(|x| !x.is_finite()) { return Err("nonfinite GPU adjoints".into()); }
        Ok(())
    }

    #[cfg(all(test, windows))]
    pub(super) fn compute(kernel: &mut Kernel, model: &Model, window: &[Trace]) -> Result<Self> {
        let mut batch = Self::submit(kernel, model, window, &[])?.ok_or("no GPU candidate")?;
        batch.finish(kernel)?;
        Ok(batch)
    }

    pub(super) fn take_head(&mut self, group: usize) -> Option<&[f32]> {
        let offset = self.heads[group].take()?;
        Some(&self.data[offset..offset + VOCAB * self.width])
    }

    pub(super) fn has_state(&self,step:usize,slot:usize)->bool {self.states[step][slot]!=usize::MAX}

    pub(super) fn state(&self, step: usize, slot: usize) -> (&[f32], f32) {
        let offset = self.states[step][slot];
        let end = offset + self.width;
        (&self.data[offset..end], self.data[end..end+self.width.div_ceil(8)].iter().copied().sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Config, START};
    #[test]
    fn packed_windows_keep_reverse_order_and_distinct_outputs() -> Result<()> {
        let model = Model::new(Config { groups: 1, active: 1, width: 4, chunk: 1, seed: 73 })?;
        let mut s = model.session();
        let window = vec![model.trace(&mut s, START, b'a'), model.trace(&mut s, b'a' as u16, b'b')];
        let (mut batch, groups, records, inputs) = Batch::pack(&model, &window)?;
        assert_eq!(groups, 1);
        assert_eq!(records, 2);
        assert_eq!(inputs, 1 + HEADER + VOCAB*4 + 2*(2+4+VOCAB));
        assert_eq!(batch.data.len()-inputs, VOCAB*4+10);
        assert!(batch.heads[0].unwrap() >= inputs);
        assert!(batch.states[0][0] > batch.states[1][0]);
        assert_eq!(batch.take_head(0).unwrap().len(), VOCAB * 4);
        assert!(batch.take_head(0).is_none());
        assert_eq!(batch.state(0, 0), (&[0.0; 4][..], 0.0));
        Ok(())
    }
}

#[cfg(test)]
mod mixed_bucket_tests {
    use super::*;
    use crate::model::{Config, START};

    fn fixture() -> Result<(Model, Vec<Trace>)> {
        let mut model=Model::new(Config{groups:4,active:1,width:13,chunk:32,seed:73})?;
        model.enable_pathways("electric")?;
        let mut session=model.session();
        let mut input=START;
        let mut traces=Vec::new();
        for (group,count) in [(2,35),(0,1),(3,130),(1,9)] {
            for i in 0..count {
                let byte=b'a'+(i%17) as u8;
                let trace=model.trace_on_group(&mut session,input,byte,group);
                session.observe(&trace.probabilities,byte);
                traces.push(trace);
                input=u16::from(byte);
            }
        }
        Ok((model,traces))
    }

    #[test]
    fn sorted_records_preserve_original_group_and_trace_mapping() -> Result<()> {
        let (model,window)=fixture()?;
        let (batch,groups,records,inputs)=Batch::pack(&model,&window)?;
        assert_eq!((groups,records),(4,130));
        assert_eq!((0..groups).map(|i|batch.data[1+HEADER*i] as usize).collect::<Vec<_>>(),vec![1,9,35,130]);
        for g in 0..4 {
            let head=batch.heads[g].unwrap();
            assert!(head>=inputs && head+VOCAB*13<=batch.data.len());
        }
        let mut ranges:Vec<_>=batch.states.iter().flatten().copied().collect();
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|w|w[1]>=w[0]+15));
        assert!(ranges.iter().all(|&x|x>=inputs && x+15<=batch.data.len()));
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore="requires physical Direct3D 11 hardware"]
    fn mixed_gpu_buckets_match_reference_adjoints() -> Result<()> {
        let (model,window)=fixture()?;
        let mut kernel=Kernel::new()?;
        let mut batch=Batch::compute(&mut kernel,&model,&window)?;
        let width=model.config.width;
        let scale=(width as f32).sqrt().recip();
        let mut expected=vec![vec![0.0f32;VOCAB*width];4];
        for (i,step) in window.iter().enumerate().rev() {
            let cell=&step.cells[0];
            let head=&model.groups[cell.index].head;
            let mut error=step.probabilities;
            error[step.target as usize]-=1.0;
            let mut state=vec![0.0f32;width];
            let mut gain=0.0f32;
            for y in 0..VOCAB {
                let delta=error[y]*cell.gain*scale;
                let mut projection=0.0;
                for j in 0..width {
                    let k=y*width+j;
                    expected[cell.index][k]+=delta*cell.readout()[j];
                    state[j]+=delta*head[k];
                    projection+=head[k]*cell.readout()[j]*scale;
                }
                gain+=error[y]*projection;
            }
            let (actual,actual_gain)=batch.state(i,0);
            assert!(actual.iter().zip(&state).all(|(a,b)|(a-b).abs()<2e-5));
            assert!((actual_gain-gain).abs()<2e-5);
        }
        for (g,expected) in expected.iter().enumerate() {
            assert!(batch.take_head(g).unwrap().iter().zip(expected).all(|(a,b)|(a-b).abs()<2e-5));
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn selective_gpu_packing_keeps_cold_records_on_cpu()->Result<()>{
    use crate::model::{Config,START};
    let model=Model::new(Config{groups:3,active:1,width:8,chunk:1,seed:73})?;
    let mut s=model.session();
    let mut window=Vec::new();
    for (g,n) in [(0,1),(1,6),(2,3)] {
        for _ in 0..n {window.push(model.trace_on_group(&mut s,START,b'a',g));}
    }
    let selected=choose_groups(&[1,6,3],8,true,false,false);
    assert_eq!(selected,vec![1]);
    let (batch,groups,records,_)=Batch::pack_mode(&model,&window,None,Some(&selected))?;
    assert_eq!((groups,records),(1,6));
    for (i,t) in window.iter().enumerate(){assert_eq!(batch.has_state(i,0),t.cells[0].index==1);}
    assert!(batch.heads[0].is_none()&&batch.heads[2].is_none());
    let chosen=choose_groups(&vec![4;1024],128,true,true,false);
    assert!(chosen.len()<=256);
    Ok(())
}
