//! Bounded window-level output adjoints. No GPU work during byte recurrence.
use crate::{model::{Model, Trace, VOCAB}, Result};

#[cfg(windows)]
#[path = "../native/gpu_train.rs"]
mod native;
#[cfg(windows)]
pub(super) use native::Kernel;
#[cfg(not(windows))]
pub(super) struct Kernel;
#[cfg(not(windows))]
impl Kernel {
    pub fn new() -> Result<Self> { Err("GPU training requires Windows Direct3D 11".into()) }
    fn run(&mut self, _: &mut [f32], _: usize, _: usize) -> Result<()> {
        Err("GPU training requires Windows Direct3D 11".into())
    }
}

const MAX_FLOATS: usize = 8 * 1024 * 1024;
const HEADER: usize = 5;

pub(super) struct Batch {
    data: Vec<f32>,
    heads: Vec<Option<usize>>,
    states: Vec<Vec<usize>>,
    width: usize,
}

impl Batch {
    fn pack(model: &Model, window: &[Trace]) -> Result<(Self, usize, usize)> {
        let width = model.config.width;
        let head_size = VOCAB * width;
        let mut records = vec![Vec::new(); model.config.groups];
        let mut states: Vec<Vec<usize>> = window.iter().map(|t| vec![0; t.cells.len()]).collect();
        for (t, step) in window.iter().enumerate().rev() {
            for (slot, cell) in step.cells.iter().enumerate() { records[cell.index].push((t,slot)); }
        }
        let groups = records.iter().filter(|r| !r.is_empty()).count();
        let mut data = vec![0.0; 1 + HEADER * groups];
        data[0] = width as f32;
        let mut heads = vec![None; model.config.groups];
        let mut jobs = 0;
        let mut group_slot = 0;
        for (g, entries) in records.iter().enumerate() {
            if entries.is_empty() { continue; }
            let n = entries.len();
            let needed = 2 * head_size + n * (2 + 3 * width + VOCAB);
            if needed > MAX_FLOATS - data.len() {
                return Err("GPU adjoint batch exceeds 32 MiB staging limit; reduce credit, width or active groups".into());
            }
            let head = data.len();
            data.extend_from_slice(&model.groups[g].head);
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
            let output = data.len();
            data.resize(output + head_size + n * 2 * width, 0.0);
            let at = 1 + HEADER * group_slot;
            data[at..at+HEADER].copy_from_slice(&[n as f32, head as f32, input as f32, output as f32, (output+head_size) as f32]);
            heads[g] = Some(output);
            for (i, &(t, slot)) in entries.iter().enumerate() {
                states[t][slot] = output + head_size + i * 2 * width;
            }
            jobs = jobs.max(head_size + n * width);
            group_slot += 1;
        }
        Ok((Self { data, heads, states, width }, groups, jobs))
    }

    pub(super) fn compute(kernel: &mut Kernel, model: &Model, window: &[Trace]) -> Result<Self> {
        let (mut batch, groups, jobs) = Self::pack(model, window)?;
        if groups == 0 { return Err("empty GPU adjoint batch".into()); }
        kernel.run(&mut batch.data, groups, jobs)?;
        if batch.data.iter().any(|x| !x.is_finite()) { return Err("nonfinite GPU adjoints".into()); }
        Ok(batch)
    }

    pub(super) fn take_head(&mut self, group: usize) -> Option<&[f32]> {
        let offset = self.heads[group].take()?;
        Some(&self.data[offset..offset + VOCAB * self.width])
    }

    pub(super) fn state(&self, step: usize, slot: usize) -> (&[f32], &[f32]) {
        let offset = self.states[step][slot];
        (&self.data[offset..offset+self.width], &self.data[offset+self.width..offset+2*self.width])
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
        let (mut batch, groups, jobs) = Batch::pack(&model, &window)?;
        assert_eq!(groups, 1);
        assert_eq!(jobs, VOCAB * 4 + 8);
        assert!(batch.states[0][0] > batch.states[1][0]);
        assert_eq!(batch.take_head(0).unwrap().len(), VOCAB * 4);
        assert!(batch.take_head(0).is_none());
        assert_eq!(batch.state(0, 0).0, &[0.0; 4]);
        Ok(())
    }
}
