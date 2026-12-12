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
    fn submit(&mut self, _: &[f32], _: usize, _: usize, _: usize, _: usize) -> Result<()> {
        Err("GPU training requires Windows Direct3D 11".into())
    }
    fn finish(&mut self, _: &mut [f32]) -> Result<()> {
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
    inputs: usize,
}

impl Batch {
    fn pack(model: &Model, window: &[Trace]) -> Result<(Self, usize, usize, usize)> {
        let width = model.config.width;
        let head_size = VOCAB * width;
        let mut records = vec![Vec::new(); model.config.groups];
        let mut states: Vec<Vec<usize>> = window.iter().map(|t| vec![0; t.cells.len()]).collect();
        for (t, step) in window.iter().enumerate().rev() {
            for (slot, cell) in step.cells.iter().enumerate() { records[cell.index].push((t,slot)); }
        }
        let mut order: Vec<_> = (0..records.len()).filter(|&g| !records[g].is_empty()).collect();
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
            let needed = 2 * head_size + n * (2 + width + VOCAB + state_stride);
            if needed > MAX_FLOATS - data.len() - output_floats {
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
        for offset in states.iter_mut().flatten() { *offset += input_floats; }
        data.resize(input_floats + output_floats, 0.0);
        Ok((Self { data, heads, states, width, inputs: input_floats }, groups, max_records, input_floats))
    }

    pub(super) fn submit(kernel: &mut Kernel, model: &Model, window: &[Trace]) -> Result<Self> {
        let (batch, groups, records, inputs) = Self::pack(model, window)?;
        if groups == 0 { return Err("empty GPU adjoint batch".into()); }
        kernel.submit(&batch.data, groups, records, model.config.width, inputs)?;
        Ok(batch)
    }

    pub(super) fn finish(&mut self, kernel: &mut Kernel) -> Result<()> {
        kernel.finish(&mut self.data[self.inputs..])?;
        if self.data[self.inputs..].iter().any(|x| !x.is_finite()) { return Err("nonfinite GPU adjoints".into()); }
        Ok(())
    }

    #[cfg(all(test, windows))]
    pub(super) fn compute(kernel: &mut Kernel, model: &Model, window: &[Trace]) -> Result<Self> {
        let mut batch = Self::submit(kernel, model, window)?;
        batch.finish(kernel)?;
        Ok(batch)
    }

    pub(super) fn take_head(&mut self, group: usize) -> Option<&[f32]> {
        let offset = self.heads[group].take()?;
        Some(&self.data[offset..offset + VOCAB * self.width])
    }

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
