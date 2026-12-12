//! Streaming byte-language-model training, exact state BPTT within a chunk,
//! held-out evaluation and comparable sparse/full-execution ablations.

use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::model::{Config, Group, LazyModel, Model, OnlineUpdate, Session, Trace, VOCAB, START};
use crate::Result;

#[path = "train/future_word.rs"]
mod future_word;
#[path = "train/gpu_head.rs"]
mod gpu_head;
#[cfg(windows)]
pub use gpu_head::{DeviceNetwork,DeviceReadout};

#[derive(Clone, Default, Debug)]
pub struct Metrics {
    pub bytes: u64,
    pub negative_log_likelihood: f64,
    pub correct: u64,
    pub elapsed: Duration,
}

impl Metrics {
    pub fn record(&mut self, probabilities: &[f32; VOCAB], target: u8) {
        self.bytes += 1;
        self.negative_log_likelihood -= probabilities[target as usize].max(1e-30).ln() as f64;
        let best = probabilities.iter().enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        if best == target as usize { self.correct += 1; }
    }

    pub fn bits_per_byte(&self) -> f64 {
        self.negative_log_likelihood / (self.bytes.max(1) as f64 * std::f64::consts::LN_2)
    }

    pub fn accuracy(&self) -> f64 { self.correct as f64 / self.bytes.max(1) as f64 }

    pub fn bytes_per_second(&self) -> f64 {
        self.bytes as f64 / self.elapsed.as_secs_f64().max(1e-9)
    }

    pub fn perplexity(&self) -> f64 {
        2.0f64.powf(self.bits_per_byte())
    }
}

/// Summary of a single training run, emitted before the first byte is processed.
#[derive(Clone, Debug)]
pub struct TrainingPlan {
    pub parameters: usize,
    pub corpus: PathBuf,
    pub files: usize,
    pub bytes_per_epoch: u64,
    pub total_bytes: u64,
    pub epochs: u32,
    pub learning_rate: f32,
    pub config: Config,
    pub prior_trained_bytes: u64,
}

impl TrainingPlan {
    pub fn summary(&self) -> String {
        format!(
            "corpus={} | files={} | bytes/epoch={} | total bytes={} | epochs={} | lr={} | parameters={} | groups={} active={} ({:.1}%) width={} chunk={} | previously trained={}",
            self.corpus.display(), self.files, self.bytes_per_epoch, self.total_bytes,
            self.epochs, self.learning_rate, self.parameters,
            self.config.groups, self.config.active, active_fraction(&self.config) * 100.0,
            self.config.width, self.config.chunk, self.prior_trained_bytes,
        )
    }
}

/// Snapshot of actual processed bytes, predictive quality and optimizer behavior.
/// Loss/accuracy refer to the *training* stream, not held-out validation.
#[derive(Clone, Debug)]
pub struct TrainingSnapshot {
    pub epoch: u32,
    pub epochs: u32,
    pub file_index: usize,
    pub files: usize,
    pub file: PathBuf,
    pub file_bytes: u64,
    pub file_total_bytes: u64,
    pub epoch_bytes: u64,
    pub epoch_total_bytes: u64,
    pub bytes: u64,
    pub total_bytes: u64,
    pub total_metrics: Metrics,
    pub epoch_metrics: Metrics,
    pub optimizer_steps: u64,
    pub clipped_steps: u64,
    pub average_gradient_norm: f64,
    pub maximum_gradient_norm: f64,
    pub effective_learning_rate: f32,
    pub adaptive_multiplier: f32,
    pub adaptive_reductions: usize,
    pub trained_bytes: u64,
}

impl TrainingSnapshot {
    pub fn eta(&self) -> Option<Duration> {
        if self.bytes == 0 { return None; }
        let remaining = self.total_bytes.saturating_sub(self.bytes) as f64;
        let seconds = remaining / self.total_metrics.bytes_per_second();
        if seconds.is_finite() && seconds >= 0.0 {
            Some(Duration::from_secs_f64(seconds.min(u64::MAX as f64)))
        } else { None }
    }

    pub fn summary(&self) -> String {
        let eta = self.eta().map(|d| format_duration(d))
            .unwrap_or_else(|| "unknown".into());
        format!(
            "epoch {}/{} {:.1}% | total {:.1}% ({}/{}) | file {}/{} {} {:.1}% | bpb {:.4} (overall {:.4}) | perplexity {:.2} | accuracy {:.2}% | {:.0} bytes/s | elapsed {} | ETA {} | updates={} clipped={:.1}% | gradient avg/max {:.3}/{:.3}",
            self.epoch, self.epochs, 100.0 * self.epoch_bytes as f64 / self.epoch_total_bytes.max(1) as f64,
            100.0 * self.bytes as f64 / self.total_bytes.max(1) as f64,
            self.bytes, self.total_bytes, self.file_index, self.files,
            self.file.display(), 100.0 * self.file_bytes as f64 / self.file_total_bytes.max(1) as f64,
            self.epoch_metrics.bits_per_byte(), self.total_metrics.bits_per_byte(),
            self.epoch_metrics.perplexity(), self.epoch_metrics.accuracy() * 100.0,
            self.total_metrics.bytes_per_second(), format_duration(self.total_metrics.elapsed), eta,
            self.optimizer_steps, 100.0 * self.clipped_steps as f64 / self.optimizer_steps.max(1) as f64,
            self.average_gradient_norm, self.maximum_gradient_norm,
        )
    }
}

fn format_duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    format!("{:02}:{:02}:{:02}", seconds / 3600, (seconds / 60) % 60, seconds % 60)
}

#[derive(Clone, Debug)]
pub enum TrainingEvent {
    Started(TrainingPlan),
    Progress(TrainingSnapshot),
    EpochCompleted(TrainingSnapshot),
    Finished(TrainingSnapshot),
}

#[derive(Default)]
struct OptimizerTotals {
    steps: u64,
    clipped: u64,
    gradient_sum: f64,
    gradient_max: f64,
}

impl OptimizerTotals {
    fn record(&mut self, gradient_norm: f64) {
        self.steps += 1;
        if gradient_norm > 1.0 { self.clipped += 1; }
        self.gradient_sum += gradient_norm;
        self.gradient_max = self.gradient_max.max(gradient_norm);
    }
}

pub fn corpus_files(path: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    // An iterative walk avoids stack exhaustion on deeply nested corpora.
    // Reject symbolic links rather than reading files outside the chosen tree.
    let mut pending = vec![path.to_owned()];
    while let Some(path) = pending.pop() {
        let kind = fs::symlink_metadata(&path)?.file_type();
        if kind.is_symlink() {
            return Err(format!("symbolic links are not supported in corpora: {}", path.display()).into());
        }
        if kind.is_file() {
            files.push(path);
        } else if kind.is_dir() {
            let mut children = fs::read_dir(&path)?.map(|e| e.map(|v| v.path()))
                .collect::<std::io::Result<Vec<_>>>()?;
            children.sort();
            pending.extend(children.into_iter().rev());
        } else {
            return Err(format!("unsupported corpus file type: {}", path.display()).into());
        }
    }
    if files.is_empty() { return Err("corpus contains no files".into()); }
    Ok(files)
}

/// Actual supervised truncated backpropagation through electrical, chemical,
/// protein and shared relay state. Hard top-k assignment and surprise are stop-gradient.
#[cfg(test)]
fn update(model: &mut Model, window: &[Trace], learning_rate: f32) -> Option<f64> {
    update_with_temporal_credit::<true>(model, window, learning_rate)
}

// Keeping this a const parameter leaves the production update specialized to
// BPTT. The false specialization is used by the matched research control.
#[cfg(test)]
fn update_with_temporal_credit<const THROUGH_TIME: bool>(
    model: &mut Model,
    window: &[Trace],
    learning_rate: f32,
) -> Option<f64> {
    update_with_credit_span::<THROUGH_TIME, { usize::MAX }>(model, window, learning_rate)
}

// The default span has no internal detach. A shorter research span
// partitions only the reverse pass, not the optimizer or forward trace.
#[cfg(test)]
fn update_with_credit_span<const THROUGH_TIME: bool, const SPAN: usize>(
    model: &mut Model,
    window: &[Trace],
    learning_rate: f32,
) -> Option<f64> {
    update_objective::<THROUGH_TIME, SPAN>(model, window, learning_rate, None, &mut Workspace::default())
}

#[derive(Default)]
struct Workspace {
    rates: ComponentRates,
    balance_slow: bool,
    calibrate_slow: bool,
    groups: Vec<Group>,
    velocity: Vec<f32>,
    sparse_momentum: bool,
    momentum_decay: Option<f32>,
    sparse_router: bool,
    router_velocity: std::collections::BTreeMap<usize,f32>,
    group_velocity: Vec<Option<Group>>,
    gpu_adjoints: Option<gpu_head::Batch>,
    independent_sequences: bool,
    sequence_starts: Vec<usize>,
    prepared_bias: Option<[f32; VOCAB]>,
}

#[derive(Clone, Copy, Default)]
pub struct Learning {
    pub credit: usize,
    pub auxiliary: f32,
    pub momentum: bool,
}

fn update_objective<const THROUGH_TIME: bool, const SPAN: usize>(
    model: &mut Model, window: &[Trace], learning_rate: f32,
    auxiliary: Option<&mut future_word::Head>,
    work: &mut Workspace,
) -> Option<f64> {
    if window.is_empty() { return None; }
    let mut gpu = work.gpu_adjoints.take();
    let targets = auxiliary.as_ref().map(|_| future_word::targets(window));
    let mut auxiliary_grad = auxiliary.as_ref().map(|head| vec![0.0f32; head.weights.len()]);
    let cfg = &model.config;
    let width = cfg.width;
    let compact = work.sparse_router && auxiliary.is_none();
    let mut slots = Vec::new();
    let units = if compact {
        slots.resize(cfg.groups,usize::MAX);
        let mut count=0;
        for trace in window { for cell in &trace.cells {
            if slots[cell.index]==usize::MAX { slots[cell.index]=count; count+=1; }
        }}
        count*width
    } else { cfg.groups*width };
    let base_of=|g:usize| if compact {slots[g]*width} else {g*width};
    let mut readout_grad=if model.fabric.enhanced(){vec![0.;units]}else{Vec::new()};

    let mut gg: Vec<Option<Group>> = vec![None; cfg.groups];
    let mut gr = if work.sparse_router {Vec::new()} else {vec![0.0f32;model.router.len()]};
    let mut sparse_gr=std::collections::BTreeMap::<usize,f32>::new();
    let mut router_grad=|index:usize,delta:f32| {
        if work.sparse_router { *sparse_gr.entry(index).or_default()+=delta; }
        else { gr[index]+=delta; }
    };
    let prepared_bias = work.prepared_bias.take();
    let mut gb = prepared_bias.unwrap_or([0.0f32; VOCAB]);
    let mut dv = vec![0.0f32; units];
    let mut dc = vec![0.0f32; units];
    let mut dp = vec![0.0f32; units];
    let mut dbus = vec![0.0f32; width];
    // Only voltage has a lateral dependency. Chemical and protein gradients
    // can be replaced in place once their incoming values have been read.
    let mut previous_bus_gradient = vec![0.0f32; width];
    let mut prior_v = vec![0.0f32; width];
    let mut memory = model.memory.map(|_| crate::model::memory::Backward::new(window.len(), width));
    let mut pathways = (!model.fabric.weights.is_empty()).then(|| crate::model::fabric::Backward::new(&model.fabric));

    let chunk_mode=model.fabric.chunk_mode();
    let mut chunk=chunk_mode.map(|_|crate::model::chunk::Backward::default());
    let mut wide=chunk_mode.filter(|m|m.wide()).map(|_|crate::model::chunk::Backward::default());
    let mut wide_means=[0.;2];let mut wide_counts=[0u32;2];
    if wide.is_some(){for step in window {if let Some(t)=&step.wide_chunk {
        for (k,p) in t.event_rates().into_iter().enumerate(){if let Some(p)=p{wide_means[k]+=p;wide_counts[k]+=1;}}
    }}}
    for k in 0..2 {wide_means[k]/=wide_counts[k].max(1) as f32;}
    let mut chunk_means=[0.;2];let mut chunk_counts=[0u32;2];
    if chunk.is_some(){for step in window {if let Some(t)=&step.chunk {
        for (k,p) in (if chunk_mode.is_some_and(crate::model::chunk::Mode::stable){t.event_rates()}else{t.probabilities()}).into_iter().enumerate(){if let Some(p)=p{chunk_means[k]+=p;chunk_counts[k]+=1;}}
    }}}
    for k in 0..2 {chunk_means[k]/=chunk_counts[k].max(1) as f32;}
    if work.balance_slow {
        for (back,counts) in [(&mut chunk,chunk_counts),(&mut wide,wide_counts)] {
            if let Some(back)=back {
                back.slow_scale=Some(window.len() as f32/counts[1].max(1) as f32);
            }
        }
    }
    let mut hierarchy= (model.fabric.hierarchy() && chunk_mode.is_none()).then(crate::model::hierarchy::Backward::default);
    let mut means=[0.;2];
    if hierarchy.is_some(){for step in window {if let Some(t)=&step.hierarchy {
        for k in 0..2 {means[k]+=t.gates[k]/window.len() as f32;}
    }}}
    for (index, step) in window.iter().enumerate().rev() {
        let active=step.cells.len();
        let scale=((active.max(1)*width) as f32).sqrt().recip();
        let detach = !THROUGH_TIME || (SPAN != usize::MAX && (index + 1) % SPAN == 0)
            || (work.independent_sequences && (work.sequence_starts.binary_search(&(index + 1)).is_ok()
                || (work.sequence_starts.is_empty() && window.get(index + 1).is_some_and(|next| next.input == START))));
        if detach {
            // Detach incoming state gradients, not forward state, local
            // derivatives, loss normalization, or optimizer updates.
            dv.fill(0.0);
            dc.fill(0.0);
            dp.fill(0.0);
            dbus.fill(0.0);
        }
        let dlogits = if let (Some(backward), Some(weights)) = (&mut memory, &model.memory) {
            let span = if THROUGH_TIME { SPAN } else { 1 };
            let start = index / span * span;
            let end = start.saturating_add(span).min(window.len());
            backward.accumulate(&window[..end], index, start, weights, &mut dbus);
            step.memory.as_ref().unwrap().error
        } else {
            let mut error = step.probabilities;
            error[step.target as usize] -= 1.0;
            error
        };
        if prepared_bias.is_none() {
            for (g, delta) in gb.iter_mut().zip(dlogits) { *g += delta; }
        }
        let features = if let Some(path) = &mut pathways {
            path.begin(&model.fabric, step, &mut dbus, detach);
            crate::model::fabric::compress(&step.old_bus)
        } else { [0.;4] };

        if let (Some(h),Some(trace),Some(path))=(&mut hierarchy,&step.hierarchy,&mut pathways) {
            h.reverse(model.fabric.hierarchy_weights(),model.fabric.hierarchy_gradient(&mut path.grad),trace,
                step.input,&dlogits,&mut dbus,detach,model.fabric.fixed_hierarchy(),means);
        }
        if let (Some(c),Some(trace),Some(path),Some(mode))=(&mut chunk,&step.chunk,&mut pathways,chunk_mode) {
            c.reverse(model.fabric.hierarchy_weights(),model.fabric.hierarchy_gradient(&mut path.grad),trace,
                step.input,&dlogits,&mut dbus,detach,mode,chunk_means);
        }
        if let (Some(h),Some(trace),Some(path))=(&mut wide,&step.wide_chunk,&mut pathways) {
            let at=crate::model::chunk::wide_offset(width,cfg.groups.div_ceil(64));
            h.reverse(&model.fabric.hierarchy_weights()[at..],&mut model.fabric.hierarchy_gradient(&mut path.grad)[at..],trace,
                step.input,&dlogits,&mut dbus,detach,crate::model::chunk::Mode::Stable,wide_means);
        }
        let mut prior_chunk=[0.;crate::model::chunk::D];
        // Cross entropy -> output heads, differentiable routing gains and state.
        for (slot, cell) in step.cells.iter().enumerate() {
            let g = cell.index;
            let params = &model.groups[g];
            let grad = gg[g].get_or_insert_with(|| work.groups.pop().unwrap_or_else(|| Group::zero(width)));
            let mut d_gain = 0.0f32;
            // Each byte row and trace has exactly one lane per group neuron.
            // Slice once per group and reuse the scaled error for the row,
            // preserving the original byte order and FP32 multiply order.
            let state_gradient = if model.fabric.enhanced(){
                let base=base_of(g);
                let d=&mut readout_grad[base..base+width];
                d.fill(0.);
                d
            }else{let base=base_of(g); &mut dv[base..base+width]};
            let values=cell.readout();
            if let Some(batch) = gpu.as_mut().filter(|b|b.has_state(index,slot)) {
                // Head gradients have already been accumulated in reverse temporal order.
                if let Some(head) = batch.take_head(g) { grad.head.copy_from_slice(head); }
                let (scaled, gain) = batch.state(index, slot);
                for (d, &s) in state_gradient.iter_mut().zip(scaled) { *d += s; }
                d_gain = gain;
            } else {
            for ((weights, head_gradient), &delta) in params
                .head
                .chunks_exact(width)
                .zip(grad.head.chunks_exact_mut(width))
                .zip(&dlogits)
            {
                let delta_scale = delta * cell.gain * scale;
                // Separate the ordered reduction from the vectorizable writes.
                let projection = weights.iter().zip(values)
                    .fold(0.0f32, |sum, (&w, &v)| sum + w * v * scale);
                for (((&weight, &voltage), head_delta), state_delta) in weights
                    .iter()
                    .zip(values)
                    .zip(head_gradient)
                    .zip(&mut *state_gradient)
                {
                    *head_delta += delta_scale * voltage;
                    *state_delta += delta_scale * weight;
                }
                d_gain += delta * projection;
            }
            }
            let index = step.input as usize * cfg.groups + g;
            let delta = d_gain * cell.gain * (1.0 - cell.gain * 0.5);
            router_grad(index,delta);
            if let Some(mode)=chunk_mode.filter(|m|m.semantic()) {
                let tr=step.chunk.as_ref().unwrap();let path=pathways.as_mut().unwrap();
                let bank=crate::model::bank_of(g,cfg.groups);
                let score=crate::model::chunk::bounded_bank_score(model.fabric.hierarchy_weights(),width,bank,step.input,tr.prior_context(),mode);
                let d=if mode.stable(){delta*(1.-score*score)}else{delta};
                crate::model::chunk::bank_reverse(model.fabric.hierarchy_weights(),model.fabric.hierarchy_gradient(&mut path.grad),width,
                    bank,step.input,tr.prior_context(),d,&mut prior_chunk);
            }
            if let Some(path) = &mut pathways { path.gain(&model.fabric, g, delta, &features); }
        }

        if let (Some(head), Some(grad), Some(target)) = (
            auxiliary.as_deref(), auxiliary_grad.as_mut(),
            targets.as_ref().and_then(|labels| labels[index]),
        ) {
            head.accumulate(step, target, scale, grad, &mut dv);
        }

        previous_bus_gradient.fill(0.0);
        // Backpropagate from future relay and recurrent traces through each active cell.
        // For inactive cells, gradients pass unchanged through the identity state update.
        for cell in &step.cells {
            let g = cell.index;
            let params = &model.groups[g];
            let grad = gg[g].as_mut().expect("output pass created group gradients");
            let base = base_of(g);
            prior_v.fill(0.0);
            for j in 0..width {
                let rc = cell.rc[j];
                let rp = cell.rp[j];
                let gate = cell.gate[j];
                let i=base+j;
                let direct=if model.fabric.enhanced(){
                    readout_grad[i]*crate::model::consolidation::SCALE*(1.-cell.features[j].powi(2))
                }else{0.};
                let through_traces=if model.fabric.consolidates(){
                    use crate::model::consolidation::Stage;
                    let w=model.fabric.composition(j);
                    let dw=model.fabric.composition_gradient(j,&mut pathways.as_mut().unwrap().grad);
                    let neighbor=(j+width-1)%width;
                    let context=step.old_bus[neighbor];
                    let p=Stage::apply(cell.new_c[j],cell.old_p[j],context,rp,&w[4..]);
                    let c=Stage::apply(cell.new_v[j],cell.old_c[j],context,rc,w);
                    dw[8]+=direct*c.next;
                    dw[9]+=direct*p.next;
                    let [dc_from_p,old_p,relay_p,decay_p]=p.reverse(dp[i]+direct*w[9],c.next,cell.old_p[j],context,&w[4..],&mut dw[4..]);
                    let [dv_from_c,old_c,relay_c,decay_c]=c.reverse(dc[i]+direct*w[8]+dc_from_p,cell.new_v[j],cell.old_c[j],context,w,dw);
                    previous_bus_gradient[neighbor]+=relay_c+relay_p;
                    dp[i]=old_p;
                    dc[i]=old_c;
                    grad.protein_decay[j]+=decay_p;
                    grad.chemical_decay[j]+=decay_c;
                    dv_from_c
                }else{
                    let mut protein_grad = dp[i];
                    let mut direct_chemical = 0.0;
                    if model.fabric.trace_readout() {
                        let w = model.fabric.trace_weights(j);
                        let dw = model.fabric.trace_gradient(j, &mut pathways.as_mut().unwrap().grad);
                        let new_p = rp * cell.old_p[j] + (1.0 - rp) * cell.new_c[j];
                        dw[0] += direct * cell.new_c[j];
                        dw[1] += direct * new_p;
                        direct_chemical = direct * w[0];
                        protein_grad += direct * w[1];
                    }
                    let chemical_grad = dc[i] + protein_grad * (1.0 - rp) + direct_chemical;
                    grad.protein_decay[j] += protein_grad * (cell.old_p[j] - cell.new_c[j]) * rp * (1.0 - rp);
                    dp[i] = protein_grad * rp;
                    grad.chemical_decay[j] += chemical_grad * (cell.old_c[j] - cell.new_v[j]) * rc * (1.0 - rc);
                    dc[i] = chemical_grad * rc;
                    chemical_grad*(1.-rc)
                };
                let electric_grad=dv[i]+dbus[j]/active as f32+through_traces+direct;
                let drive_grad = electric_grad * gate * (1.0 - cell.activation[j].powi(2));
                let gate_grad = electric_grad * (cell.activation[j] - cell.old_v[j]) * gate * (1.0 - gate);

                prior_v[j] += electric_grad * (1.0 - gate)
                    + drive_grad * params.electrical[j];
                dc[base + j] += drive_grad * params.chemical[j];
                dp[base + j] += drive_grad * params.protein[j] + 0.12 * gate_grad;
                let neighbor = (j + width - 1) % width;
                prior_v[neighbor] += drive_grad * params.lateral[j];
                previous_bus_gradient[j] += drive_grad * params.relay[j];
                if let Some(path) = &mut pathways {
                    path.drive(&model.fabric, step, g, j, drive_grad, &features);
                    if model.fabric.mesh() {
                        path.mesh_drive(&model.fabric, g, j, drive_grad, &cell.old_v, &step.old_bus,
                            &mut prior_v, &mut previous_bus_gradient);
                    }
                }

                if let Some(mode)=chunk_mode.filter(|m|m.integrated()) {
                    let tr=step.chunk.as_ref().unwrap();let path=pathways.as_mut().unwrap();
                    crate::model::chunk::bounded_drive_reverse(model.fabric.hierarchy_weights(),model.fabric.hierarchy_gradient(&mut path.grad),width,j,step.input,tr.prior_context(),drive_grad,&mut prior_chunk,mode);
                }
                grad.embed[step.input as usize * width + j] += drive_grad;
                grad.electrical[j] += drive_grad * cell.old_v[j];
                grad.chemical[j] += drive_grad * cell.old_c[j];
                grad.protein[j] += drive_grad * cell.old_p[j];
                grad.lateral[j] += drive_grad * cell.old_v[neighbor];
                grad.relay[j] += drive_grad * step.old_bus[j];
                grad.gate[j] += gate_grad;
            }
            dv[base..base + width].copy_from_slice(&prior_v);
        }
        if chunk_mode.is_some_and(crate::model::chunk::Mode::integrated) {chunk.as_mut().unwrap().add_prior_context(&prior_chunk);}
        if let Some(path) = &pathways { path.finish(&mut previous_bus_gradient); }
        std::mem::swap(&mut dbus, &mut previous_bus_gradient);
    }

    // Mild router score balancing prevents permanently monopolized groups.
    // This is an explicit regularizer, not an end-to-end gradient of hard top-k.
    let mut balance = |first: &Trace| {
        for cell in &first.cells {
            router_grad(first.input as usize * cfg.groups + cell.index,0.01);
        }
    };
    if work.independent_sequences {
        if work.sequence_starts.is_empty() {
            for (i, first) in window.iter().enumerate() {
                if i == 0 || first.input == START { balance(first); }
            }
        } else {
            for &i in &work.sequence_starts { balance(&window[i]); }
        }
    } else if let Some(first) = window.first() { balance(first); }

    let mut norm_sq: f64 = gr.iter().chain(sparse_gr.values()).chain(gb.iter()).map(|x| (*x as f64).powi(2)).sum();
    for group in gg.iter().flatten() {
        for a in group.arrays() {
            norm_sq += a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
        }
    }
    if let Some(grad) = &auxiliary_grad {
        norm_sq += grad.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
    }
    if let Some(backward) = &memory {
        norm_sq += backward.params.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
    }
    if let Some(path) = &pathways {
        norm_sq += path.grad.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
    }
    let norm = norm_sq.sqrt() / window.len() as f64;
    if !norm.is_finite() { return None; }
    let clip = if norm > 1.0 { (1.0 / norm) as f32 } else { 1.0 };
    let eta = learning_rate * clip / window.len() as f32;
    let beta = work.momentum_decay.unwrap_or(0.9);
    let mut offset = 0;
    let rates=work.rates;
    let mut apply = |weights: &mut [f32], grad: Option<&[f32]>, multiplier:f32| {
        let eta=eta*multiplier;
        if work.velocity.is_empty() {
            if let Some(d) = grad {
                for (w, g) in weights.iter_mut().zip(d) { *w -= eta * *g; }
            }
        } else {
            let velocity = &mut work.velocity[offset..offset+weights.len()];
            offset += weights.len();
            for (i, (w, v)) in weights.iter_mut().zip(velocity).enumerate() {
                *v = beta * *v + eta * grad.map_or(0., |d| d[i]);
                *w -= *v;
            }
        }
    };
    if let Some(path) = pathways {
        // Chunk layout: shared encoder/decoder, recurrent coupling, bank
        // prototypes, optional second shared stream. Preserve velocity order.
        if let Some(mode)=chunk_mode {
            let shared=crate::model::chunk::PARAMS;
            let drive=shared+if mode.integrated(){2*width}else{0};
            let router=drive+if mode.semantic(){cfg.groups.div_ceil(64)*crate::model::chunk::D}else{0};
            let end=path.grad.len();
            for (r,rate) in [(0..shared,rates.shared),(shared..drive,rates.recurrent),
                (drive..router,rates.router),(router..end,rates.shared)] {
                apply(&mut model.fabric.weights[r.clone()],Some(&path.grad[r]),rate);
            }
            if work.calibrate_slow {
                let step_size=learning_rate*rates.shared;
                crate::model::chunk::calibrate_slow(&mut model.fabric.weights,window.iter().filter_map(|t|t.chunk.as_deref()),step_size);
                if mode.wide(){
                    crate::model::chunk::calibrate_slow(&mut model.fabric.weights[router..],window.iter().filter_map(|t|t.wide_chunk.as_deref()),step_size);
                }
            }
        } else {apply(&mut model.fabric.weights, Some(&path.grad),rates.shared);}
    }
    if let (Some(weights), Some(backward)) = (&mut model.memory, memory) {
        apply(weights, Some(&backward.params),rates.shared);
    }
    if work.sparse_router {
        let eta=eta*rates.router;
        for (i,d) in sparse_gr {
            if work.sparse_momentum {
                let v=work.router_velocity.entry(i).or_default();
                *v=beta* *v+eta*d;
                model.router[i]-=*v;
            } else { model.router[i]-=eta*d; }
        }
    } else { apply(&mut model.router, Some(&gr),rates.router); }
    apply(&mut model.bias, Some(&gb),rates.head);
    for (g, gradient) in gg.into_iter().enumerate() {
        if let Some(mut gradient) = gradient {
            if work.sparse_momentum {
                // Momentum advances on this group's optimizer events only.
                // Inactive groups neither allocate velocity nor drift.
                let velocity = work.group_velocity[g].get_or_insert_with(|| Group::zero(width));
                for (k,((weights, dw), velocity)) in model.groups[g].arrays_mut().into_iter()
                    .zip(gradient.arrays_mut()).zip(velocity.arrays_mut()).enumerate() {
                    let eta=eta*rates.group(k);
                    for ((w, d), v) in weights.iter_mut().zip(dw.iter_mut()).zip(velocity) {
                        *v = beta * *v + eta * *d;
                        *w -= *v;
                        *d = 0.;
                    }
                }
            } else {
                for (k,(weights, dw)) in model.groups[g].arrays_mut().into_iter().zip(gradient.arrays_mut()).enumerate() {
                    apply(weights, Some(dw),rates.group(k));
                    dw.fill(0.);
                }
            }
            work.groups.push(gradient);
        } else if !work.sparse_momentum {
            for (k,weights) in model.groups[g].arrays_mut().into_iter().enumerate() { apply(weights, None,rates.group(k)); }
        }
    }
    if let (Some(head), Some(grad)) = (auxiliary, auxiliary_grad) {
        apply(&mut head.weights, Some(&grad),rates.head);
    }
    debug_assert_eq!(offset, work.velocity.len());
    Some(norm)
}

pub fn train(model: &mut Model, path: &Path, epochs: u32, lr: f32) -> Result<Metrics> {
    train_with_progress(model, path, epochs, lr, |_, _| Ok(()))
}

/// Compatibility callback: invoked at each 4 KiB boundary and after completion.
/// Returning an error cancels without saving a partial model.
pub fn train_with_progress(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    mut progress: impl FnMut(u64, u64) -> Result<()>,
) -> Result<Metrics> {
    train_with_events(model, path, epochs, lr, |event| match event {
        TrainingEvent::Progress(snapshot) if snapshot.bytes % 4096 == 0 =>
            progress(snapshot.bytes, snapshot.total_bytes),
        TrainingEvent::Finished(snapshot) =>
            progress(snapshot.bytes, snapshot.total_bytes),
        _ => Ok(()),
    })
}

/// Event driven training for CLI and Studio. Live progress arrives every 1 KiB.
/// Every event callback can request
/// cancellation by returning an error; no checkpoint is written by this API.
pub fn train_with_events(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    on_event: impl FnMut(TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    let credit_window = model.config.chunk;
    train_with_learning_options(model, path, epochs, lr, credit_window, 0.0, on_event)
}

/// Experimental longer credit window and independent future word prediction.
/// Both are training-only and leave the portable model format unchanged.
/// A weight of zero and the original window reproduce the standard trainer.
pub fn train_with_learning_options(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    credit_window: usize, future_word_weight: f32,
    on_event: impl FnMut(TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    train_configured(model,path,epochs,lr,Learning{credit:credit_window,auxiliary:future_word_weight,momentum:false},on_event)
}

/// Momentum resets at each epoch so checkpoint continuation is exact.
pub fn train_configured(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    learning: Learning,
    mut on_event: impl FnMut(TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    train_observed(model, path, epochs, lr, learning, |_, event| on_event(event))
}

/// A read only view at normal progress events. Use windows dividing 1024
/// when taking snapshots at these boundaries in a single file experiment.
pub fn train_observed(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    learning: Learning,
    on_event: impl FnMut(&Model, TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    train_observed_impl(model, path, epochs, lr, learning, false, TrainingBackend::Cpu, BatchOptions::default(), on_event)
}

/// Experimental event based group momentum. Shared parameters retain ordinary
/// momentum, while idle groups keep weights and velocity unchanged. This is
/// a different optimizer, not a numerically equivalent dense implementation.
pub fn train_observed_sparse_momentum(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    learning: Learning,
    on_event: impl FnMut(&Model, TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    if !learning.momentum { return Err("sparse momentum requires momentum".into()); }
    train_observed_impl(model, path, epochs, lr, learning, true, TrainingBackend::Cpu, BatchOptions::default(), on_event)
}

/// Optional Windows hardware GPU training. Batches vocabulary head gradients
/// and output-state adjoints, retaining routing and recurrent BPTT on the CPU.
/// No silent CPU fallback: device or dispatch errors cancel the training run.
pub fn train_observed_gpu(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    learning: Learning, sparse_momentum: bool,
    on_event: impl FnMut(&Model, TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    if sparse_momentum && !learning.momentum { return Err("sparse momentum requires momentum".into()); }
    train_observed_impl(model, path, epochs, lr, learning, sparse_momentum, TrainingBackend::Gpu, BatchOptions::default(), on_event)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingBackend { Cpu, Gpu, Auto }

/// Independent contiguous blocks share one optimizer update, but never
/// recurrent state or temporal gradients. This changes the training objective.
pub fn train_observed_batched(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    learning: Learning, sparse_momentum: bool, backend: TrainingBackend, sequences: usize,
    on_event: impl FnMut(&Model, TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    if sparse_momentum && !learning.momentum { return Err("sparse momentum requires momentum".into()); }
    train_observed_impl(model, path, epochs, lr, learning, sparse_momentum, backend, BatchOptions { sequences, ..BatchOptions::default() }, on_event)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceContext { Reset, Carry }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateScale { None, Sqrt, Linear }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MomentumScale { Fixed, Bytes }

/// Credit remains an upper bound on per-stream truncation. update_bytes
/// optionally sets the total byte budget per optimizer step.
#[derive(Clone, Copy, Debug)]
pub struct BatchOptions {
    pub resident_forward:bool,
    pub rates:ComponentRates,
    pub balance_slow:bool,
    pub calibrate_slow:bool,
    pub sequences: usize,
    pub context: SequenceContext,
    pub update_bytes: Option<usize>,
    pub rate_scale: RateScale,
    pub reference_bytes: usize,
    pub momentum_beta: f32,
    pub momentum_scale: MomentumScale,
    pub schedule: RateSchedule,
    pub resident_heads: bool,
    pub packed_gradients:bool,
}
#[derive(Clone,Copy,Debug,PartialEq)]
pub struct ComponentRates {pub shared:f32,pub recurrent:f32,pub head:f32,pub router:f32}
impl Default for ComponentRates {
    fn default()->Self {Self{shared:1.,recurrent:1.,head:1.,router:1.}}
}
impl ComponentRates {
    fn group(self,index:usize)->f32 {if index==1 {self.head}else{self.recurrent}}
    pub fn validate(self)->Result<()> {
        if [self.shared,self.recurrent,self.head,self.router].iter().all(|x|(0.0..=8.0).contains(x)){
            Ok(())
        }else{Err("component rate multipliers must be finite and in [0,8]".into())}
    }
}
impl Default for BatchOptions {
    fn default() -> Self {
        Self { sequences: 1, context: SequenceContext::Reset, update_bytes: None,
            rates:ComponentRates::default(),balance_slow:false,calibrate_slow:false,resident_forward:false,
            rate_scale: RateScale::None, reference_bytes: 128,
            momentum_beta: 0.9, momentum_scale: MomentumScale::Fixed, schedule: RateSchedule::default(), resident_heads:false,packed_gradients:false }
    }
}
impl BatchOptions {
    /// Byte scaling preserves the nominal decay over equal byte exposure.
    /// For sparse groups this remains event based: idle groups do not advance.
    pub fn resolve_momentum(&self, batch_bytes: usize) -> Result<f32> {
        if !self.momentum_beta.is_finite() || !(0.0..1.0).contains(&self.momentum_beta)
            || self.reference_bytes == 0 || batch_bytes == 0 {
            return Err("momentum beta must be in [0,1), and byte counts positive".into());
        }
        Ok(match self.momentum_scale {
            MomentumScale::Fixed => self.momentum_beta,
            MomentumScale::Bytes => self.momentum_beta.powf(batch_bytes as f32 / self.reference_bytes as f32),
        })
    }
    pub fn resolve(&self, credit: usize, lr: f32) -> Result<(usize, f32)> {
        if !(1..=8).contains(&self.sequences) || !(1..=4096).contains(&credit)
            || self.reference_bytes == 0 || self.reference_bytes > 4096 {
            return Err("invalid batch dimensions".into());
        }
        let total = self.update_bytes.unwrap_or(credit * self.sequences);
        if total == 0 || total > 4096 || total % self.sequences != 0 || total / self.sequences > credit {
            return Err("update bytes must be divisible by sequence count, <=4096, and <= credit times sequences".into());
        }
        let ratio = total as f32 / self.reference_bytes as f32;
        let effective = lr * match self.rate_scale {
            RateScale::None => 1.0,
            RateScale::Sqrt => ratio.sqrt(),
            RateScale::Linear => ratio,
        };
        if !effective.is_finite() || effective <= 0.0 || effective > 1.0 {
            return Err("scaled learning rate must be in (0,1]".into());
        }
        self.resolve_momentum(total)?;
        self.schedule.validate()?;
        Ok((total / self.sequences, effective))
    }
}

pub fn train_observed_batch_options(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    learning: Learning, sparse_momentum: bool, backend: TrainingBackend, options: BatchOptions,
    on_event: impl FnMut(&Model, TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    if sparse_momentum && !learning.momentum { return Err("sparse momentum requires momentum".into()); }
    train_observed_impl(model, path, epochs, lr, learning, sparse_momentum, backend, options, on_event)
}

/// Schedule positions count actual observed bytes, including checkpoint history.
/// Warmup starts at 10% of peak; cosine decay follows warmup.
#[derive(Clone, Copy, Debug)]
pub struct RateSchedule {
    pub warmup_bytes: u64,
    pub decay_bytes: u64,
    pub floor: f32,
    pub adaptive: bool,
    pub initial_multiplier: f32,
}
impl Default for RateSchedule {
    fn default()->Self { Self {warmup_bytes:0,decay_bytes:0,floor:0.1,adaptive:false,initial_multiplier:1.0} }
}
impl RateSchedule {
    fn validate(&self)->Result<()> {
        if !self.floor.is_finite() || !(0.01..=1.0).contains(&self.floor)
            || !self.initial_multiplier.is_finite() || !(self.floor..=1.0).contains(&self.initial_multiplier) {
            return Err("learning rate floor must be in [0.01,1]".into());
        }
        Ok(())
    }
    fn factor(&self, bytes:u64)->f32 {
        if self.warmup_bytes>0 && bytes<self.warmup_bytes {
            return 0.1+0.9*(bytes as f64/self.warmup_bytes as f64) as f32;
        }
        if self.decay_bytes==0 {return 1.0;}
        let t=(bytes.saturating_sub(self.warmup_bytes) as f64/self.decay_bytes as f64).min(1.0);
        self.floor+(1.0-self.floor)*(0.5+0.5*(std::f64::consts::PI*t).cos()) as f32
    }
}
struct RateController {
    schedule:RateSchedule,
    bytes:u64,
    multiplier:f32,
    fast:Option<f64>,
    slow:Option<f64>,
    bad:usize,
    clipped:usize,
    cooldown:usize,
    reductions:usize,
    last:f32,
}
impl RateController {
    fn new(schedule:RateSchedule,bytes:u64)->Self {
        Self {schedule,bytes,multiplier:if schedule.adaptive {schedule.initial_multiplier}else{1.},fast:None,slow:None,bad:0,clipped:0,cooldown:8,reductions:0,last:0.}
    }
    fn rate(&mut self,base:f32,window:&[Trace])->Result<f32> {
        if window.is_empty() {return Err("empty training window".into());}
        if self.schedule.adaptive {
            if window.iter().any(|t| !t.probabilities[t.target as usize].is_finite()) {return Err("nonfinite training probability".into());}
            let loss=window.iter().map(|t| -(t.probabilities[t.target as usize].max(1e-30) as f64).log2()).sum::<f64>()/window.len() as f64;
            if !loss.is_finite() {return Err("nonfinite training loss".into());}
            let fast=self.fast.map_or(loss,|v|0.8*v+0.2*loss);
            let slow=self.slow.map_or(loss,|v|0.98*v+0.02*loss);
            self.fast=Some(fast); self.slow=Some(slow);
            if self.cooldown>0 {self.cooldown-=1;self.bad=0;}
            else {
                self.bad=if fast>slow+0.25 {self.bad+1}else{0};
                if self.bad>=4 {self.reduce("sustained training loss increase");}
            }
        }
        let end=self.bytes.checked_add(window.len() as u64).ok_or("training schedule overflow")?;
        let factor=self.schedule.factor(end)*self.multiplier;
        self.last=base*factor;
        self.bytes=end;
        Ok(self.last)
    }
    fn observe_norm(&mut self,norm:f64) {
        if !self.schedule.adaptive || self.cooldown>0 {self.clipped=0;return;}
        self.clipped=if norm>2.0 {self.clipped+1}else{0};
        if self.clipped>=3 {self.reduce("repeated severe gradient clipping");}
    }
    fn reduce(&mut self,reason:&str) {
        let next=(self.multiplier*0.5).max(self.schedule.floor);
        if next<self.multiplier {
            self.multiplier=next; self.reductions+=1;
            eprintln!("  [Schedule] {reason}; LR multiplier {next:.6} after {} bytes",self.bytes);
        }
        self.bad=0;self.clipped=0;self.cooldown=8;
    }
}

struct HeadBackend {
    kernel: Option<gpu_head::Kernel>,
    mode: TrainingBackend,
    selected: Option<bool>,
    windows: usize,
    samples: [usize; 2],
    elapsed: [Duration; 2],
    used: [usize; 2],
    rate: RateController,
}
impl HeadBackend {
    fn new(mode: TrainingBackend, supported: bool, schedule:RateSchedule, prior_bytes:u64) -> Result<Self> {
        let mut selected = match mode { TrainingBackend::Cpu => Some(false), TrainingBackend::Gpu => Some(true), TrainingBackend::Auto => None };
        let kernel = if mode == TrainingBackend::Cpu { None }
        else if !supported {
            if mode == TrainingBackend::Gpu { return Err("GPU head training requires no retrieval, total credit <= 512, width <= 512 and active <= 4".into()); }
            eprintln!("  [Backend] CPU selected (GPU shape unsupported)");
            selected = Some(false); None
        } else {
            match gpu_head::Kernel::new() {
                Ok(kernel) => Some(kernel),
                Err(error) if mode == TrainingBackend::Auto => {
                    eprintln!("  [Backend] GPU unavailable: {error}; using CPU");
                    selected = Some(false); None
                }
                Err(error) => return Err(error),
            }
        };
        Ok(Self { kernel, mode, selected, windows: 0, samples: [0;2], elapsed: [Duration::ZERO;2], used: [0;2], rate:RateController::new(schedule,prior_bytes) })
    }
    fn update(&mut self, model: &mut Model, window: &[Trace], lr: f32,
              auxiliary: Option<&mut future_word::Head>, work: &mut Workspace) -> Result<f64> {
        let start = Instant::now();
        let lr=self.rate.rate(lr,window)?;
        if model.fabric.live_banks==Some(0) {
            // No local predictions or head gradients during shared pretraining.
            // Defer GPU calibration until both paths have real work.
            let norm=update_objective::<true,{usize::MAX}>(model,window,lr,auxiliary,work)
                .ok_or("invalid shared pretraining update")?;
            self.rate.observe_norm(norm);
            self.used[0]+=1;
            return Ok(norm);
        }
        let resident_calibration=self.kernel.as_ref().is_some_and(|k|k.resident_enabled());
        let mut gpu = self.selected.unwrap_or(if resident_calibration {self.windows>=4}else{self.windows%2==1});
        if gpu {
            let kernel = self.kernel.as_mut().expect("GPU selected without kernel");
            let result = gpu_head::Batch::submit(kernel, model, window, &work.group_velocity).and_then(|batch| {
                let Some(mut batch)=batch else{return Ok(None);};
                // Queue the dispatch/readback first, then do independent CPU
                // reduction and gradient pool allocation while the device runs.
                let mut bias = [0.0f32; VOCAB];
                let mut touched = vec![false; model.config.groups];
                for step in window.iter().rev() {
                    let mut error = step.probabilities;
                    error[step.target as usize] -= 1.0;
                    for (g, delta) in bias.iter_mut().zip(error) { *g += delta; }
                    for cell in &step.cells { touched[cell.index] = true; }
                }
                let count = touched.iter().filter(|&&x| x).count();
                work.groups.resize_with(count.max(work.groups.len()), || Group::zero(model.config.width));
                batch.finish(kernel)?;
                work.prepared_bias = Some(bias);
                Ok(Some(batch))
            });
            match result {
                Ok(Some(batch)) => work.gpu_adjoints = Some(batch),
                Ok(None) => gpu=false,
                Err(error) if self.mode == TrainingBackend::Auto => {
                    // The batch has not mutated model weights or optimizer state.
                    eprintln!("  [Backend] GPU batch failed: {error}; using CPU");
                    self.selected = Some(false);
                    self.kernel = None;
                    gpu = false;
                }
                Err(error) => return Err(error),
            }
        }
        if !gpu {if let Some(kernel)=&mut self.kernel {kernel.invalidate_resident();}}
        let norm = update_objective::<true, {usize::MAX}>(model, window, lr, auxiliary, work)
            .ok_or("empty optimizer window or nonfinite gradient; update aborted")?;
        if gpu {
            if let Some(kernel)=&mut self.kernel {
                let clip=if norm>1.0 {(1.0/norm) as f32}else{1.0};
                let eta=lr*clip/window.len() as f32;
                kernel.replay_resident(model.config.width,eta*work.rates.head,work.momentum_decay.unwrap_or(0.9))?;
            }
        }
        let index = usize::from(gpu);
        self.used[index] += 1;
        if self.selected.is_none() {
            // First CPU and GPU windows warm up; then measure three each.
            let timed=if resident_calibration {self.windows!=0 && self.windows!=4}else{self.windows>=2};
            if timed {
                self.samples[index] += 1;
                self.elapsed[index] += start.elapsed();
            }
            if self.windows == 7 {
                let cpu = if self.samples[0]>0 {self.elapsed[0].as_secs_f64()/self.samples[0] as f64}else{f64::INFINITY};
                let gpu = if self.samples[1]>0 {self.elapsed[1].as_secs_f64()/self.samples[1] as f64}else{f64::INFINITY};
                // Require a margin to offset noise and device overhead.
                let choose_gpu = gpu < cpu * 0.9;
                self.selected = Some(choose_gpu);
                eprintln!("  [Backend] {} selected | CPU {:.3} ms/update | GPU {:.3} ms/update",
                    if choose_gpu {"GPU"} else {"CPU"},cpu*1000.0,gpu*1000.0);
                if !choose_gpu { self.kernel = None; }
            }
        }
        self.rate.observe_norm(norm);
        self.windows += 1;
        Ok(norm)
    }
}
impl Drop for HeadBackend {
    fn drop(&mut self) {
        if self.mode != TrainingBackend::Cpu {
            eprintln!("  [Backend] Updates: CPU {} | GPU {}", self.used[0], self.used[1]);
        }
        if self.rate.schedule.adaptive || self.rate.schedule.warmup_bytes>0 || self.rate.schedule.decay_bytes>0 {
            eprintln!("  [Schedule] Final LR {:.8} | reductions {} | exposure {} bytes",self.rate.last,self.rate.reductions,self.rate.bytes);
        }
    }
}

fn independent_window(model: &Model, bytes: &[u8], credit: usize) -> Result<Vec<Trace>> {
    // Each task reads immutable weights. Merge in corpus order, regardless
    // of completion order, for reproducible gradient accumulation.
    std::thread::scope(|scope| -> Result<Vec<Trace>> {
        let tasks: Vec<_> = bytes.chunks(credit).map(|chunk| scope.spawn(move || {
            let mut session = model.session();
            let mut input = START;
            let mut traces = Vec::with_capacity(chunk.len());
            for &target in chunk {
                let trace = model.trace(&mut session, input, target);
                session.observe(&trace.probabilities, target);
                traces.push(trace);
                input = u16::from(target);
            }
            traces
        })).collect();
        let mut window = Vec::with_capacity(bytes.len());
        for task in tasks {
            window.extend(task.join().map_err(|_| "independent training worker panicked")?);
        }
        Ok(window)
    })
}

/// Matched short episode baseline for the continuous fabric experiments.
/// Each episode has a fresh session and exactly one ordinary SGD update.
#[derive(Default)]
pub struct EpisodeTrainer {
    workspace: Workspace,
}
impl EpisodeTrainer {
    pub fn train(&mut self, model:&mut Model, bytes:&[u8], rate:f32)->Result<()> {
        if bytes.is_empty() || bytes.len()>256 || !(0.0..=1.0).contains(&rate) || rate==0.
            || model.config.groups>256 || model.has_memory() || model.pathways()!="electric" {
            return Err("matched baseline requires electric SESF, at most 256 groups and 1 to 256 bytes".into());
        }
        let count=model.trained_bytes.checked_add(bytes.len() as u64).ok_or("episode exposure overflow")?;
        let mut session=model.session();
        let mut input=START;
        let mut window=Vec::with_capacity(bytes.len());
        for &byte in bytes {
            let trace=model.trace(&mut session,input,byte);
            session.observe(&trace.probabilities,byte);
            input=byte.into();
            window.push(trace);
        }
        self.workspace.groups.retain(|g|g.gate.len()==model.config.width);
        update_objective::<true,{usize::MAX}>(model,&window,rate,None,&mut self.workspace)
            .ok_or("invalid episode gradient")?;
        model.trained_bytes=count;
        Ok(())
    }
}

// Each stream owns a contiguous disjoint file range, its reader and session.
// Only the credit window is buffered. No hidden state is shared between lanes.
struct StreamLane {
    reader: BufReader<File>,
    remaining: u64,
    session: Session,
    input: u16,
    bytes: Vec<u8>,
}
fn stream_ranges(size: u64, lanes: usize) -> Vec<(u64, u64)> {
    let q = size / lanes as u64;
    let r = size % lanes as u64;
    (0..lanes as u64).map(|i| {
        let offset = i*q+i.min(r);
        (offset, q + u64::from(i<r))
    }).collect()
}
fn stream_lanes(model: &Model, file: &Path, size: u64, lanes: usize, credit: usize) -> Result<Vec<StreamLane>> {
    stream_ranges(size, lanes).into_iter().filter(|&(_, n)| n>0).map(|(offset, remaining)| {
        let mut reader = BufReader::new(File::open(file)?);
        reader.seek(SeekFrom::Start(offset))?;
        Ok(StreamLane { reader, remaining, session: model.session(), input: START,
            bytes: Vec::with_capacity(credit) })
    }).collect()
}
fn carried_window(model: &Model, lanes: &mut [StreamLane], credit: usize,
                  starts: &mut Vec<usize>) -> Result<Vec<Trace>> {
    starts.clear();
    std::thread::scope(|scope| -> Result<Vec<Trace>> {
        let tasks: Vec<_> = lanes.iter_mut().map(|lane| scope.spawn(move || -> Result<Vec<Trace>> {
            let count = lane.remaining.min(credit as u64) as usize;
            lane.bytes.resize(count, 0);
            lane.reader.read_exact(&mut lane.bytes)?;
            lane.remaining -= count as u64;
            let mut traces = Vec::with_capacity(count);
            for &target in &lane.bytes {
                let trace = model.trace(&mut lane.session, lane.input, target);
                lane.session.observe(&trace.probabilities, target);
                traces.push(trace);
                lane.input = u16::from(target);
            }
            Ok(traces)
        })).collect();
        let mut window = Vec::with_capacity(tasks.len() * credit);
        for task in tasks {
            let traces = task.join().map_err(|_| "persistent training worker panicked")??;
            if !traces.is_empty() {
                starts.push(window.len());
                window.extend(traces);
            }
        }
        Ok(window)
    })
}

fn recycle_carried(lanes: &mut [StreamLane], window: Vec<Trace>) {
    // Lane order matches the merged window. The bytes vector records the
    // exact length of each stream's current credit segment, including tails.
    let mut traces = window.into_iter();
    for lane in lanes {
        for _ in 0..lane.bytes.len() {
            lane.session.recycle(traces.next().expect("trace per carried byte"));
        }
    }
    debug_assert!(traces.next().is_none());
}

fn train_observed_impl(
    model: &mut Model, path: &Path, epochs: u32, lr: f32,
    learning: Learning, sparse_momentum: bool, backend: TrainingBackend, options: BatchOptions,
    mut on_event: impl FnMut(&Model, TrainingEvent) -> Result<()>,
) -> Result<Metrics> {
    let Learning{credit,auxiliary:future_word_weight,momentum}=learning;
    let (credit_window, lr) = options.resolve(credit, lr)?;
    let sequences = options.sequences;
    if !(1..=4096).contains(&credit_window) || !future_word_weight.is_finite()
        || !(0.0..=1.0).contains(&future_word_weight) {
        return Err("invalid temporal credit window or auxiliary objective weight".into());
    }
    if epochs == 0 || epochs > 100_000 || !(lr.is_finite() && lr > 0.0 && lr <= 1.0) {
        return Err("epochs must be positive and lr must be in (0, 1]".into());
    }
    if !(1..=8).contains(&sequences) || credit_window.saturating_mul(sequences) > 4096 {
        return Err("sequences must be 1 to 8 with total credit <= 4096".into());
    }
    if sequences > 1 && (model.has_memory() || future_word_weight != 0.0) {
        return Err("independent sequences require retrieval and future-word auxiliary loss off".into());
    }
    if model.config.groups>256 && (!model.fabric.banked() || model.has_memory() || future_word_weight!=0.0 || (momentum && !sparse_momentum)) {
        return Err("large training requires banked, no retrieval/auxiliary, and SGD or sparse momentum".into());
    }
    if model.fabric.hierarchy() && (model.has_memory() || future_word_weight!=0.0) {
        return Err("hierarchy requires retrieval and auxiliary objective off".into());
    }
    let supported = !model.has_memory() && credit_window * sequences <= 512
        && model.config.width <= 512 && model.config.active <= 4;
    options.rates.validate()?;
    if options.resident_forward && (!cfg!(windows) || backend!=TrainingBackend::Gpu ||
        sequences<2 || options.context!=SequenceContext::Carry || (momentum && !sparse_momentum) ||
        model.pathways()!="electric,banked" || model.config.active!=1 || model.routing_interval()!=1 ||
        model.config.width>256 || model.development().is_some()) {
        return Err("resident forward requires Windows, GPU, 2 to 8 carried sequences, electric,banked, width <=256, one group per byte, no development and SGD or sparse momentum".into());
    }
    if (options.balance_slow || options.calibrate_slow) && !model.fabric.chunk_mode().is_some_and(crate::model::chunk::Mode::stable){
        return Err("slow balancing requires chunk-stable or chunk-wide".into());
    }
    if options.resident_heads && (!momentum || !sparse_momentum || backend==TrainingBackend::Cpu) {
        return Err("resident GPU heads require GPU/auto and sparse momentum".into());
    }
    if options.packed_gradients && !options.resident_heads{return Err("packed gradients require resident heads".into());}
    let mut head_backend = HeadBackend::new(backend, supported, options.schedule, model.trained_bytes)?;
    if options.resident_heads {
        if let Some(kernel)=&mut head_backend.kernel {
            if let Err(error)=kernel.enable_resident(model.config.groups,model.config.width) {
                if backend==TrainingBackend::Gpu {return Err(error);}
                eprintln!("  [Backend] Resident cache unavailable: {error}; using ordinary selection");
            }else if options.packed_gradients {
                if let Err(error)=kernel.enable_packed(){
                    if backend==TrainingBackend::Gpu{return Err(error);}
                    eprintln!("  [Backend] Packed gradients unavailable: {error}; using FP32 readback");
                }
            }
        }
    }
    let files = corpus_files(path)?;
    let sizes = files.iter().map(|f| f.metadata().map(|m| m.len()))
        .collect::<std::io::Result<Vec<_>>>()?;
    let epoch_total = sizes.iter().try_fold(0u64, |sum, &n|
        sum.checked_add(n).ok_or("corpus size overflow"))?;
    let total = epoch_total.checked_mul(epochs as u64).ok_or("epoch byte count overflow")?;
    if total == 0 { return Err("corpus contains zero bytes".into()); }

    on_event(model, TrainingEvent::Started(TrainingPlan {
        parameters: model.parameter_count(),
        corpus: path.to_owned(), files: files.len(), bytes_per_epoch: epoch_total,
        total_bytes: total, epochs, learning_rate: lr, config: model.config.clone(),
        prior_trained_bytes: model.trained_bytes,
    }))?;
    let start = Instant::now();
    let mut metrics = Metrics::default();
    let mut last_snapshot = None;
    for epoch in 1..=epochs {
        let epoch_start = Instant::now();
        let mut epoch_metrics = Metrics::default();
        let mut epoch_done = 0u64;
        let mut optimizer = OptimizerTotals::default();
        let mut auxiliary = (future_word_weight > 0.0).then(|| future_word::Head::new(
            model.config.groups, model.config.width, model.config.seed, future_word_weight));
        let mut work = Workspace::default();
        if let Some(kernel)=&mut head_backend.kernel {kernel.invalidate_resident();}
        work.independent_sequences = sequences > 1;
        work.rates=options.rates;
        work.balance_slow=options.balance_slow;
        work.calibrate_slow=options.calibrate_slow;
        work.sparse_router = model.fabric.banked() && (!momentum || sparse_momentum);
        work.momentum_decay = Some(options.resolve_momentum(credit_window * sequences)?);
        if momentum {
            work.sparse_momentum = sparse_momentum;
            let mut count = model.parameter_count();
            if sparse_momentum {
                count -= model.config.groups * Group::floats(model.config.width);
                work.group_velocity.resize_with(model.config.groups, || None);
            }
            if work.sparse_router { count-=model.router.len(); }
            work.velocity.resize(count + auxiliary.as_ref().map_or(0, |h|h.weights.len()), 0.);
        }

        let snapshot = |file_index: usize, file: &Path, file_done: u64,
                        file_total: u64, epoch_done: u64, total_metrics: &Metrics,
                        epoch_metrics: &Metrics, optimizer: &OptimizerTotals,
                        trained_bytes: u64, rate:&RateController| {
            let mut total_metrics = total_metrics.clone();
            total_metrics.elapsed = start.elapsed();
            let mut epoch_metrics = epoch_metrics.clone();
            epoch_metrics.elapsed = epoch_start.elapsed();
            TrainingSnapshot {
                epoch, epochs, file_index, files: files.len(), file: file.to_owned(),
                file_bytes: file_done, file_total_bytes: file_total,
                epoch_bytes: epoch_done, epoch_total_bytes: epoch_total,
                bytes: total_metrics.bytes, total_bytes: total,
                total_metrics, epoch_metrics, optimizer_steps: optimizer.steps,
                clipped_steps: optimizer.clipped,
                average_gradient_norm: optimizer.gradient_sum / optimizer.steps.max(1) as f64,
                maximum_gradient_norm: optimizer.gradient_max,
                effective_learning_rate:rate.last, adaptive_multiplier:rate.multiplier,
                adaptive_reductions:rate.reductions, trained_bytes,
            }
        };

        for (index, file) in files.iter().enumerate() {
            if sequences > 1 && options.context == SequenceContext::Carry {
                let mut lanes = stream_lanes(model, file, sizes[index], sequences, credit_window)?;
                #[cfg(windows)]
                let mut forward=if options.resident_forward {
                    let mut f=gpu_head::Forward::new(head_backend.kernel.as_mut().ok_or("GPU unavailable")?,
                        model,lanes.len(),credit_window)?;
                    if index>0 {f.carry_optimizer(&work.group_velocity,model.config.width);}
                    Some(f)
                } else {None};
                let mut file_done = 0u64;
                while lanes.iter().any(|lane| lane.remaining > 0) {
                    #[cfg(windows)]
                    let window=if let Some(f)=&mut forward {
                        for lane in &mut lanes {
                            let count=lane.remaining.min(credit_window as u64) as usize;
                            lane.bytes.resize(count,0);
                            lane.reader.read_exact(&mut lane.bytes)?;
                            lane.remaining-=count as u64;
                        }
                        let slices:Vec<_>=lanes.iter().map(|lane|lane.bytes.as_slice()).collect();
                        f.window(head_backend.kernel.as_mut().ok_or("GPU unavailable")?,model,&slices,&mut work.sequence_starts)?
                    }else{carried_window(model,&mut lanes,credit_window,&mut work.sequence_starts)?};
                    #[cfg(not(windows))]
                    let window=carried_window(model,&mut lanes,credit_window,&mut work.sequence_starts)?;
                    let count = window.len() as u64;
                    for trace in &window {
                        metrics.record(&trace.probabilities, trace.target);
                        epoch_metrics.record(&trace.probabilities, trace.target);
                    }
                    let norm = head_backend.update(model, &window, lr, None, &mut work)?;
                    optimizer.record(norm);
                    model.trained_bytes += count;
                    model.advance_development();
                    epoch_done += count;
                    file_done += count;
                    model.fabric.rewire(&model.config, model.trained_bytes, &mut work.velocity);
                    if !options.resident_forward {recycle_carried(&mut lanes,window);}
                    on_event(model, TrainingEvent::Progress(snapshot(
                        index + 1, file, file_done, sizes[index], epoch_done,
                        &metrics, &epoch_metrics, &optimizer, model.trained_bytes, &head_backend.rate,
                    )))?;
                }
                continue;
            }
            let mut reader = BufReader::new(File::open(file)?);
            if sequences > 1 {
                let mut bytes = vec![0u8; credit_window * sequences];
                let mut file_done = 0u64;
                loop {
                    let mut count = 0;
                    while count < bytes.len() {
                        let n = reader.read(&mut bytes[count..])?;
                        if n == 0 { break; }
                        count += n;
                    }
                    if count == 0 { break; }
                    let window = independent_window(model, &bytes[..count], credit_window)?;
                    for trace in &window {
                        metrics.record(&trace.probabilities, trace.target);
                        epoch_metrics.record(&trace.probabilities, trace.target);
                    }
                    let norm = head_backend.update(model, &window, lr, None, &mut work)?;
                    optimizer.record(norm);
                    model.trained_bytes += count as u64;
                    model.advance_development();
                    epoch_done += count as u64;
                    file_done += count as u64;
                    model.fabric.rewire(&model.config, model.trained_bytes, &mut work.velocity);
                    on_event(model, TrainingEvent::Progress(snapshot(
                        index + 1, file, file_done, sizes[index], epoch_done,
                        &metrics, &epoch_metrics, &optimizer, model.trained_bytes, &head_backend.rate,
                    )))?;
                }
                continue;
            }
            let mut session = model.session();
            let mut input = START;
            let mut window = Vec::with_capacity(credit_window);
            let mut buffer = [0u8; 65536];
            let mut file_done = 0u64;
            loop {
                let n = reader.read(&mut buffer)?;
                if n == 0 { break; }
                for &target in &buffer[..n] {
                    let trace = model.trace(&mut session, input, target);
                    metrics.record(&trace.probabilities, target);
                    epoch_metrics.record(&trace.probabilities, target);
                    session.observe(&trace.probabilities, target);
                    window.push(trace);
                    if window.len() == credit_window {
                        let norm = head_backend.update(model, &window, lr, auxiliary.as_mut(), &mut work)?;
                        optimizer.record(norm);
                        model.fabric.rewire(&model.config, model.trained_bytes + 1, &mut work.velocity);
                        for step in window.drain(..) {session.recycle(step);}
                    }
                    input = target as u16;
                    model.trained_bytes += 1;
                    if window.is_empty(){model.advance_development();}
                    epoch_done += 1;
                    file_done += 1;
                    if metrics.bytes % 1024 == 0 {
                        on_event(model, TrainingEvent::Progress(snapshot(
                            index + 1, file, file_done, sizes[index], epoch_done,
                            &metrics, &epoch_metrics, &optimizer, model.trained_bytes, &head_backend.rate,
                        )))?;
                    }
                }
            }
            if !window.is_empty() {
                let norm = head_backend.update(model, &window, lr, auxiliary.as_mut(), &mut work)?;
                model.advance_development();
                optimizer.record(norm);
            }
        }
        let index = files.len() - 1;
        let completed = snapshot(
            files.len(), &files[index], sizes[index], sizes[index], epoch_done,
            &metrics, &epoch_metrics, &optimizer, model.trained_bytes, &head_backend.rate,
        );
        on_event(model, TrainingEvent::EpochCompleted(completed.clone()))?;
        last_snapshot = Some(completed);
    }
    metrics.elapsed = start.elapsed();
    let mut completed = last_snapshot.expect("positive epochs yield a final snapshot");
    completed.total_metrics = metrics.clone();
    on_event(model, TrainingEvent::Finished(completed))?;
    Ok(metrics)
}

/// Streaming online learning. Predictions are scored before each observed byte
/// changes the model, and fast traces are reset at each file boundary.
pub fn adapt(model: &mut Model, path: &Path, lr: f32) -> Result<Metrics> {
    adapt_with_update(model, path, lr, OnlineUpdate::All)
}

/// Streaming evaluation with a specified weight update rule.
pub fn adapt_with_update(
    model: &mut Model,
    path: &Path,
    lr: f32,
    update: OnlineUpdate,
) -> Result<Metrics> {
    match update {
        OnlineUpdate::ReadoutOnly => adapt_stream(model, path, |model, session, input, target| {
            model.adapt_stream_readout_step(session, input, target, lr)
        }),
        _ => adapt_stream(model, path, |model, session, input, target| {
            model.adapt_step_with_update(session, input, target, lr, update)
        }),
    }
}

fn adapt_stream(
    model: &mut Model,
    path: &Path,
    mut step: impl FnMut(&mut Model, &mut Session, u16, u8) -> Result<[f32; VOCAB]>,
) -> Result<Metrics> {
    let files = corpus_files(path)?;
    let start = Instant::now();
    let mut metrics = Metrics::default();
    for file in files {
        let mut reader = BufReader::new(File::open(file)?);
        let mut session = model.session();
        let mut input = START;
        let mut buffer = [0u8; 65536];
        loop {
            let n = reader.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            for &target in &buffer[..n] {
                let probabilities = step(model, &mut session, input, target)?;
                metrics.record(&probabilities, target);
                input = target as u16;
            }
        }
    }
    if metrics.bytes == 0 {
        return Err("corpus contains zero bytes".into());
    }
    metrics.elapsed = start.elapsed();
    Ok(metrics)
}

pub trait Predictor {
    fn new_session(&self) -> Session;
    fn next(&mut self, session: &mut Session, input: u16) -> Result<[f32; VOCAB]>;
}

impl Predictor for Model {
    fn new_session(&self) -> Session { self.session() }
    fn next(&mut self, session: &mut Session, input: u16) -> Result<[f32; VOCAB]> {
        Ok(self.predict(session, input))
    }
}

impl Predictor for LazyModel {
    fn new_session(&self) -> Session { self.session() }
    fn next(&mut self, session: &mut Session, input: u16) -> Result<[f32; VOCAB]> {
        self.predict(session, input)
    }
}

pub fn evaluate<P: Predictor>(model: &mut P, path: &Path) -> Result<Metrics> {
    evaluate_with_progress(model, path, |_, _| Ok(()))
}

/// Score each byte before observing it, with session-local plasticity enabled.
/// Persistent weights are unchanged and plastic state resets at each file boundary.
pub fn evaluate_session_plasticity<P: Predictor>(model: &mut P, path: &Path) -> Result<Metrics> {
    evaluate_sessions(model, path, true, |_, _| Ok(()))
}

/// Held-out evaluation with a cooperative cancellation/progress callback.
pub fn evaluate_with_progress<P: Predictor>(
    model: &mut P, path: &Path,
    progress: impl FnMut(u64, u64) -> Result<()>,
) -> Result<Metrics> {
    evaluate_sessions(model, path, false, progress)
}

fn evaluate_sessions<P: Predictor>(
    model: &mut P,
    path: &Path,
    plasticity: bool,
    mut progress: impl FnMut(u64, u64) -> Result<()>,
) -> Result<Metrics> {
    let files = corpus_files(path)?;
    let mut total = 0u64;
    for file in &files {
        total = total.checked_add(file.metadata()?.len()).ok_or("corpus size overflow")?;
    }
    if total == 0 { return Err("validation corpus contains zero bytes".into()); }
    let start = std::time::Instant::now();
    let mut metrics = Metrics::default();
    for path in files {
        let mut reader = BufReader::new(File::open(path)?);
        let mut session = model.new_session();
        if plasticity {
            session.enable_plasticity();
        }
        let mut input = START;
        let mut buffer = [0u8; 65536];
        loop {
            let n = reader.read(&mut buffer)?;
            if n == 0 { break; }
            for &target in &buffer[..n] {
                let probabilities = model.next(&mut session, input)?;
                metrics.record(&probabilities, target);
                session.observe(&probabilities, target);
                input = target as u16;
                if metrics.bytes % 4096 == 0 { progress(metrics.bytes, total)?; }
            }
        }
    }
    metrics.elapsed = start.elapsed();
    progress(metrics.bytes, total)?;
    Ok(metrics)
}

pub(crate) fn sample(probabilities: &[f32; VOCAB], temperature: f32, rng: &mut crate::model::Rng) -> u8 {
    if temperature <= 0.0 {
        return probabilities.iter().enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u8;
    }
    let mut weights = [0.0f32; VOCAB];
    let mut total = 0.0;
    for (i, &p) in probabilities.iter().enumerate() {
        weights[i] = p.max(1e-30).powf(1.0 / temperature);
        total += weights[i];
    }
    let mut r = rng.float() * total;
    for (i, weight) in weights.iter().enumerate() {
        r -= weight;
        if r <= 0.0 { return i as u8; }
    }
    255
}

// SplitMix64 finalizer avoids the near-zero first xorshift draw for
// small user seeds (42..46 previously selected byte zero systematically).
fn generation_seed(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

pub fn generate(model: &mut LazyModel, prompt: &[u8], length: usize, temperature: f32, seed: u64)
    -> Result<Vec<u8>>
{
    generate_with_plasticity(model, prompt, length, temperature, seed, false)
}

/// Optional session-local adaptation during generation. No permanent weights
/// are modified, and sampled bytes are not used as supervised targets.
pub fn generate_with_plasticity(model: &mut LazyModel, prompt: &[u8], length: usize,
                                temperature: f32, seed: u64, plasticity: bool)
    -> Result<Vec<u8>>
{
    if !temperature.is_finite() || temperature < 0.0 || temperature > 10.0 {
        return Err("temperature must be between 0 and 10".into());
    }
    let mut session = model.session();
    if plasticity { session.enable_plasticity(); }
    let mut next = model.predict(&mut session, START)?;
    for &byte in prompt {
        session.observe(&next, byte);
        next = model.predict(&mut session, byte as u16)?;
    }
    let mut rng = crate::model::Rng::new(generation_seed(seed));
    let mut output = Vec::with_capacity(length);
    for _ in 0..length {
        let byte = sample(&next, temperature, &mut rng);
        output.push(byte);
        session.observe(&next, byte);
        next = model.predict(&mut session, byte as u16)?;
    }
    Ok(output)
}

#[cfg(windows)]
#[path = "native/process.rs"]
mod process;

#[cfg(windows)]
pub use process::{cpu_time as process_cpu_time, peak_bytes as estimated_peak_rss_bytes};

#[cfg(not(windows))]
pub fn process_cpu_time() -> Option<Duration> { None }

#[cfg(not(windows))]
pub fn estimated_peak_rss_bytes() -> Option<u64> {
    // Linux VmHWM is a process peak, not a pure model-only allocation estimate.
    let text = fs::read_to_string("/proc/self/status").ok()?;
    let line = text.lines().find(|line| line.starts_with("VmHWM:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
}

pub fn active_fraction(cfg: &Config) -> f64 { cfg.active as f64 / cfg.groups as f64 }

#[cfg(all(test, unix))]
mod corpus_security_tests {
    use super::*;

    #[test]
    fn rejects_symlinked_corpus_entries() {
        let root = std::env::temp_dir().join(format!("synthera-corpus-symlink-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let result = (|| -> Result<()> {
            fs::write(root.join("sample.txt"), b"data")?;
            assert_eq!(corpus_files(&root)?.len(), 1);
            std::os::unix::fs::symlink(&root, root.join("loop"))?;
            assert!(corpus_files(&root).is_err());
            Ok(())
        })();
        fs::remove_dir_all(&root).unwrap();
        result.unwrap();
    }
}

#[cfg(test)]
#[path = "train/delayed_credit.rs"]
mod delayed_credit;

#[cfg(test)]
#[path = "train/credit_span.rs"]
pub(crate) mod credit_span;

#[cfg(test)]
mod consolidation_tests {
    use super::*;
    #[test]
    fn learned_composition_matches_unrolled_loss() {
        let mut m=Model::new(Config{groups:1,active:1,width:4,chunk:8,seed:101}).unwrap();
        m.enable_pathways("consolidate").unwrap();
        for w in &mut m.groups[0].head {*w*=16.;}
        m.groups[0].chemical_decay.fill(0.2);
        m.groups[0].protein_decay.fill(0.7);
        let trace=|model:&Model|{
            let mut state=model.session();
            let mut input=START;
            b"abaccaba".iter().map(|&b|{
                let step=model.trace(&mut state,input,b);
                input=u16::from(b);
                step
            }).collect::<Vec<_>>()
        };
        let loss=|model:&Model|trace(model).iter().map(|step|-f64::from(step.probabilities[step.target as usize]).ln()).sum::<f64>()/8.;
        let mut next=m.clone();
        let norm=update(&mut next,&trace(&m),0.1).unwrap();
        let mut changed=0;
        for i in 0..m.fabric.weights.len(){
            let mut test=m.clone();
            test.fabric.weights[i]+=0.01;
            let high=loss(&test);
            test.fabric.weights[i]-=0.02;
            let numerical=(high-loss(&test))/0.02;
            let grad=f64::from(m.fabric.weights[i]-next.fabric.weights[i])*10.*norm.max(1.);
            assert!((grad-numerical).abs()<0.00015,"weight {i}: {grad} vs {numerical}");
            if grad.abs()>0.0001 {changed+=1;}
        }
        assert!(changed>5);
    }
}

#[cfg(test)]
mod trace_readout_tests {
    use super::*;

    #[test]
    fn trace_readout_is_neutral_then_has_correct_temporal_gradient() {
        let cfg = crate::model::Config { groups: 1, active: 1, width: 4, chunk: 8, seed: 101 };
        let mut electric = Model::new(cfg).unwrap();
        let mut model = electric.clone();
        electric.enable_pathways("electric").unwrap();
        model.enable_pathways("trace").unwrap();
        let (mut a, mut b) = (electric.session(), model.session());
        for input in std::iter::once(START).chain(b"abaccaba".iter().map(|&x| u16::from(x))) {
            assert_eq!(electric.predict(&mut a, input), model.predict(&mut b, input));
        }
        for weight in &mut model.groups[0].head { *weight *= 16.0; }
        model.groups[0].chemical_decay.fill(0.2);
        model.groups[0].protein_decay.fill(0.7);
        model.fabric.weights.fill(0.3);
        let trace = |m: &Model| {
            let mut state = m.session();
            let mut input = START;
            b"abaccaba".iter().map(|&byte| {
                let step = m.trace(&mut state, input, byte);
                input = u16::from(byte);
                step
            }).collect::<Vec<_>>()
        };
        let loss = |m: &Model| trace(m).iter().map(|s| {
            -f64::from(s.probabilities[s.target as usize]).ln()
        }).sum::<f64>() / 8.0;
        let mut next = model.clone();
        let norm = update(&mut next, &trace(&model), 0.1).unwrap();
        let mut nonzero = 0;
        for i in 0..model.fabric.weights.len() {
            let mut alt = model.clone();
            alt.fabric.weights[i] += 0.01;
            let high = loss(&alt);
            alt.fabric.weights[i] -= 0.02;
            let numerical = (high - loss(&alt)) / 0.02;
            let gradient = f64::from(model.fabric.weights[i] - next.fabric.weights[i]) * 10.0 * norm.max(1.0);
            assert!((gradient - numerical).abs() < 0.0002, "{i}: {gradient} vs {numerical}");
            nonzero += usize::from(gradient.abs() > 0.0001);
        }
        assert!(nonzero > 0);
        // Verify temporal credit through the existing slow retention parameters.
        for protein in [false, true] {
            let mut alt = model.clone();
            let weight = |m: &Model| if protein { m.groups[0].protein_decay[0] } else { m.groups[0].chemical_decay[0] };
            if protein { alt.groups[0].protein_decay[0] += 0.01; }
            else { alt.groups[0].chemical_decay[0] += 0.01; }
            let high = loss(&alt);
            if protein { alt.groups[0].protein_decay[0] -= 0.02; }
            else { alt.groups[0].chemical_decay[0] -= 0.02; }
            let numerical = (high - loss(&alt)) / 0.02;
            let gradient = f64::from(weight(&model) - weight(&next)) * 10.0 * norm.max(1.0);
            assert!((gradient - numerical).abs() < 0.0002);
        }
    }
}

#[cfg(test)]
mod mesh_learning_tests {
    use super::*;

    #[test]
    fn mesh_matches_electric_at_initialization_and_unrolled_gradient() {
        let cfg = crate::model::Config { groups: 1, active: 1, width: 4, chunk: 1, seed: 101 };
        let mut control = Model::new(cfg).unwrap();
        let mut model = control.clone();
        control.enable_pathways("electric").unwrap();
        model.enable_pathways("electric,mesh,bind").unwrap();
        let (mut a, mut b) = (control.session(), model.session());
        for input in std::iter::once(START).chain(b"abaccaba".iter().map(|&x| u16::from(x))) {
            assert_eq!(control.predict(&mut a, input), model.predict(&mut b, input));
        }
        for w in &mut model.groups[0].head { *w *= 16.0; }
        model.fabric.weights.fill(0.17);
        let trace = |m: &Model| {
            let mut state = m.session();
            let mut input = START;
            b"abaccaba".iter().map(|&byte| {
                let step = m.trace(&mut state, input, byte);
                input = u16::from(byte);
                step
            }).collect::<Vec<_>>()
        };
        let loss = |m: &Model| trace(m).iter().map(|s| {
            -f64::from(s.probabilities[s.target as usize]).ln()
        }).sum::<f64>() / 8.0;
        let mut next = model.clone();
        let norm = update(&mut next, &trace(&model), 0.1).unwrap();
        let mut nonzero = 0;
        for i in 0..model.fabric.weights.len() {
            let mut alt = model.clone();
            alt.fabric.weights[i] += 0.002;
            let high = loss(&alt);
            alt.fabric.weights[i] -= 0.004;
            let numerical = (high - loss(&alt)) / 0.004;
            let gradient = f64::from(model.fabric.weights[i] - next.fabric.weights[i]) * 10.0 * norm.max(1.0);
            assert!((gradient - numerical).abs() < 0.0004, "{i}: {gradient} vs {numerical}");
            nonzero += usize::from(gradient.abs() > 0.0001);
        }
        assert!(nonzero > 0);
    }
}

#[cfg(test)]
mod sparse_momentum_tests {
    use super::*;

    #[test]
    fn sparse_momentum_matches_dense_for_one_group() {
        let cfg = crate::model::Config { groups: 1, active: 1, width: 4, chunk: 8, seed: 73 };
        let mut dense = Model::new(cfg).unwrap();
        let mut sparse = dense.clone();
        let mut a = Workspace::default();
        a.velocity.resize(dense.parameter_count(), 0.0);
        let mut b = Workspace::default();
        b.sparse_momentum = true;
        b.group_velocity.push(None);
        b.velocity.resize(sparse.parameter_count() - Group::floats(4), 0.0);
        for _ in 0..3 {
            let trace = |m: &Model| {
                let mut session = m.session();
                let mut input = START;
                b"abaccaba".iter().map(|&byte| {
                    let t = m.trace(&mut session, input, byte);
                    input = u16::from(byte);
                    t
                }).collect::<Vec<_>>()
            };
            let da = trace(&dense);
            let db = trace(&sparse);
            update_objective::<true, {usize::MAX}>(&mut dense, &da, 0.04, None, &mut a);
            update_objective::<true, {usize::MAX}>(&mut sparse, &db, 0.04, None, &mut b);
            assert_eq!(dense.bias, sparse.bias);
            assert_eq!(dense.router, sparse.router);
            assert_eq!(dense.groups[0].arrays(), sparse.groups[0].arrays());
        }
    }
}

#[cfg(all(test, windows))]
mod gpu_training_tests {
    use super::*;

    #[test]
    #[ignore = "requires a physical Direct3D 11 GPU"]
    fn gpu_and_cpu_updates_agree() -> Result<()> {
        let cfg = Config { groups: 4, active: 2, width: 32, chunk: 8, seed: 73 };
        let mut cpu = Model::new(cfg)?;
        cpu.enable_pathways("electric,mesh,bind")?;
        cpu.set_routing_interval(1)?;
        let mut gpu = cpu.clone();
        let mut kernel = gpu_head::Kernel::new()?;
        let (mut a, mut b) = (Workspace::default(), Workspace::default());
        for _ in 0..3 {
            let trace = |m: &Model| {
                let mut state = m.session();
                let mut input = START;
                b"the cat and the dog".iter().map(|&byte| {
                    let t = m.trace(&mut state, input, byte);
                    state.observe(&t.probabilities, byte);
                    input = u16::from(byte);
                    t
                }).collect::<Vec<_>>()
            };
            let da = trace(&cpu);
            let db = trace(&gpu);
            b.gpu_adjoints = Some(gpu_head::Batch::compute(&mut kernel, &gpu, &db)?);
            update_objective::<true, {usize::MAX}>(&mut cpu, &da, 0.04, None, &mut a);
            update_objective::<true, {usize::MAX}>(&mut gpu, &db, 0.04, None, &mut b);
            for (x, y) in cpu.groups.iter().zip(&gpu.groups) {
                for (u, v) in x.arrays().into_iter().zip(y.arrays()) {
                    assert!(u.iter().zip(v).all(|(x, y)| (x-y).abs() < 2e-5));
                }
            }
            assert!(cpu.router.iter().zip(&gpu.router).all(|(x,y)| (x-y).abs() < 2e-5));
            assert!(cpu.fabric.weights.iter().zip(&gpu.fabric.weights).all(|(x,y)| (x-y).abs() < 2e-5));
        }
        Ok(())
    }
}

#[cfg(test)]
mod independent_batch_tests {
    use super::*;
    #[test]
    fn independent_sequences_reset_state_and_reverse_credit() -> Result<()> {
        let cfg = Config { groups: 1, active: 1, width: 4, chunk: 4, seed: 73 };
        let model = Model::new(cfg)?;
        let combined = independent_window(&model, b"abaccaba", 4)?;
        assert_eq!(combined.len(), 8);
        assert_eq!(combined[0].input, START);
        assert_eq!(combined[4].input, START);
        let left = independent_window(&model, b"abac", 4)?;
        let right = independent_window(&model, b"caba", 4)?;
        for (a,b) in combined.iter().zip(left.iter().chain(&right)) {
            assert_eq!(a.probabilities, b.probabilities);
        }
        let (mut a,mut b,mut c) = (model.clone(),model.clone(),model.clone());
        let mut work = Workspace::default();
        work.independent_sequences = true;
        let n = update_objective::<true,{usize::MAX}>(&mut a,&combined,0.04,None,&mut work).unwrap();
        let l = update(&mut b,&left,0.04).unwrap();
        let r = update(&mut c,&right,0.04).unwrap();
        assert!(n<=1.0 && l<=1.0 && r<=1.0);
        for ((a,b),c) in a.groups[0].arrays().into_iter().zip(b.groups[0].arrays()).zip(c.groups[0].arrays()) {
            for ((x,y),z) in a.iter().zip(b).zip(c) {
                assert!((*x-(*y+*z)*0.5).abs()<2e-6);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod persistent_stream_tests {
    use super::*;
    #[test]
    fn stream_ranges_cover_file_once() {
        assert_eq!(stream_ranges(11,4), vec![(0,3),(3,3),(6,3),(9,2)]);
        assert_eq!(stream_ranges(2,4), vec![(0,1),(1,1),(2,0),(2,0)]);
    }
    #[test]
    fn update_frequency_and_rate_are_independent() {
        let mut options = BatchOptions { sequences: 4, context: SequenceContext::Carry,
            update_bytes: Some(128), ..BatchOptions::default() };
        assert_eq!(options.resolve(128,0.04).unwrap(), (32,0.04));
        options.update_bytes = None;
        options.rate_scale = RateScale::Sqrt;
        assert_eq!(options.resolve(128,0.04).unwrap(), (128,0.08));
        options.rate_scale = RateScale::Linear;
        assert_eq!(options.resolve(128,0.04).unwrap(), (128,0.16));
        options.update_bytes = Some(127);
        assert!(options.resolve(128,0.04).is_err());
    }
    #[test]
    fn streams_keep_context_and_detach_reverse_credit() -> Result<()> {
        let root = std::env::temp_dir().join(format!("synthera-stream-test-{}",std::process::id()));
        fs::create_dir(&root)?;
        let result = (|| -> Result<()> {
            let file = root.join("train.txt");
            fs::write(&file,b"abcdwxyz")?;
            let cfg = Config { groups: 1, active: 1, width: 4, chunk: 2, seed: 73 };
            let mut model = Model::new(cfg)?;
            let mut lanes = stream_lanes(&model,&file,8,2,2)?;
            let mut starts = Vec::new();
            let first = carried_window(&model,&mut lanes,2,&mut starts)?;
            assert_eq!(starts,vec![0,2]);
            assert_eq!(first.iter().map(|t|t.target).collect::<Vec<_>>().as_slice(),b"abwx");
            let mut work = Workspace::default();
            work.independent_sequences = true;
            work.sequence_starts = starts.clone();
            update_objective::<true,{usize::MAX}>(&mut model,&first,0.04,None,&mut work).unwrap();
            recycle_carried(&mut lanes,first);
            let second = carried_window(&model,&mut lanes,2,&mut starts)?;
            assert_eq!(starts,vec![0,2]);
            assert_eq!(second.iter().map(|t|t.target).collect::<Vec<_>>().as_slice(),b"cdyz");
            assert_eq!(second[0].input,b'b' as u16);
            assert_eq!(second[2].input,b'x' as u16);
            let mut separate = (model.clone(),model.clone());
            let (mut a,mut b) = (model.clone(),model.clone());
            let l=update(&mut separate.0,&second[..2],0.04).unwrap();
            let r=update(&mut separate.1,&second[2..],0.04).unwrap();
            work.sequence_starts = starts;
            let n=update_objective::<true,{usize::MAX}>(&mut a,&second,0.04,None,&mut work).unwrap();
            assert!(l<=1.0 && r<=1.0 && n<=1.0);
            for ((x,y),z) in a.groups[0].arrays().into_iter().zip(separate.0.groups[0].arrays()).zip(separate.1.groups[0].arrays()) {
                assert!(x.iter().zip(y).zip(z).all(|((&u,&v),&w)| (u-0.5*(v+w)).abs()<2e-6));
            }
            let mut updates=0;
            let fitted=train_observed_batch_options(&mut b,&file,1,0.04,
                Learning { credit: 2, auxiliary: 0.0, momentum: false },false,TrainingBackend::Cpu,
                BatchOptions { sequences: 2, context: SequenceContext::Carry, ..BatchOptions::default() },
                |_,e| { if let TrainingEvent::EpochCompleted(s)=e { updates=s.optimizer_steps; } Ok(()) })?;
            assert_eq!(fitted.bytes,8);
            assert_eq!(updates,2);
            Ok(())
        })();
        fs::remove_dir_all(root)?;
        result
    }
}

#[cfg(test)]
mod momentum_scale_tests {
    use super::*;
    #[test]
    fn byte_decay_matches_reference_horizon() -> Result<()> {
        let mut options = BatchOptions::default();
        assert_eq!(options.resolve_momentum(512)?, 0.9);
        options.momentum_scale = MomentumScale::Bytes;
        assert!((options.resolve_momentum(512)? - 0.6561).abs() < 1e-6);
        assert!((options.resolve_momentum(32)?.powi(4)-0.9).abs()<1e-6);
        options.momentum_beta=1.0;
        assert!(options.resolve_momentum(128).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod rate_schedule_tests {
    use super::*;
    #[test]
    fn warmup_and_decay_positions() {
        let s=RateSchedule{warmup_bytes:100,decay_bytes:1000,floor:0.1,adaptive:true,initial_multiplier:1.0};
        assert!((s.factor(0)-0.1).abs()<1e-6);
        assert!((s.factor(100)-1.0).abs()<1e-6);
        assert!((s.factor(600)-0.55).abs()<1e-6);
        assert!((s.factor(2000)-0.1).abs()<1e-6);
        let mut controller=RateController::new(s,600);
        controller.reduce("test");
        assert_eq!(controller.multiplier,0.5);
        for _ in 0..10 {controller.reduce("test");}
        assert_eq!(controller.multiplier,0.1);
    }
}

#[cfg(test)]
mod scaling_tests {
    use super::*;
    #[test]
    fn compact_banked_sgd_matches_dense_gradient() -> Result<()> {
        let mut a=Model::new(Config{groups:129,active:1,width:8,chunk:8,seed:73})?;
        a.enable_pathways("electric,banked")?;
        let mut b=a.clone();
        let traces=independent_window(&a,b"the cat sat on the mat",128)?;
        let mut compact=Workspace::default();compact.sparse_router=true;
        let dense=update(&mut a,&traces,0.04).unwrap();
        let sparse=update_objective::<true,{usize::MAX}>(&mut b,&traces,0.04,None,&mut compact).unwrap();
        assert!((dense-sparse).abs()<1e-10);
        assert_eq!(a.router,b.router);
        assert_eq!(a.bias,b.bias);
        for (x,y) in a.groups.iter().zip(&b.groups) {assert_eq!(x.arrays(),y.arrays());}
        Ok(())
    }
    #[test]
    fn banked_checkpoint_trains_and_loads_lazily() -> Result<()> {
        let dir=std::env::temp_dir().join(format!("synthera-banked-scale-{}",std::process::id()));
        fs::create_dir(&dir)?;
        let result=(||->Result<()>{
            let input=dir.join("train.txt");fs::write(&input,b"the cat sat on the mat")?;
            let mut model=Model::new(Config{groups:300,active:1,width:8,chunk:4,seed:73})?;
            model.enable_pathways("electric,banked")?;
            model.set_routing_interval(1)?;
            train_observed_sparse_momentum(&mut model,&input,1,0.04,
                Learning{credit:8,auxiliary:0.0,momentum:true},|_,_|Ok(()))?;
            let checkpoint=dir.join("model.synthera");model.save(&checkpoint)?;
            let mut lazy=LazyModel::load(&checkpoint,4)?;
            let(mut a,mut b)=(model.session(),lazy.session());
            let mut byte=START;
            for &next in b"the mat" {
                assert_eq!(model.predict(&mut a,byte),lazy.predict(&mut b,byte)?);
                assert!(lazy.resident_groups()<=4);
                byte=u16::from(next);
            }
            assert_eq!(lazy.trained_bytes,22);
            Ok(())
        })();
        fs::remove_dir_all(dir)?;result
    }
    #[cfg(windows)]
    #[test]
    #[ignore="requires a physical Direct3D 11 GPU"]
    fn resident_gpu_heads_match_uncached_updates() -> Result<()> {
        let mut a=Model::new(Config{groups:4,active:1,width:13,chunk:8,seed:73})?;
        a.enable_pathways("electric")?;a.set_routing_interval(1)?;
        let mut b=a.clone();
        let mut normal=HeadBackend::new(TrainingBackend::Gpu,true,RateSchedule::default(),0)?;
        let mut cached=HeadBackend::new(TrainingBackend::Gpu,true,RateSchedule::default(),0)?;
        cached.kernel.as_mut().unwrap().enable_resident(4,13)?;
        let make_work=|m:&Model| {
            let mut w=Workspace::default();w.sparse_momentum=true;
            w.group_velocity.resize_with(m.config.groups,||None);
            w.velocity.resize(m.parameter_count()-m.config.groups*Group::floats(m.config.width),0.0);w
        };
        let (mut wa,mut wb)=(make_work(&a),make_work(&b));
        for _ in 0..35 {
            let ta=independent_window(&a,b"the cat and the dog",128)?;
            let tb=independent_window(&b,b"the cat and the dog",128)?;
            normal.update(&mut a,&ta,0.04,None,&mut wa)?;
            cached.update(&mut b,&tb,0.04,None,&mut wb)?;
            for (x,y) in a.groups.iter().zip(&b.groups) {
                for (u,v) in x.arrays().into_iter().zip(y.arrays()) {
                    assert!(u.iter().zip(v).all(|(x,y)|(x-y).abs()<5e-5));
                }
            }
            assert!(a.router.iter().zip(&b.router).all(|(x,y)|(x-y).abs()<5e-5));
        }
        Ok(())
    }
}

#[cfg(test)]
mod hierarchy_training_tests {
    use super::*;
    #[test]
    fn hierarchy_learns_through_group_switches()->Result<()>{
        let mut model=Model::new(Config{groups:129,active:1,width:8,chunk:1,seed:73})?;
        model.enable_pathways("electric,banked,hierarchy")?;
        let before=model.fabric.weights.clone();
        let mut session=model.session();let mut input=START;
        let mut work=Workspace::default();work.sparse_router=true;
        for _ in 0..3 {
            let mut traces=Vec::new();
            for &byte in b"a branch and a leaf" {
                let trace=model.trace(&mut session,input,byte);
                session.observe(&trace.probabilities,byte);input=u16::from(byte);traces.push(trace);
            }
            assert!(update_objective::<true,{usize::MAX}>(&mut model,&traces,0.1,None,&mut work).unwrap().is_finite());
        }
        assert_ne!(before,model.fabric.weights);
        assert!(model.fabric.weights.iter().all(|v|v.is_finite()));
        // Encoder parameters should receive gradients after the neutral decoder learns.
        assert_ne!(before[..257*32],model.fabric.weights[..257*32]);
        Ok(())
    }
}

#[cfg(test)]
mod chunk_training_tests {
    use super::*;
    #[test]
    fn chunk_weights_train_across_banks()->Result<()>{
        let mut model=Model::new(Config{groups:129,active:1,width:8,chunk:1,seed:73})?;
        model.enable_pathways("electric,banked,chunk")?;
        let before=model.fabric.weights.clone();
        let mut session=model.session();let mut input=START;
        let mut work=Workspace::default();work.sparse_router=true;
        for _ in 0..3 {
            let mut traces=Vec::new();
            for &byte in b"a branch and a leaf beside the river" {
                let trace=model.trace(&mut session,input,byte);
                session.observe(&trace.probabilities,byte);input=u16::from(byte);traces.push(trace);
            }
            assert!(update_objective::<true,{usize::MAX}>(&mut model,&traces,0.1,None,&mut work).unwrap().is_finite());
        }
        assert_ne!(before,model.fabric.weights);
        assert_ne!(before[..257*32],model.fabric.weights[..257*32]);
        assert!(model.fabric.weights.iter().all(|v|v.is_finite()));
        Ok(())
    }
}

#[cfg(all(test,windows))]
#[test]
#[ignore="requires a physical Direct3D 11 GPU"]
fn hybrid_gpu_and_cpu_updates_agree()->Result<()>{
    let mut cpu=Model::new(Config{groups:300,active:1,width:8,chunk:1,seed:73})?;
    cpu.enable_pathways("electric,banked,chunk-integrated")?;
    let mut gpu=cpu.clone();
    let mut backend=HeadBackend::new(TrainingBackend::Gpu,true,RateSchedule::default(),0)?;
    backend.kernel.as_mut().unwrap().enable_resident(300,8)?;
    let work=|m:&Model|{
        let mut w=Workspace::default();w.sparse_momentum=true;w.sparse_router=true;
        w.group_velocity.resize_with(m.config.groups,||None);
        w.velocity.resize(m.parameter_count()-m.config.groups*Group::floats(m.config.width)-m.router.len(),0.);
        w
    };
    let(mut a,mut b)=(work(&cpu),work(&gpu));
    let traces=|m:&Model,round:usize|{
        let mut s=m.session();let mut input=START;let mut v=Vec::new();
        // Alternate which head is GPU eligible; verify invalidated mirrors
        // get refreshed when a previously cold head becomes hot.
        for (g,n) in [(0,if round%2==0{8}else{2}),(1,if round%2==0{2}else{8}),(2,1)]{
            for i in 0..n {
                let byte=b'a'+i as u8;let t=m.trace_on_group(&mut s,input,byte,g);
                s.observe(&t.probabilities,byte);v.push(t);input=u16::from(byte);
            }
        }
        v
    };
    for round in 0..6 {
        let x=traces(&cpu,round);let y=traces(&gpu,round);
        update_objective::<true,{usize::MAX}>(&mut cpu,&x,0.04,None,&mut a).unwrap();
        backend.update(&mut gpu,&y,0.04,None,&mut b)?;
        for (u,v) in cpu.groups.iter().zip(&gpu.groups){
            for (x,y) in u.arrays().into_iter().zip(v.arrays()){
                assert!(x.iter().zip(y).all(|(a,b)|(a-b).abs()<3e-5));
            }
        }
        assert!(cpu.fabric.weights.iter().zip(&gpu.fabric.weights).all(|(a,b)|(a-b).abs()<3e-5));
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn stable_wide_weights_receive_finite_gradients()->Result<()>{
    for spec in ["electric,banked,chunk-stable","electric,banked,chunk-wide"]{
        let mut model=Model::new(Config{groups:129,active:1,width:8,chunk:1,seed:73})?;
        model.enable_pathways(spec)?;
        let before=model.fabric.weights.clone();
        let mut work=Workspace::default();work.sparse_router=true;
        for _ in 0..3 {
            let traces=independent_window(&model,b"a branch and a leaf beside the river",128)?;
            let norm=update_objective::<true,{usize::MAX}>(&mut model,&traces,0.1,None,&mut work).unwrap();
            assert!(norm.is_finite());
        }
        assert_ne!(before,model.fabric.weights);
        assert!(model.fabric.weights.iter().all(|x|x.is_finite()));
        if spec.ends_with("wide"){
            let at=crate::model::chunk::wide_offset(8,3);
            assert_ne!(before[at..],model.fabric.weights[at..]);
        }
    }
    Ok(())
}

#[cfg(all(test,windows))]
#[test]
#[ignore="requires a physical Direct3D 11 GPU"]
fn packed_resident_updates_track_fp32()->Result<()>{
    for width in [13,14,128] {
    let mut a=Model::new(Config{groups:4,active:1,width,chunk:8,seed:73})?;
    a.enable_pathways("electric")?;
    let mut b=a.clone();
    let mut exact=HeadBackend::new(TrainingBackend::Gpu,true,RateSchedule::default(),0)?;
    let mut packed=HeadBackend::new(TrainingBackend::Gpu,true,RateSchedule::default(),0)?;
    exact.kernel.as_mut().unwrap().enable_resident(4,width)?;
    packed.kernel.as_mut().unwrap().enable_resident(4,width)?;
    packed.kernel.as_mut().unwrap().enable_packed()?;
    let make=|m:&Model|{
        let mut w=Workspace::default();w.sparse_momentum=true;
        w.group_velocity.resize_with(m.config.groups,||None);
        w.velocity.resize(m.parameter_count()-m.config.groups*Group::floats(m.config.width),0.);w
    };
    let(mut wa,mut wb)=(make(&a),make(&b));
    for _ in 0..8{
        let ta=independent_window(&a,b"the cat and the dog and the cat and the dog",128)?;
        let tb=independent_window(&b,b"the cat and the dog and the cat and the dog",128)?;
        exact.update(&mut a,&ta,0.04,None,&mut wa)?;
        packed.update(&mut b,&tb,0.04,None,&mut wb)?;
    }
    for (u,v) in a.groups.iter().zip(&b.groups){
        for (x,y) in u.arrays().into_iter().zip(v.arrays()){
            assert!(x.iter().zip(y).all(|(a,b)|(a-b).abs()<0.001));
        }
    }
    }
    Ok(())
}

#[cfg(all(test,windows))]
#[test]
#[ignore="requires a physical Direct3D 11 GPU"]
fn resident_forward_matches_carried_cpu()->Result<()>{
    let mut kernel=gpu_head::Kernel::new()?;
    for (groups,width) in [(7,13),(129,32),(256,128)]{
        let mut cpu=Model::new(Config{groups,active:1,width,chunk:16,seed:199})?;
        cpu.enable_pathways("electric,banked")?;
        cpu.set_routing_interval(1)?;
        let mut gpu=cpu.clone();
        let mut forward=gpu_head::Forward::new(&mut kernel,&gpu,2,24)?;
        let mut lanes=[cpu.session(),cpu.session()];
        let mut inputs=[START;2];
        let mut a=Workspace{independent_sequences:true,sparse_router:true,..Workspace::default()};
        let mut b=Workspace{independent_sequences:true,sparse_router:true,..Workspace::default()};
        let mut max=0f32;
        for round in 0..4{
            let text:[&[u8];2]=if round==3{[b"hi",b"f"]}else{[b"Once there was a blue ox",b"The box is still yellow."]};
            let mut expected=Vec::new();
            a.sequence_starts.clear();
            for (i,bytes) in text.iter().enumerate(){
                a.sequence_starts.push(expected.len());
                for &target in *bytes {
                    let t=cpu.trace(&mut lanes[i],inputs[i],target);
                    lanes[i].observe(&t.probabilities,target);
                    inputs[i]=target.into();
                    expected.push(t);
                }
            }
            let actual=forward.window(&mut kernel,&gpu,&text,&mut b.sequence_starts)?;
            assert_eq!(a.sequence_starts,b.sequence_starts);
            assert_eq!(actual.len(),expected.len());
            for (i,(x,y)) in expected.iter().zip(&actual).enumerate(){
                assert_eq!((x.input,x.target,x.cells[0].index),(y.input,y.target,y.cells[0].index),"groups={groups}, round={round}, byte={i}");
                for (p,q) in x.probabilities.iter().zip(&y.probabilities){
                    max=max.max((p-q).abs());
                }
                for (p,q) in x.cells[0].new_v.iter().zip(&y.cells[0].new_v){
                    assert!((p-q).abs()<0.0001,"{p} vs {q}");
                }
            }
            update_objective::<true,{usize::MAX}>(&mut cpu,&expected,0.1,None,&mut a).unwrap();
            update_objective::<true,{usize::MAX}>(&mut gpu,&actual,0.1,None,&mut b).unwrap();
        }
        eprintln!("resident forward groups={groups} width={width} max_probability_error={max}");
        assert!(max<1e-5);
        for (a,b) in cpu.groups.iter().zip(&gpu.groups) {
            for (x,y) in a.arrays().into_iter().zip(b.arrays()) {
                assert!(x.iter().zip(y).all(|(p,q)|(p-q).abs()<0.0001));
            }
        }
    }
    Ok(())
}

#[cfg(all(test,windows))]
#[test]
#[ignore="requires a physical Direct3D 11 GPU"]
fn resident_forward_reads_replayed_heads()->Result<()>{
    let mut model=Model::new(Config{groups:8,active:1,width:32,chunk:1,seed:101})?;
    model.enable_pathways("electric,banked")?;
    let mut backend=HeadBackend::new(TrainingBackend::Gpu,true,RateSchedule::default(),0)?;
    let kernel=backend.kernel.as_mut().unwrap();
    kernel.enable_resident(8,32)?;
    kernel.enable_packed()?;
    let mut forward=gpu_head::Forward::new(kernel,&model,1,32)?;
    let mut work=Workspace{sparse_router:true,sparse_momentum:true,..Workspace::default()};
    work.rates.head=0.4;
    work.group_velocity.resize_with(8,||None);
    work.velocity.resize(VOCAB,0.);
    let mut cpu=model.session();
    let mut input=START;
    for bytes in [b"blue blue blue".as_slice(),b"the bright sky",b"blue sky",b"bright blue sky"] {
        let traces=forward.window(backend.kernel.as_mut().unwrap(),&model,&[bytes],&mut Vec::new())?;
        for t in &traces {
            let p=model.predict(&mut cpu,input);
            assert_eq!(cpu.active_groups(),&[t.cells[0].index]);
            assert!(p.iter().zip(t.probabilities).all(|(x,y)|(x-y).abs()<1e-5));
            cpu.observe(&p,t.target);
            input=t.target.into();
        }
        backend.update(&mut model,&traces,0.2,None,&mut work)?;
    }
    Ok(())
}
