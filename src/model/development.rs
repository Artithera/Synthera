//! Training exposure unlocks whole existing banks. Group indices and the
//! number of groups evaluated per byte remain unchanged after warmup.
use super::{fabric::Fabric, Config, Model};
use crate::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Development {
    pub initial_banks: usize,
    /// Zero holds the initial population fixed for a control experiment.
    pub grow_bytes: u64,
    /// Before this threshold only the shared chunk pathway and bias train.
    pub shared_bytes: u64,
}

impl Development {
    fn banks(self, total: usize, bytes: u64) -> usize {
        if bytes < self.shared_bytes {
            return 0;
        }
        let doublings = (bytes - self.shared_bytes)
            .checked_div(self.grow_bytes)
            .unwrap_or(0);
        self.initial_banks
            .saturating_mul(1usize << doublings.min(usize::BITS as u64 - 1))
            .min(total)
    }
}

impl Fabric {
    pub(crate) fn configure(&mut self, cfg: &Config, spec: Development, bytes: u64) -> Result<()> {
        if !self.banked()
            || spec.initial_banks == 0
            || spec.initial_banks > cfg.groups.div_ceil(64)
            || (spec.shared_bytes > 0 && self.chunk_mode().is_none())
        {
            return Err("development requires valid initial banks and a chunk encoder for shared pretraining".into());
        }
        self.development = Some(spec);
        self.live_banks = Some(spec.banks(cfg.groups.div_ceil(64), bytes));
        Ok(())
    }
}
impl Model {
    pub fn development(&self) -> Option<Development> {
        self.fabric.development
    }
    pub fn eligible_banks(&self) -> usize {
        self.fabric
            .live_banks
            .unwrap_or(self.config.groups.div_ceil(64))
    }
    pub fn enable_development(&mut self, spec: Development) -> Result<()> {
        if self.development() == Some(spec) {
            return Ok(());
        }
        if self.trained_bytes != 0 || self.development().is_some() || self.has_memory() {
            return Err("start development on a fresh banked model without retrieval".into());
        }
        self.fabric.configure(&self.config, spec, 0)
    }
    pub(crate) fn advance_development(&mut self) {
        if let Some(spec) = self.fabric.development {
            self.fabric.live_banks =
                Some(spec.banks(self.config.groups.div_ceil(64), self.trained_bytes));
        }
    }
}
