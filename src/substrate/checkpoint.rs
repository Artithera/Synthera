use super::*;
use crate::substrate::{Config as Settings, Network};
const MAGIC: &[u8; 8] = b"SYNTHR08";

impl Network {
    pub fn save(&self, path: &Path) -> Result<()> {
        let c = self.config;
        publish(path, |w| {
            w.put(MAGIC)?;
            w.u32(8)?;
            w.u64(c.seed)?;
            w.u32(c.populations as u32)?;
            w.u32(c.initial as u32)?;
            w.u64(c.growth_window)?;
            w.u32(c.retention as u32 | ((c.plasticity as u32) << 1))?;
            w.u32(self.live as u32)?;
            w.u64(self.steps)?;
            w.u64(self.stage)?;
            w.floats(&[c.latent_weight, self.reference, self.recent])?;
            w.floats(&self.weights)
        })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut r = HashedReader::new(&mut file);
        if &r.take::<8>()? != MAGIC || r.u32()? != 8 {
            return Err("expected continuous Synthera version 8".into());
        }
        let seed = r.u64()?;
        let populations = r.u32()? as usize;
        let initial = r.u32()? as usize;
        let growth_window = r.u64()?;
        let flags = r.u32()?;
        let live = r.u32()? as usize;
        let steps = r.u64()?;
        let stage = r.u64()?;
        let latent_weight = r.float()?;
        let reference = r.float()?;
        let recent = r.float()?;
        let config = Settings {
            seed,
            populations,
            initial,
            growth_window,
            latent_weight,
            retention: flags & 1 != 0,
            plasticity: flags & 2 != 0,
        };
        config.validate()?;
        if flags > 3
            || !(initial..=populations).contains(&live)
            || stage > steps
            || !(0.0..=4.001).contains(&reference)
            || !(0.0..=4.001).contains(&recent)
        {
            return Err("invalid development state".into());
        }
        let mut model = Self::new(config)?;
        if size != 80 + 4 * model.weights.len() as u64 {
            return Err("invalid substrate checkpoint length".into());
        }
        for x in &mut model.weights {
            *x = r.float()?;
            if x.abs() > 8. {
                return Err("invalid substrate weight".into());
            }
        }
        let checksum = r.checksum;
        if r.u64()? != checksum {
            return Err("substrate checksum mismatch".into());
        }
        model.live = live;
        model.steps = steps;
        model.stage = stage;
        model.reference = reference;
        model.recent = recent;
        Ok(model)
    }
}
