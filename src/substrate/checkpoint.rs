use super::*;
use crate::substrate::{Architecture, Config as Settings, Fabric};
const MAGIC: &[u8; 8] = b"SYNTHR08";

impl<const W:usize> Fabric<W> {
    pub fn save(&self, path: &Path) -> Result<()> {
        let c = self.config;
        publish(path, |w| {
            let legacy=W==16 && self.architecture==Architecture::default();
            w.put(if legacy{MAGIC}else{b"SYNTHR09"})?;
            w.u32(if legacy{8}else{9})?;
            if !legacy{w.u32(W as u32)?;w.u32(self.architecture.bits())?;}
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
        let magic=r.take::<8>()?;let version=r.u32()?;
        let architecture=match (&magic,version){
            (MAGIC,8) if W==16=>Architecture::default(),
            (b"SYNTHR09",9)=>{if r.u32()? as usize!=W{return Err("substrate checkpoint width mismatch".into());}Architecture::from_bits(r.u32()?)?},
            _=>return Err("expected compatible continuous Synthera checkpoint".into()),
        };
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
        let count=Self::allocation_count(config)?;
        if size != (if version==8{80}else{88}) + 4 * count as u64 {
            return Err("invalid substrate checkpoint length".into());
        }
        let mut model = Self::allocate(config,architecture)?;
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
