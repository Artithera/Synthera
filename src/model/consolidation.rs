//! A local cascade inside each SESF neuron. No lookup table or segmentation.
//! The same composition rule processes every input and every active group.
//! Slow traces are bounded, and a learned bilinear term makes order matter.
use super::sigmoid;

pub(crate) const INITIAL: [f32; 10] = [0.3, 0.5, 0.4, 0.6, -0.2, 0.6, 0.4, 0.6, 1.0, 1.0];
pub(crate) const SCALE: f32 = 16.;

#[derive(Clone, Copy)]
pub(crate) struct Stage {
    pub next: f32,
    pub retain: f32,
    candidate: f32,
}

impl Stage {
    pub fn write(x: f32, old: f32, context: f32, decay: f32, novelty: f32, w: &[f32]) -> Self {
        let u = SCALE * x;
        let retain = sigmoid(decay - w[0] * u - w[1] * u * (SCALE * old) - novelty);
        Self::apply(x, old, context, retain, w)
    }
    pub fn apply(x: f32, old: f32, context: f32, retain: f32, w: &[f32]) -> Self {
        let candidate = (SCALE * (x + w[2] * context + w[3] * SCALE * x * old)).tanh() / SCALE;
        Self {
            next: retain * old + (1. - retain) * candidate,
            retain,
            candidate,
        }
    }
    // Reverse a write into its incoming activity, old trace, relay and decay.
    pub fn reverse(
        self,
        d: f32,
        x: f32,
        old: f32,
        context: f32,
        w: &[f32],
        grad: &mut [f32],
    ) -> [f32; 4] {
        let gate = d * (old - self.candidate) * self.retain * (1. - self.retain);
        let drive = d * (1. - self.retain) * (1. - (SCALE * self.candidate).powi(2));
        grad[0] -= gate * SCALE * x;
        grad[1] -= gate * SCALE * SCALE * x * old;
        grad[2] += drive * context;
        grad[3] += drive * SCALE * x * old;
        let product = drive * w[3] * SCALE - gate * w[1] * SCALE * SCALE;
        [
            drive - gate * w[0] * SCALE + product * old,
            d * self.retain + product * x,
            drive * w[2],
            gate,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gated_composition_has_correct_gradient() {
        let inputs = [0.032, -0.013, 0.023, 1.35, 0.3, 0.5, 0.4, 0.6];
        let eval = |z: &[f32; 8]| Stage::write(z[0], z[1], z[2], z[3], 0.2, &z[4..]);
        let mut grad = [0.; 4];
        let dx =
            eval(&inputs).reverse(1., inputs[0], inputs[1], inputs[2], &inputs[4..], &mut grad);
        for (j, d) in dx.into_iter().chain(grad).enumerate() {
            let mut x = inputs;
            x[j] += 0.0001;
            let plus = eval(&x).next;
            x[j] -= 0.0002;
            let diff = (plus - eval(&x).next) / 0.0002;
            assert!((d - diff).abs() < 0.0001, "{j}: {d} vs {diff}");
        }
    }
}
