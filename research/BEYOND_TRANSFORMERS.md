# Research basis: Beyond Transformers

The user supplied report, **Beyond Transformers: Reinventing the Architecture of Intelligence**, distinguishes established non Transformer architectures from speculative designs. This document records the interpretation used by Synthera; it is not a peer reviewed validation of a new model.

## Relevant precedent

- RWKV, xLSTM and RetNet show that recurrent state and efficient sequence modeling can be competitive in restricted evaluations. They support studying recurrence but do not guarantee Synthera quality.
- S4/Mamba and Hyena motivate selective, data dependent updates and subquadratic time dependence.
- Titans and differentiable memory motivate long lived, bounded capacity state, but external memory architectures are complex and not a substitute for a learned foundation model.
- Liquid networks and spiking models motivate continuous dynamics and conditional activation. Strong language modeling evidence is less mature than for SSMs.
- Predictive coding, energy based models and neural cellular automata are useful hypotheses for local learning and self organization but have limited demonstrations at frontier language scale.

## Experimental ideas

The report's Adaptive Episodic State-Space Network (AESSN) is nearest Synthera's target because it combines recurrence, conditional compute and long lived traces. Synthera does **not** implement AESSN verbatim, nor NSPIN's symbolic program interpreter or graph based QA modules. Instead, it investigates sparse populations, learned slow traces and surprise modulated plasticity as a general purpose next byte predictor.

## Important distinctions

The report includes speculative performance projections and broad complexity summaries. They are not reliable evidence that any particular design will outperform Transformers on capability per joule or bytes of RAM. All Synthera architecture improvements require external baseline comparisons, seeded ablations, held out perplexity or bits per byte, CPU/GPU performance and memory instrumentation. See [architecture](../docs/ARCHITECTURE.md).
