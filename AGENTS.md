# Repository guidance

Synthera's primary product is a **general purpose trainable recurrent foundation model**, not a symbolic assistant, rule engine, learned program library, knowledge graph QA application or desktop chat gimmick. Keep the `synthera` CLI and `synthera::model` API centered on training, evaluation, portable `.synthera` checkpoints and inference.

Research mechanisms may be inspired by electrochemical signaling, slow protein adaptation, neuromodulation, self organization and plasticity, but implement them as trainable mathematical dynamics. Avoid hardcoding concepts, domains, reasoning procedures or dataset specific behaviors into the backbone. Document which mechanisms are learned and which are manually defined hyperparameters.

Preserve saved model compatibility when feasible. If the serialization layout changes, bump its version, validate bounds, provide migration, and add resume/roundtrip tests. Do not silently overwrite model files. Keep checkpointing safe and all state required for continuation in one portable artifact.

Before declaring a feature working, execute regression tests, held out evaluation, and a small end to end train/save/load/infer/resume smoke test. State unsupported capabilities precisely. Measure speed, peak memory and quality against baselines; never imply frontier quality or novel discoveries from a toy experiment.

Prefer a focused group of commits with complete changes before starting or rerunning PR checks. Avoid adding generated binaries, trained models, datasets or machine local state to version control.
