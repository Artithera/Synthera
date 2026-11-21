# Synthera engineering contract

Synthera is **one general purpose trainable sequence model architecture**, SESF. Do not recreate narrow symbolic assistants, rule engines, agent applications, knowledge graphs, desktop UIs or hardcoded domain modules in the backbone.

Maintain the following invariants:
- Rust core; CPU first, no mandatory paid services, no pretrained weights.
- Actual sparse dispatch: inactive groups must skip their expensive forward and backward parameter operations.
- Trainable electrical/chemical/proteinlike state updates and explicit causal next-byte targets.
- Reusable portable `.synthera` files, independently loadable for training and lazy inference.
- Bounded recurrent inference memory; measured resident memory, not a claimed theoretical benefit.
- No overwrite of model checkpoints; format versioning, checksum and validation.
- Clean held-out evaluation, seeded ablations, model capacity and throughput reporting.
- Strict separation between implemented features, research proposals and empirical claims.

On architecture changes, update docs and tests. Prefer end-to-end tests that initialize, train, checkpoint, load, evaluate and resume. Regression CI should compile and run tests on Linux and Windows. Finish all intended edits and commits before opening a PR or deliberately rerunning checks. Keep PRs focused and avoid generated model/data binaries and obsolete app code.

Keep downloaded dataset content, caches and manifests out of Git. Keep reproducible source URLs, licenses, split integrity and checksums documented in `data/README.md`. Never train on validation or test splits.
