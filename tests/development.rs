use std::fs;
use synthera::model::{Config, Development, LazyModel, Model, START};
use synthera::train::{
    train_observed_batch_options, BatchOptions, ComponentRates, Learning, TrainingBackend,
};
use synthera::Result;

#[test]
fn curriculum_is_checkpointed_and_only_exposed_banks_route() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "sesf-development-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&root)?;
    let t = root.join("train.txt");
    fs::write(&t, b"Some birds take flight. ")?;
    let mut model = Model::new(Config {
        groups: 129,
        width: 8,
        active: 1,
        chunk: 8,
        seed: 199,
    })?;
    model.enable_pathways("electric,banked,chunk-stable")?;
    model.set_routing_interval(1)?;
    let plan = Development {
        initial_banks: 1,
        grow_bytes: 24,
        shared_bytes: 48,
    };
    assert!(model
        .enable_development(Development {
            initial_banks: 4,
            ..plan
        })
        .is_err());
    model.enable_development(plan)?;
    let train = |m: &mut Model, n| {
        train_observed_batch_options(
            m,
            &t,
            n,
            0.08,
            Learning {
                credit: 8,
                momentum: true,
                auxiliary: 0.,
            },
            true,
            TrainingBackend::Cpu,
            BatchOptions {
                balance_slow: true,
                ..BatchOptions::default()
            },
            |_, _| Ok(()),
        )
    };
    let mut control = model.clone();
    train(&mut control, 4)?;
    let mut initial = model.session();
    let before = model.predict(&mut initial, START);
    train(&mut model, 1)?;
    assert_eq!(model.eligible_banks(), 0);
    assert_ne!(model.predict(&mut initial, START), before);
    assert!(initial.active_groups().is_empty());
    for (i, live) in [0, 1, 2, 3].into_iter().enumerate() {
        if i > 0 {
            train(&mut model, 1)?;
        }
        let path = root.join(format!("phase{i}.synthera"));
        model.save(&path)?;
        model = Model::load(&path)?;
        assert_eq!(model.eligible_banks(), live);
        assert_eq!(model.development(), Some(plan));
        let mut lazy = LazyModel::load_for_inference(&path, None)?;
        assert_eq!(lazy.checkpoint_version(), 7);
        let (mut s, mut l) = (model.session(), lazy.session());
        let mut groups = std::collections::HashSet::new();
        for byte in 0..64 {
            assert_eq!(model.predict(&mut s, byte), lazy.predict(&mut l, byte)?);
            for &g in s.active_groups() {
                let bank = g / 43;
                assert!(bank < live);
                groups.insert(bank);
            }
        }
        assert_eq!(groups.len(), live);
    }
    control.save(&root.join("continuous.synthera"))?;
    assert_eq!(
        fs::read(root.join("continuous.synthera"))?,
        fs::read(root.join("phase3.synthera"))?
    );
    fs::remove_dir_all(root)?;
    Ok(())
}
#[test]
fn component_multipliers_must_be_finite_and_nonnegative() {
    for shared in [f32::NAN, f32::INFINITY, -1.0] {
        assert!(ComponentRates {
            shared,
            ..ComponentRates::default()
        }
        .validate()
        .is_err());
    }
}
