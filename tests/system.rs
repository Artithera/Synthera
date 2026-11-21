use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use synthera::{
    bench,
    engine::{Engine, DEMO},
    memory::Memory,
    program::{parse_examples, parse_list, solve, Mode, Policy, Recipe},
    world,
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "synthera-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn db(&self) -> PathBuf {
        self.0.join("memory.sqlite")
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn ram() -> Engine {
    Engine::open(Path::new(":memory:")).unwrap()
}

#[test]
fn installed_sqlite_addresses_target_capacity_and_modes_are_persistent() {
    let tmp = Scratch::new();
    let e = Engine::open(&tmp.db()).unwrap();
    assert!(e.memory.max_bytes().unwrap() >= 100_000_000_000);
    assert!(e.ask("Search mode imaginary").is_err());
    e.ask("Search mode adaptive").unwrap();
    drop(e);
    let e = Engine::open(&tmp.db()).unwrap();
    assert_eq!(
        e.memory.state("search-mode").unwrap().as_deref(),
        Some("adaptive")
    );
    e.ask(DEMO).unwrap();
    assert!(e
        .ask("Run it on [2, -1]")
        .unwrap()
        .text
        .starts_with("[-2, 4]"));
}

#[test]
fn corrected_facts_survive_reopen_and_replace_old_postings() {
    let tmp = Scratch::new();
    {
        let e = Engine::open(&tmp.db()).unwrap();
        e.ask("Remember the launch day = Thursday").unwrap();
        e.ask("Remember launch day = Friday").unwrap();
    }
    let e = Engine::open(&tmp.db()).unwrap();
    assert!(e
        .ask("What is the launch day?")
        .unwrap()
        .text
        .contains("Friday"));
    assert!(e.memory.search("Thursday", 4).unwrap().is_empty());
    let r = e.memory.get("fact", "launch day").unwrap().unwrap();
    assert_eq!(r.revision, 2);
    assert_eq!(e.memory.history(5).unwrap().len(), 3);
}
#[test]
fn learned_program_phrase_and_controller_checkpoint_survive() {
    let tmp = Scratch::new();
    {
        let e = Engine::open(&tmp.db()).unwrap();
        e.ask(DEMO).unwrap();
        e.ask("Phrase arrange these values = ordered doubles")
            .unwrap();
    }
    let e = Engine::open(&tmp.db()).unwrap();
    for q in ["Run it on [6,-2,3]", "Could you arrange my values [6,-2,3]"] {
        assert!(e.ask(q).unwrap().text.starts_with("[-4, 6, 12]"));
    }
    assert!(e
        .ask("compress text [1,2]")
        .unwrap()
        .text
        .contains("couldn't resolve"));
    assert!(e.memory.state("policy-v1").unwrap().is_some());
    assert!(e
        .ask("show rust for it")
        .unwrap()
        .text
        .contains("checked_mul"));
}
#[test]
fn multihop_correction_cycles_and_open_world() {
    let e = ram();
    for q in [
        "The dial is in the box.",
        "The box is in the vault.",
        "The vault is in the tower.",
    ] {
        e.ask(q).unwrap();
    }
    assert!(e
        .ask("Is the dial inside the tower?")
        .unwrap()
        .text
        .starts_with("Yes."));
    e.ask("The box is in the dial.").unwrap();
    assert!(e.ask("Where is it?").unwrap().text.contains("cycle"));
    assert!(e
        .ask("Is the dial in the moon?")
        .unwrap()
        .text
        .contains("no established path"));
}
#[test]
fn adaptive_world_predicts_plans_revises_and_persists() {
    let tmp = Scratch::new();
    let e = Engine::open(&tmp.db()).unwrap();
    for _ in 0..12 {
        e.ask("Observe atrium | east | gallery").unwrap();
    }
    e.ask("Observe gallery | north | studio").unwrap();
    assert!(e
        .ask("How do I get from atrium to studio?")
        .unwrap()
        .text
        .contains("2 actions"));
    for _ in 0..6 {
        e.ask("Observe atrium | east | kitchen").unwrap();
    }
    drop(e);
    let e = Engine::open(&tmp.db()).unwrap();
    assert!(e
        .ask("Predict east from atrium")
        .unwrap()
        .text
        .starts_with("I predict kitchen"));
    assert!(e
        .ask("Plan from atrium to studio")
        .unwrap()
        .text
        .contains("no learned route"));
}
#[test]
fn integer_precedence_checked_and_invalid_prompts_leave_no_turn() {
    let e = ram();
    assert_eq!(e.ask("Calculate -(4 + 2) * (17 % 5)").unwrap().text, "-12");
    for q in [
        "Calculate 10 / 0",
        "Calculate 9223372036854775807+1",
        "Calculate 1 OR 1",
        "Learn x: [1] -> [2]; [1] -> [0]",
        "Remember null = x\0y",
    ] {
        assert!(e.ask(q).is_err(), "{q}");
    }
    assert_eq!(e.memory.history(10).unwrap().len(), 1);
}
#[test]
fn forward_and_backward_search_charge_budget_and_fit_all_demonstrations() {
    let examples = parse_examples("[4,3,2] -> [4,8]; [7,8,2] -> [4,16]; [3,2,4] -> [8,4]").unwrap();
    for mode in [
        Mode::Blind,
        Mode::Residual,
        Mode::Plastic,
        Mode::Counterflow,
    ] {
        for budget in [0, 1, 12, 16, 480, 960] {
            let s = solve(&examples, &Policy::default(), mode, budget);
            assert!(s.probes <= budget);
            assert!(s.steps <= budget * examples.len());
            if let Some(p) = s.recipe {
                for (x, y) in &examples {
                    assert_eq!(p.run(x).unwrap(), *y);
                }
            }
        }
    }
    assert!(solve(&examples, &Policy::default(), Mode::Counterflow, 960)
        .recipe
        .is_some());
    assert!(parse_list("[999999999999999]").is_err());
    assert!(Recipe::parse("double").unwrap().run(&[i32::MAX]).is_none());
}
#[test]
fn imports_are_idempotent_and_each_failed_batch_rolls_back() {
    let tmp = Scratch::new();
    let m = Memory::open(&tmp.db()).unwrap();
    let path = tmp.0.join("notes.txt");
    let mut s = String::new();
    for i in 0..135 {
        s.push_str(&format!("key {i}\tanswer {i}\n"));
    }
    std::fs::write(&path, &s).unwrap();
    assert_eq!(m.import(&path).unwrap(), 135);
    m.import(&path).unwrap();
    assert_eq!(m.count().unwrap(), 135);
    assert_eq!(m.get("fact", "key 127").unwrap().unwrap().revision, 1);
    std::fs::write(&path, "new key\tnew answer\nbad\t\n\tvalue").unwrap();
    assert!(m.import(&path).is_err());
    assert_eq!(m.count().unwrap(), 135);
    let p = m.page(i64::MAX, 12).unwrap();
    let p2 = m.page(p.last().unwrap().id, 12).unwrap();
    assert!(p.last().unwrap().id > p2[0].id);
}
#[test]
fn imported_notes_keep_distinct_file_paths() {
    let tmp = Scratch::new();
    let m = Memory::open(&tmp.db()).unwrap();
    for (file, body) in [("log-a.txt", "amber"), ("log.a.txt", "ochre")] {
        let path = tmp.0.join(file);
        std::fs::write(&path, body).unwrap();
        m.import(&path).unwrap();
    }
    assert_eq!(m.count().unwrap(), 2);
    assert_eq!(m.search("amber", 1).unwrap()[0].value, "amber");
}
#[test]
fn parallel_writers_preserve_revisions_and_count() {
    let tmp = Scratch::new();
    let db = tmp.db();
    drop(Memory::open(&db).unwrap());
    std::thread::scope(|scope| {
        for id in 0..4 {
            let p = &db;
            scope.spawn(move || {
                let m = Memory::open(p).unwrap();
                for i in 0..10 {
                    m.put("fact", "shared", &format!("{id} {i}")).unwrap();
                }
            });
        }
    });
    let m = Memory::open(&db).unwrap();
    assert_eq!(m.count().unwrap(), 1);
    assert_eq!(m.get("fact", "shared").unwrap().unwrap().revision, 40);
}
#[test]
fn benchmarks_repeat_scores_and_work_counts() {
    let a = bench::run(11, 12, 240).unwrap();
    let b = bench::run(11, 12, 240).unwrap();
    for (x, y) in a.rows.iter().zip(&b.rows) {
        assert_eq!(
            (x.exact, x.fit, x.steps, x.probes),
            (y.exact, y.fit, y.steps, y.probes)
        );
        assert!(x.probes <= 12 * 240);
    }
    let d = world::drift(77, 3200).unwrap();
    assert_eq!(d.csv(), world::drift(77, 3200).unwrap().csv());
    assert!(d.changes > 0);
    assert!(d.early < 3200);
}
#[test]
fn generated_rust_compiles_and_matches_interpreter() {
    let tmp = Scratch::new();
    let r = Recipe::parse("unique | absolute | even | double | rotate | drop-last").unwrap();
    let file = tmp.0.join("check.rs");
    let exe = tmp.0.join(format!("check{}", std::env::consts::EXE_SUFFIX));
    let mut source = r.rust();
    source.push_str("\nfn main() {\n");
    for input in [
        vec![],
        vec![1, -2, -2, 4, 6],
        vec![i32::MIN],
        vec![i32::MAX - 1],
    ] {
        let expected = r
            .run(&input)
            .map_or("None".into(), |v| format!("Some(vec!{v:?})"));
        source.push_str(&format!("assert_eq!(transform(&{input:?}), {expected});\n"));
    }
    source.push_str("}\n");
    std::fs::write(&file, source).unwrap();
    let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    assert!(std::process::Command::new(compiler)
        .arg(file)
        .arg("-o")
        .arg(&exe)
        .status()
        .unwrap()
        .success());
    assert!(std::process::Command::new(exe).status().unwrap().success());
}
