use crate::memory::{normalize, Memory, Record};
use crate::program::{parse_examples, parse_list, solve, Mode, Policy, Recipe, NAMES};
use crate::Result;
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

pub const DEMO: &str = "Learn ordered doubles: [3, 1, -2] -> [-4, 2, 6]; [4, 0, 2] -> [0, 4, 8]; [2, 2, -1] -> [-2, 4, 4]";
pub const HELP: &str = "Remember a fact: Remember launch day = Friday\nTeach a location: The notebook is in the drawer.\nFollow the chain: Where is the notebook?\nRecall a fact: What is launch day?\nSearch notes: Find launch\nCalculate integers: Calculate (14 + 6) * 3\nInfer a program: Learn tidy: [3,1,3] -> [1,3]; [4,2,2] -> [2,4]\nExecute it: Run tidy on [8,3,8,1]\nTranslate it: Show Rust for tidy\nCompose directly: Apply even | reverse to [1,2,3,4]\nInspect the last answer: Why?";
pub struct Reply {
    pub text: String,
    pub route: &'static str,
    pub steps: usize,
    pub micros: u128,
}
impl Reply {
    fn new(text: impl Into<String>, route: &'static str, steps: usize) -> Self {
        Self {
            text: text.into(),
            route,
            steps,
            micros: 0,
        }
    }
}
pub struct Engine {
    pub memory: Memory,
    pub budget: usize,
}
fn clean(s: &str) -> &str {
    s.trim().trim_end_matches(['.', '?', '!']).trim()
}
fn subject(s: &str) -> &str {
    let s = clean(s);
    if s.get(..4).is_some_and(|s| s.eq_ignore_ascii_case("the ")) {
        &s[4..]
    } else {
        s
    }
}
fn after<'a>(s: &'a str, p: &str) -> Option<&'a str> {
    s.get(..p.len())
        .filter(|v| v.eq_ignore_ascii_case(p))
        .map(|_| s[p.len()..].trim())
}
fn split_ci<'a>(s: &'a str, pat: &str) -> Option<(&'a str, &'a str)> {
    let i = s.to_ascii_lowercase().find(pat)?;
    Some((&s[..i], &s[i + pat.len()..]))
}
fn report(records: Vec<Record>) -> String {
    if records.is_empty() {
        return "I couldn't find a matching memory.".into();
    }
    records
        .into_iter()
        .map(|r| format!("#{}  {} — {}", r.id, r.key, r.value))
        .collect::<Vec<_>>()
        .join("\n")
}
impl Engine {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            memory: Memory::open(path)?,
            budget: crate::bench::DEFAULT_BUDGET,
        })
    }
    pub fn ask(&self, prompt: &str) -> Result<Reply> {
        let q = prompt.trim();
        if q.is_empty() || q.len() > 16_384 {
            return Err("Enter a message between 1 and 16,384 bytes.".into());
        }
        let start = Instant::now();
        // The answer, knowledge update and controller checkpoint commit together.
        self.memory.atomic(|| {
            let mut reply = self.respond(q)?;
            reply.micros = start.elapsed().as_micros();
            self.memory
                .log(q, &reply.text, reply.route, reply.micros, reply.steps)?;
            Ok(reply)
        })
    }
    fn policy(&self) -> Result<Policy> {
        match self.memory.state("policy-v1")? {
            Some(s) => Policy::decode(&s),
            None => Ok(crate::bench::trained_policy(42)),
        }
    }
    fn locate(&self, key: &str, goal: Option<&str>) -> Result<Reply> {
        let mut chain = vec![subject(key).to_string()];
        let mut seen = BTreeSet::from([normalize(subject(key))]);
        let mut reason = "";
        for _ in 0..32 {
            let Some(r) = self.memory.get("location", chain.last().unwrap())? else {
                break;
            };
            chain.push(r.value);
            if goal.is_some_and(|g| normalize(g) == normalize(chain.last().unwrap())) {
                return Ok(Reply::new(
                    format!("Yes. {}", chain.join(" → ")),
                    "Containment",
                    chain.len() - 1,
                ));
            }
            if !seen.insert(normalize(chain.last().unwrap())) {
                reason = " The stored locations contain a cycle.";
                break;
            }
            if chain.len() == 33 {
                reason = " I reached the 32-link search limit.";
            }
        }
        let steps = chain.len() - 1;
        let text = if let Some(goal) = goal {
            format!(
                "I have no established path from {} to {}.{}{}",
                chain[0],
                goal,
                if steps > 0 {
                    format!(" Known path: {}.", chain.join(" → "))
                } else {
                    String::new()
                },
                reason
            )
        } else if steps == 0 {
            format!("I don't have a location for {} yet.", chain[0])
        } else {
            format!(
                "{} is in {}.{}{}",
                chain[0],
                chain[1],
                if steps > 1 {
                    format!("\nLocation chain: {}.", chain.join(" → "))
                } else {
                    String::new()
                },
                reason
            )
        };
        Ok(Reply::new(text, "Containment", steps))
    }
    fn respond(&self, q: &str) -> Result<Reply> {
        let plain = clean(q);
        let low = plain.to_ascii_lowercase();
        if let Some(value) = after(plain, "search mode ") {
            let mode = value.to_ascii_lowercase();
            if !matches!(mode.as_str(), "adaptive" | "residual") {
                return Err("Choose Search mode adaptive or Search mode residual.".into());
            }
            self.memory.set_state("search-mode", &mode)?;
            return Ok(Reply::new(
                format!("Using two-way {mode} search for new procedures."),
                "Search configuration",
                0,
            ));
        }
        if matches!(
            low.as_str(),
            "help" | "examples" | "what can you do" | "hi" | "hello"
        ) {
            return Ok(Reply::new(format!("{HELP}\nLearn a transition: Observe foyer | east | gallery\nPredict an outcome: Predict east from foyer\nFind a route: Plan from foyer to gallery\nGround a phrase: Phrase arrange these values = tidy\nUse it: Please arrange these values [8, 2, 8]"),"Guide",0));
        }
        if let Some(t) = after(plain, "phrase ") {
            let (cue, name) = t
                .split_once('=')
                .ok_or("Use Phrase arrange these values = procedure name.")?;
            let r = self.procedure(name.trim())?;
            self.memory.write_record("phrase", cue.trim(), &r.key)?;
            return Ok(Reply::new(
                format!(
                    "Learned the phrase “{}” for {}. Follow it with a list to use it.",
                    cue.trim(),
                    r.key
                ),
                "Language learning",
                1,
            ));
        }
        if let Some(t) = after(plain, "observe ") {
            let p = t.split('|').map(str::trim).collect::<Vec<_>>();
            if p.len() != 3 {
                return Err("Use Observe state | action | next state.".into());
            }
            return Ok(Reply::new(
                crate::world::observe(&self.memory, p[0], p[1], p[2])?,
                "Transition learning",
                1,
            ));
        }
        if let Some((action, src)) = after(plain, "predict ").and_then(|s| split_ci(s, " from ")) {
            return Ok(Reply::new(
                crate::world::predict(&self.memory, src, action)?,
                "World prediction",
                1,
            ));
        }
        if let Some(t) = after(plain, "plan from ").or_else(|| after(plain, "how do i get from ")) {
            let (src, goal) = split_ci(t, " to ").ok_or("Use Plan from start to destination.")?;
            let (answer, work) = crate::world::plan(&self.memory, src, goal)?;
            return Ok(Reply::new(answer, "World planning", work));
        }
        if low == "why" || low == "explain that" {
            let h = self.memory.history(1)?;
            return Ok(Reply::new(
                h.last()
                    .map(|r| {
                        format!(
                            "For “{}” I used {}. Recorded work: {} steps.\n{}",
                            r[0],
                            r[2],
                            r[4],
                            r[1].chars().take(1200).collect::<String>()
                        )
                    })
                    .unwrap_or_else(|| "Ask a question first.".into()),
                "Trace",
                1,
            ));
        }
        if let Some(t) = after(plain, "calculate ")
            .or_else(|| after(plain, "compute "))
            .or_else(|| {
                after(plain, "what is ").filter(|x| {
                    x.bytes()
                        .all(|b| b.is_ascii_digit() || b" ()+-*/%".contains(&b))
                })
            })
        {
            return Ok(Reply::new(
                crate::math::evaluate(t)?.to_string(),
                "Integer arithmetic",
                1,
            ));
        }
        if let Some(t) = after(q, "learn ").or_else(|| after(q, "induce ")) {
            let (name, pairs) = t
                .split_once(':')
                .ok_or("Use Learn name: [input] -> [output]; [input] -> [output].")?;
            let examples = parse_examples(pairs)?;
            let mut model = self.policy()?;
            let mode = if self.memory.state("search-mode")?.as_deref() == Some("adaptive") {
                Mode::Counterflow
            } else {
                Mode::TwoWayResidual
            };
            let result = solve(&examples, &model, mode, self.budget);
            let Some(recipe) = result.recipe else {
                return Ok(Reply::new(format!("No pipeline fit these examples within {} candidate evaluations and five operations.",result.probes),"Induction",result.steps));
            };
            model.reinforce(&recipe, &examples);
            self.memory
                .write_record("procedure", name.trim(), &recipe.label())?;
            self.memory
                .write_record("examples", name.trim(), pairs.trim())?;
            self.memory.set_state("policy-v1", &model.encode())?;
            self.memory.set_state("last-procedure", name.trim())?;
            return Ok(Reply::new(format!("Learned “{}” from {} demonstrations.\n{}\nThis pipeline fits the examples. Try it on a new list with Run {} on [5, -3, 2].",name.trim(),examples.len(),recipe.label(),name.trim()),"Program induction",result.steps));
        }
        if let Some(name) = after(plain, "show rust for ").or_else(|| after(plain, "code for ")) {
            let r = self.procedure(name)?;
            return Ok(Reply::new(
                Recipe::parse(&r.value)?.rust(),
                "Rust generation",
                1,
            ));
        }
        if let Some(t) = after(q, "run ") {
            let (name, input) = split_ci(t, " on ").ok_or("Use Run name on [1, 2, 3].")?;
            let r = self.procedure(name)?;
            return self.execute(Recipe::parse(&r.value)?, input);
        }
        if let Some(t) = after(q, "apply ") {
            let (pipeline, input) =
                split_ci(t, " to ").ok_or("Use Apply reverse | double to [1, 2, 3].")?;
            return self.execute(Recipe::parse(&pipeline.to_ascii_lowercase())?, input);
        }
        if low == "operations" {
            return Ok(Reply::new(NAMES.join(", "), "Program library", 0));
        }
        if q.ends_with(']') {
            if let Some((cue, _)) = q.split_once('[') {
                let input = &q[cue.len()..];
                if let Some(name) = self.ground(cue)? {
                    let r = self.procedure(&name)?;
                    let mut reply = self.execute(Recipe::parse(&r.value)?, input)?;
                    reply.route = "Learned phrase";
                    reply.text = format!("{}\nProcedure: {}", reply.text, r.key);
                    return Ok(reply);
                }
                return Ok(Reply::new("I couldn't resolve that phrase to one procedure. Teach it with Phrase your wording = procedure name.","Unresolved phrase",1));
            }
        }
        if let Some(k) = after(plain, "where is ").or_else(|| after(plain, "where's ")) {
            let key = if k.eq_ignore_ascii_case("it") {
                self.memory
                    .state("last-location")?
                    .ok_or("Name an object first.")?
            } else {
                subject(k).into()
            };
            self.memory.set_state("last-location", &key)?;
            return self.locate(&key, None);
        }
        if let Some((a, b)) = after(plain, "is ")
            .and_then(|x| split_ci(x, " inside ").or_else(|| split_ci(x, " in ")))
        {
            return self.locate(a, Some(subject(b)));
        }
        if let Some(t) = after(plain, "find ").or_else(|| after(plain, "search ")) {
            return Ok(Reply::new(
                report(self.memory.search(t, 6)?),
                "Memory search",
                1,
            ));
        }
        if let Some(t) = after(plain, "remember ").or_else(|| after(plain, "teach ")) {
            if let Some((key, value)) = t.split_once('=') {
                return self.learn("fact", key, value);
            }
        }
        let assertion = after(plain, "remember that ")
            .or_else(|| after(plain, "remember "))
            .unwrap_or(plain);
        if !q.trim_end().ends_with('?') {
            if let Some((a, b)) =
                split_ci(assertion, " is in ").or_else(|| split_ci(assertion, " is inside "))
            {
                return self.learn("location", subject(a), subject(b));
            }
            if let Some((a, b)) = split_ci(assertion, " is ").filter(|_| {
                !low.starts_with("what ") && !low.starts_with("who ") && !low.starts_with("where ")
            }) {
                return self.learn("fact", subject(a), b);
            }
        }
        let key = [
            "what is ",
            "what's ",
            "who is ",
            "tell me about ",
            "recall ",
        ]
        .iter()
        .find_map(|p| after(plain, p))
        .unwrap_or(plain);
        if let Some(r) = self.memory.get("fact", subject(key))? {
            return Ok(Reply::new(
                format!("{} is {}.", r.key, r.value),
                "Fact recall",
                1,
            ));
        }
        let found = self.memory.search(key, 3)?;
        if !found.is_empty() {
            return Ok(Reply::new(
                format!("Related memories:\n{}", report(found)),
                "Associative recall",
                1,
            ));
        }
        Ok(Reply::new("I don't have enough learned information to answer that. Teach me with “Remember name = value”, or type “help” for examples.","No match",0))
    }
    fn ground(&self, cue: &str) -> Result<Option<String>> {
        if let Some(exact) = self.memory.get("phrase", cue)? {
            return Ok(Some(exact.value));
        }
        let tokens = |s: &str| {
            normalize(s)
                .split_whitespace()
                .filter(|s| {
                    !matches!(
                        *s,
                        "a" | "an"
                            | "the"
                            | "please"
                            | "these"
                            | "this"
                            | "my"
                            | "for"
                            | "me"
                            | "can"
                            | "you"
                            | "would"
                            | "could"
                    )
                })
                .map(str::to_owned)
                .collect::<BTreeSet<String>>()
        };
        let query = tokens(cue);
        let mut votes = std::collections::BTreeMap::<String, usize>::new();
        for r in self.memory.ranked(cue, 24, Some("phrase"))? {
            let target = tokens(&r.key);
            let common = query.intersection(&target).count();
            if common == 0 {
                continue;
            }
            let f1 = 200 * common / (query.len() + target.len());
            votes
                .entry(r.value)
                .and_modify(|v| *v = (*v).max(f1))
                .or_insert(f1);
        }
        let mut votes: Vec<_> = votes.into_iter().collect();
        votes.sort_by_key(|v| std::cmp::Reverse(v.1));
        Ok(votes
            .first()
            .filter(|(_, s)| *s >= 70 && *s >= votes.get(1).map_or(0, |v| v.1) + 15)
            .map(|v| v.0.clone()))
    }
    fn procedure(&self, name: &str) -> Result<Record> {
        let name = if name.eq_ignore_ascii_case("it") {
            self.memory
                .state("last-procedure")?
                .ok_or("Learn or name a procedure first.")?
        } else {
            name.to_string()
        };
        let record = self
            .memory
            .get("procedure", &name)?
            .ok_or("I don't have a procedure with that name.")?;
        self.memory.set_state("last-procedure", &record.key)?;
        Ok(record)
    }
    fn execute(&self, recipe: Recipe, input: &str) -> Result<Reply> {
        let out = recipe
            .run(&parse_list(clean(input))?)
            .ok_or("This pipeline overflows a signed 32-bit integer.")?;
        Ok(Reply::new(
            format!("{out:?}\n{}", recipe.label()),
            "Program execution",
            recipe.0.len(),
        ))
    }
    fn learn(&self, kind: &str, key: &str, value: &str) -> Result<Reply> {
        let key = subject(key);
        let value = value.trim();
        self.memory.write_record(kind, key, value)?;
        if kind == "location" {
            self.memory.set_state("last-location", key)?;
        }
        let r = self
            .memory
            .get(kind, key)?
            .ok_or("Missing record after write.")?;
        Ok(Reply::new(
            format!(
                "Remembered {} {} {}.  [#{} · revision {}]",
                key,
                if kind == "location" { "is in" } else { "=" },
                value,
                r.id,
                r.revision
            ),
            "Memory update",
            1,
        ))
    }
}
