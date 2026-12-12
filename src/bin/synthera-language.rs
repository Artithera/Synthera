//! A bounded, reproducible language milestone rather than another synthetic probe.
use std::{env, fs::{self, File}, io::{Read, Write}, path::{Path, PathBuf}, time::{Duration, Instant}};
use synthera::{hash, model::{Config, Model, LazyModel, START}, train::{self, TrainingEvent}, Result};

#[path = "../benchmark_passages.rs"]
mod benchmark_passages;
#[path = "language/semantic.rs"]
mod semantic;
#[path = "language/context.rs"]
mod context;
#[path = "language/curriculum.rs"]
mod curriculum;
#[path = "language/reasoning.rs"]
mod reasoning;
#[path = "language/compare.rs"]
mod compare;
#[path = "language/ngram.rs"]
mod ngram;
#[path = "language/batch_study.rs"]
mod batch_study;
#[path = "language/scale_check.rs"]
mod scale_check;
#[path = "language/diverse_corpus.rs"]
mod diverse_corpus;
#[path = "language/console.rs"]
mod console;

const PROMPTS: [&str; 5] = [
    "Once upon a time, a little fox named Nilo",
    "Mira found a tiny blue door under the tree.",
    "The puppy was sad because",
    "One morning, Theo went to the garden to",
    "A little bird wanted to help its friend.",
];

fn prefix(path: &Path, limit: usize) -> Result<Vec<u8>> {
    if !path.is_file() { return Err("expected an individual corpus file".into()); }
    let mut bytes = Vec::new();
    File::open(path)?.take(limit as u64).read_to_end(&mut bytes)?;
    if bytes.is_empty() { return Err("empty corpus".into()); }
    Ok(bytes)
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

// Index the much smaller generated window set, not the training corpus.
fn copied_windows(train: &[u8], output: &[u8]) -> usize {
    let wanted: std::collections::HashSet<&[u8]> = output.windows(32).collect();
    if wanted.is_empty() { return 0; }
    let mut found = std::collections::HashSet::new();
    for window in train.windows(32) {
        if wanted.contains(window) {
            found.insert(window);
            if found.len() == wanted.len() { break; }
        }
    }
    output.windows(32).filter(|window| found.contains(window)).count()
}

// A frozen, add-one-smoothed first-order model, including start-of-file.
fn bigram(train: &[u8], valid: &[u8]) -> f64 {
    let mut counts = vec![[1u64; 256]; 257];
    let mut totals = [256u64; 257];
    let mut prev = START as usize;
    for &byte in train {
        counts[prev][byte as usize] += 1;
        totals[prev] += 1;
        prev = byte as usize;
    }
    let mut loss = 0.0;
    prev = START as usize;
    for &byte in valid {
        loss -= (counts[prev][byte as usize] as f64 / totals[prev] as f64).log2();
        prev = byte as usize;
    }
    loss / valid.len() as f64
}

fn cpu_seconds(start: Option<Duration>, end: Option<Duration>) -> String {
    start.zip(end).and_then(|(a, b)| b.checked_sub(a))
        .map(|d| format!("{:.6}", d.as_secs_f64())).unwrap_or_default()
}

fn budget(start: Instant, seconds: u64) -> Result<()> {
    if start.elapsed() >= Duration::from_secs(seconds) {
        return Err("language experiment time budget exhausted; completed checkpoints remain available".into());
    }
    Ok(())
}

// Reports from the original language workflow are supported. A newer report
// identifies both the last fully evaluated epoch and the best validation epoch.
fn fields(line: &str) -> std::collections::BTreeMap<&str, &str> {
    line.split_whitespace().filter_map(|word| word.split_once('=')).collect()
}

fn report_value<'a>(report: &'a str, key: &str) -> Result<&'a str> {
    report.lines().flat_map(|line| fields(line).into_iter())
        .find_map(|(k, v)| (k == key).then_some(v))
        .ok_or_else(|| format!("resume report missing {key}").into())
}

fn epoch_entry(report: &str, key: &str) -> Result<u64> {
    report.lines().rev().find_map(|line| {
        let values = fields(line);
        values.get(key).map(|v| v.parse::<u64>())
    }).ok_or_else(|| format!("resume report missing {key}"))?.map_err(Into::into)
}

fn restore(dir:&Path,lr:f32,train:&Path,valid:&Path)->Result<(PathBuf,u64,PathBuf,u64,f64,f32,u64)> {
    let report=fs::read_to_string(dir.join("report.txt"))?;
    for (key,path) in [("train_sha256",train),("validation_sha256",valid)] {
        if report_value(&report,key)?!=hash::file(path)? {return Err(format!("resume {key} mismatch; select original corpus or restart").into());}
    }
    if report_value(&report,"lr")?.parse::<f32>()?!=lr {return Err("resume learning rate mismatch".into());}
    let best_epoch=epoch_entry(&report,"best_epoch")?;
    let latest_epoch=if report.lines().any(|line|fields(line).contains_key("latest_epoch")) {epoch_entry(&report,"latest_epoch")?}else{best_epoch};
    if best_epoch==0 || best_epoch>latest_epoch {return Err("invalid resume epochs".into());}
    let best_line=report.lines().rev().find(|line|fields(line).contains_key("best_epoch")).ok_or("missing best report entry")?;
    let loss:f64=fields(best_line).get("best_bpb").ok_or("missing best loss")?.parse()?;
    if !loss.is_finite() || loss<0.0 {return Err("invalid best validation loss".into());}
    let last_line=report.lines().rev().find(|line|fields(line).contains_key("latest_epoch"));
    let multiplier=match last_line.and_then(|line|fields(line).get("adaptive_multiplier").copied()) {
        Some(value)=>value.parse::<f32>()?,None=>1.0
    };
    if !multiplier.is_finite() || !(0.01..=1.0).contains(&multiplier){return Err("invalid resume adaptive multiplier".into());}
    let base_bytes=report.lines().find_map(|line|fields(line).get("base_trained_bytes").copied()).map(str::parse::<u64>).transpose()?.unwrap_or(0);
    Ok((dir.join(format!("epoch-{latest_epoch}.synthera")),latest_epoch,
        dir.join(format!("epoch-{best_epoch}.synthera")),best_epoch,loss,multiplier,base_bytes))
}
fn load_resume(path:&Path,config:&Config,route:usize,epoch:u64,bytes:u64,base_bytes:u64)->Result<Model>{
    let model=Model::load(path)?;
    if &model.config!=config || model.routing_interval()!=route ||
        model.trained_bytes!=epoch.checked_mul(bytes).and_then(|n|n.checked_add(base_bytes)).ok_or("resume byte count overflow")? {
        return Err("resume checkpoint configuration or trained byte count mismatch".into());
    }
    Ok(model)
}
fn publish_prior(model:&Model,source:&Path,destination:&Path,upgraded:bool)->Result<()> {
    if !upgraded && fs::hard_link(source,destination).is_ok(){return Ok(());}
    model.save(destination)
}

fn run(args: &[String]) -> Result<()> {
    if args.first().is_some_and(|s|s=="diagnose") {
        if args.len()!=3 {return Err("diagnose CHECKPOINT VALIDATION_FILE".into());}
        let data=prefix(Path::new(&args[2]),16384)?;
        let model=Model::load(Path::new(&args[1]))?;
        let seed=model.config.seed;
        println!("seed,ablation,bpb,bits_above_10_per_byte");
        for (label,bpb,tail) in model.diagnose_integrated(&data)? {
            println!("{seed},{label},{bpb:.6},{tail:.6}");
        }
        return Ok(());
    }
    if args.first().is_some_and(|s|s=="compare") {return compare::run(&args[1..]);}
    if args.first().is_some_and(|s|s=="batch-study") {return batch_study::run(&args[1..],false);}
    if args.first().is_some_and(|s|s=="optimizer-study") {return batch_study::run(&args[1..],true);}
    if args.first().is_some_and(|s|s=="optimizer-grid") {return batch_study::grid(&args[1..]);}
    if args.first().is_some_and(|s|s=="hierarchy-study") {return batch_study::hierarchy(&args[1..],0);}
    if args.first().is_some_and(|s|s=="chunk-study") {return batch_study::hierarchy(&args[1..],1);}
    if args.first().is_some_and(|s|s=="fabric-study") {return batch_study::hierarchy(&args[1..],2);}
    if args.first().is_some_and(|s|s=="stability-study") {return batch_study::hierarchy(&args[1..],3);}
    if args.first().is_some_and(|s|s=="development-study") {return batch_study::hierarchy(&args[1..],4);}
    if args.first().is_some_and(|s|s=="gpu-study") {return batch_study::gpu_study(&args[1..]);}
    if args.first().is_some_and(|s|s=="references") {return ngram::run(&args[1..]);}
    if args.first().is_some_and(|s|s=="scale-check") {return scale_check::run(&args[1..]);}
    if args.first().is_some_and(|s|s=="prepare-corpus") {return diverse_corpus::run(&args[1..]);}
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("synthera-language --train FILE --valid FILE --out NEW_DIRECTORY [--preset smoke|1m|5m|10m|sparse4m|sparse17m|banked67m|banked250m|banked500m|banked1b --train-kib 64 --valid-kib 16 --epochs 3 --lr 0.04 --chunk 64 --route-every 1 --seed 73 --budget-seconds 600 --resume-dir PRIOR_RESULTS --credit-window 64 --future-word-weight 0 --memory on|off]");
        println!("Additional options: --pathways consolidate,recruit --optimizer sgd|momentum|sparse-momentum --backend cpu|gpu|auto --sequences 1 --sequence-context reset|carry --update-bytes N --lr-scale none|sqrt|linear --lr-reference-bytes 128 --momentum-beta 0.9 --momentum-scale fixed|bytes --warmup-bytes N --decay-bytes N --lr-floor 0.1 --adaptive-lr on|off|validation --gpu-resident-heads on|off|packed --samples on|off --references on|off --reasoning on|off --curriculum off|mixed");
        println!("Development: --initial-banks N --grow-bytes N --shared-bytes N --shared-rate 1 --recurrent-rate 1 --head-rate 1 --router-rate 1 --balance-slow off|on|calibrate --gpu-forward off|on");
        println!("diagnose CHECKPOINT VALIDATION_FILE");
        println!("Pathways (comma separated): scales context relay refresh selective electric consolidate recruit trace mesh bind rewire banked hierarchy hierarchy-fixed hierarchy-hard chunk chunk-fixed chunk-local chunk-ordered chunk-integrated chunk-semantic chunk-stable chunk-wide");
        println!("synthera-language compare TRAIN_FILE VALID_FILE NEW_DIRECTORY [train_KiB budget_ms [intrinsic|trace|mesh|capacity]]");
        println!("synthera-language batch-study|optimizer-study TRAIN_FILE VALID_FILE NEW_DIRECTORY [train_KiB seed]");
        println!("synthera-language optimizer-grid TRAIN_FILE VALID_FILE NEW_DIRECTORY [train_KiB]");
        println!("synthera-language hierarchy-study|chunk-study|fabric-study|stability-study|development-study TRAIN_FILE VALID_FILE NEW_DIRECTORY [train_KiB]");
        println!("synthera-language gpu-study TRAIN_FILE VALID_FILE NEW_DIRECTORY [train_KiB]");
        println!("synthera-language references TRAIN_FILE VALID_FILE NEW_DIRECTORY");
        println!("synthera-language prepare-corpus DATA_DIRECTORY NEW_DIRECTORY [train_KiB [PRIVATE_STYLE_FILE]]");
        println!("--init-run PRIOR_RESULTS initializes from its best completed checkpoint on new data; distinct from exact --resume-dir");
        println!("synthera-language scale-check TRAIN_FILE VALID_FILE NEW_DIRECTORY [banked67m|banked250m|banked500m|banked1b cpu|gpu|auto train_KiB]");
        return Ok(());
    }
    let mut flags = std::collections::BTreeMap::new();
    let allowed = ["--train", "--valid", "--out", "--preset", "--train-kib", "--valid-kib", "--epochs", "--lr", "--chunk", "--route-every", "--seed", "--budget-seconds", "--resume-dir", "--credit-window", "--future-word-weight", "--memory","--pathways","--optimizer","--curriculum","--backend","--sequences","--sequence-context","--update-bytes","--lr-scale","--lr-reference-bytes","--momentum-beta","--momentum-scale","--warmup-bytes","--decay-bytes","--lr-floor","--adaptive-lr","--gpu-resident-heads","--samples","--init-run","--references","--reasoning","--initial-banks","--grow-bytes","--shared-bytes","--shared-rate","--recurrent-rate","--head-rate","--router-rate","--balance-slow","--gpu-forward"];
    if args.len() % 2 != 0 { return Err("expected option/value pairs".into()); }
    for pair in args.chunks_exact(2) {
        let key = pair[0].as_str();
        if !allowed.contains(&key) || flags.insert(key, pair[1].as_str()).is_some() {
            return Err(format!("unknown or repeated option: {key}").into());
        }
    }
    let required = |key: &str| -> Result<&str> {
        flags.get(key).copied().ok_or_else(|| format!("missing {key}").into())
    };
    let get = |key: &str, default: &str| -> String {
        flags.get(key).copied().unwrap_or(default).to_owned()
    };
    let train_path = Path::new(required("--train")?);
    let valid_path = Path::new(required("--valid")?);
    let train_resolved=train_path.canonicalize().map_err(|e|format!("training file {}: {e}",train_path.display()))?;
    let valid_resolved=valid_path.canonicalize().map_err(|e|format!("validation file {}: {e}",valid_path.display()))?;
    if train_resolved == valid_resolved {
        return Err("training and validation paths must be distinct".into());
    }
    let out = PathBuf::from(required("--out")?);
    if flags.contains_key("--init-run") && flags.contains_key("--resume-dir") {return Err("choose init-run or resume-dir, not both".into());}
    let preset = get("--preset", "smoke");
    let (groups, active, width) = match preset.as_str() {
        "smoke" => (8, 2, 32), "1m" => (16, 4, 128),
        "5m" => (32, 4, 320), "10m" => (64, 4, 320),
        "sparse4m" => (256, 1, 32), "sparse17m" => (256, 1, 128),
        "banked67m" => (1024, 1, 128), "banked250m" => (3734, 1, 128), "banked500m" => (7469, 1, 128), "banked1b" => (15000, 1, 128),
        _ => return Err("invalid preset".into()),
    };
    let train_kib: usize = get("--train-kib", "64").parse()?;
    let valid_kib: usize = get("--valid-kib", "16").parse()?;
    let epochs: u32 = get("--epochs", "3").parse()?;
    let lr: f32 = get("--lr", "0.04").parse()?;
    let seconds: u64 = get("--budget-seconds", "600").parse()?;
    let route: usize = get("--route-every", "1").parse()?;
    if !(1..=65536).contains(&train_kib) || !(1..=4096).contains(&valid_kib)
        || !(1..=100).contains(&epochs) || !(1..=3600).contains(&seconds)
        || !lr.is_finite() || lr <= 0.0 || lr > 1.0 {
        return Err("invalid experiment bounds".into());
    }
    let config = Config { groups, active, width, chunk: get("--chunk", "64").parse()?, seed: get("--seed", "73").parse()? };
    let credit_window: usize = get("--credit-window", &config.chunk.to_string()).parse()?;
    let future_word_weight: f32 = get("--future-word-weight", "0").parse()?;
    let optimizer=get("--optimizer","sgd");
    let backend=get("--backend","cpu");
    let device = match backend.as_str() {
        "cpu" => train::TrainingBackend::Cpu,
        "gpu" => train::TrainingBackend::Gpu,
        "auto" => train::TrainingBackend::Auto,
        _ => return Err("invalid training backend".into()),
    };
    let sequences: usize = get("--sequences","1").parse()?;
    let sequence_context=get("--sequence-context","reset");
    let context=match sequence_context.as_str() {
        "reset"=>train::SequenceContext::Reset, "carry"=>train::SequenceContext::Carry,
        _=>return Err("invalid sequence context".into()),
    };
    let lr_scale=get("--lr-scale","none");
    let rate_scale=match lr_scale.as_str() {
        "none"=>train::RateScale::None, "sqrt"=>train::RateScale::Sqrt, "linear"=>train::RateScale::Linear,
        _=>return Err("invalid learning rate scale".into()),
    };
    let momentum_scale=get("--momentum-scale","fixed");
    let momentum_mode=match momentum_scale.as_str() {
        "fixed"=>train::MomentumScale::Fixed, "bytes"=>train::MomentumScale::Bytes,
        _=>return Err("invalid momentum scale".into()),
    };
    let momentum_beta: f32=get("--momentum-beta","0.9").parse()?;
    let adaptive_mode=get("--adaptive-lr","off");
    let validation_guided=adaptive_mode=="validation";
    let mut schedule=train::RateSchedule {warmup_bytes:get("--warmup-bytes","0").parse()?,
        decay_bytes:get("--decay-bytes","0").parse()?, floor:get("--lr-floor","0.1").parse()?,
        adaptive:match adaptive_mode.as_str(){"on"=>true,"off"|"validation"=>false,_=>return Err("invalid adaptive-lr mode".into())},initial_multiplier:1.0};
    let resident_mode=get("--gpu-resident-heads","off");
    let packed_gradients=resident_mode=="packed";
    let resident_heads=match resident_mode.as_str(){"on"|"packed"=>true,"off"=>false,_=>return Err("invalid resident-head mode".into())};
    let rates=train::ComponentRates{
        shared:get("--shared-rate","1").parse()?,recurrent:get("--recurrent-rate","1").parse()?,
        head:get("--head-rate","1").parse()?,router:get("--router-rate","1").parse()?,
    };
    rates.validate()?;
    let (balance_slow,calibrate_slow)=match get("--balance-slow","off").as_str(){
        "on"=>(true,false),"calibrate"=>(true,true),"off"=>(false,false),_=>return Err("invalid slow balance mode".into())
    };
    let development=if ["--initial-banks","--grow-bytes","--shared-bytes"].iter().any(|k|flags.contains_key(k)){
        Some(synthera::model::Development{
            initial_banks:get("--initial-banks",&groups.div_ceil(64).to_string()).parse()?,
            shared_bytes:get("--shared-bytes","0").parse()?,
            grow_bytes:get("--grow-bytes","0").parse()?,
        })
    }else{None};
    if flags.contains_key("--grow-bytes") && !flags.contains_key("--initial-banks"){
        return Err("--grow-bytes requires --initial-banks".into());
    }
    let resident_forward=match get("--gpu-forward","off").as_str(){
        "on"=>true,"off"=>false,_=>return Err("invalid GPU forward mode".into())
    };
    let mut options=train::BatchOptions { rates,balance_slow,calibrate_slow,resident_forward,sequences, context, rate_scale, schedule, resident_heads,packed_gradients,
        momentum_beta, momentum_scale:momentum_mode,
        update_bytes:flags.get("--update-bytes").map(|s|s.parse::<usize>()).transpose()?,
        reference_bytes:get("--lr-reference-bytes","128").parse()? };
    let (effective_credit,effective_lr)=options.resolve(credit_window,lr)?;
    let effective_beta=options.resolve_momentum(effective_credit*sequences)?;
    let curriculum=get("--curriculum","off");
    if !matches!(optimizer.as_str(),"sgd"|"momentum"|"sparse-momentum") || !matches!(curriculum.as_str(),"off"|"mixed"){
        return Err("invalid optimizer or curriculum".into());
    }
    let pathways=flags.get("--pathways").copied().or(if groups>256 {Some("electric,banked")}else{None});
    let samples_enabled=match get("--samples",if groups>256{"off"}else{"on"}).as_str(){"on"=>true,"off"=>false,_=>return Err("invalid samples mode".into())};
    let references=match get("--references","off").as_str(){"on"=>true,"off"=>false,_=>return Err("invalid references mode".into())};
    let reasoning_enabled=match get("--reasoning","off").as_str(){"on"=>true,"off"=>false,_=>return Err("invalid reasoning mode".into())};
    let memory = match flags.get("--memory").copied() {
        None => None,
        Some("on") => Some(true),
        Some("off") => Some(false),
        _ => return Err("--memory must be on or off".into()),
    };
    if !(1..=4096).contains(&credit_window) || !future_word_weight.is_finite()
        || !(0.0..=1.0).contains(&future_word_weight) {
        return Err("invalid training objective or credit window".into());
    }
    if groups>256 && !matches!(pathways,Some("electric,banked"|"banked"|"electric,banked,hierarchy"|"electric,banked,hierarchy-fixed"|"banked,hierarchy"|"banked,hierarchy-fixed"|"electric,banked,hierarchy-hard"|"banked,hierarchy-hard"|"electric,banked,chunk"|"banked,chunk"|"electric,banked,chunk-fixed"|"banked,chunk-fixed"|"electric,banked,chunk-local"|"banked,chunk-local"|"electric,banked,chunk-ordered"|"banked,chunk-ordered"|"electric,banked,chunk-integrated"|"banked,chunk-integrated"|"electric,banked,chunk-semantic"|"banked,chunk-semantic"|"electric,banked,chunk-stable"|"banked,chunk-stable"|"electric,banked,chunk-wide"|"banked,chunk-wide")) {
        return Err("large presets require banked pathways, optionally electric and hierarchy".into());
    }
    if groups>256 && (optimizer=="momentum" || memory==Some(true) || future_word_weight!=0.0) {
        return Err("large presets require SGD or sparse momentum without retrieval/auxiliary".into());
    }
    console::heading("SYNTHERA  |  LANGUAGE TRAINING");
    console::field("Preset",&preset);
    console::field("Parameters",console::count(config.parameter_count() as u64));
    console::field("Populations",format!("{} total / {} active",console::count(groups as u64),active));
    console::field("Backend",&backend);
    console::field("Optimizer",&optimizer);
    console::field("Batch",format!("{} streams / {} bytes per update",sequences,effective_credit*sequences));
    console::field("Learning rate",format!("{effective_lr:.6} / momentum {effective_beta:.3}"));
    console::field("Output",out.display());
    console::stage("Preparing corpus and checking split integrity...");
    let mut model:Model;
    let start = Instant::now();
    let raw = prefix(train_path, train_kib * 1024)?;
    let valid = prefix(valid_path, valid_kib * 1024)?;
    if contains(&raw, &valid) || contains(&valid, &raw) {
        return Err("training and validation contain identical selected data".into());
    }
    let train=if curriculum=="mixed" {curriculum::mix(&raw)?} else {raw};
    fs::create_dir(&out)?;
    let t = out.join("train.txt");
    let v = out.join("validation.txt");
    fs::write(&t, &train)?;
    fs::write(&v, &valid)?;
    benchmark_passages::reject_shared_passages(&t, &v)?;
    console::field("Training data",console::size(train.len() as u64));
    console::field("Validation data",console::size(valid.len() as u64));
    console::field("Stage exposure",console::size(train.len() as u64*u64::from(epochs)));
    console::stage("Initializing model...");
    let prior = flags.get("--resume-dir").map(|dir| restore(Path::new(dir),lr,&t,&v)).transpose()?;
    let mut start_epoch=0u64;
    let mut best_epoch=0u64;
    let mut best=f64::INFINITY;
    let mut upgraded=false;
    let mut base_trained_bytes=0u64;
    let mut init_source=None;
    if let Some((latest_path,last,best_path,selected,recorded_loss,multiplier,base_bytes))=prior {
        base_trained_bytes=base_bytes;
        let mut best_model=load_resume(&best_path,&config,route,selected,train.len() as u64,base_bytes)?;
        best=train::evaluate_with_progress(&mut best_model,&v,|_,_|budget(start,seconds))?.bits_per_byte();
        if !best.is_finite() || (best-recorded_loss).abs()>0.00001 {return Err("resume validation score changed; restart or use matching engine".into());}
        let old_pathways=best_model.pathways();
        let old_memory=best_model.has_memory();
        if memory==Some(false) && old_memory {return Err("resume memory configuration mismatch".into());}
        if let Some(spec)=pathways {best_model.enable_pathways(spec)?;}
        if memory==Some(true) {best_model.enable_memory();}
        upgraded=old_pathways!=best_model.pathways() || old_memory!=best_model.has_memory();
        if upgraded {
            best=train::evaluate_with_progress(&mut best_model,&v,|_,_|budget(start,seconds))?.bits_per_byte();
            if !best.is_finite(){return Err("nonfinite upgraded validation loss".into());}
        }
        start_epoch=last;best_epoch=selected;
        publish_prior(&best_model,&best_path,&out.join(format!("epoch-{best_epoch}.synthera")),upgraded)?;
        if last==selected {model=best_model;}
        else {
            drop(best_model);
            model=load_resume(&latest_path,&config,route,last,train.len() as u64,base_bytes)?;
            if model.pathways()!=old_pathways || model.has_memory()!=old_memory {return Err("resume memory configuration mismatch".into());}
            if let Some(spec)=pathways {model.enable_pathways(spec)?;}
            if memory==Some(true){model.enable_memory();}
            publish_prior(&model,&latest_path,&out.join(format!("epoch-{start_epoch}.synthera")),upgraded)?;
        }
        if schedule.adaptive {schedule.initial_multiplier=multiplier.max(schedule.floor);options.schedule=schedule;}
        console::stage(&format!("Resuming epoch {start_epoch}; prior best epoch {best_epoch} ({best:.6} BPB)"));
    }else if let Some(dir)=flags.get("--init-run") {
        let dir=Path::new(dir);
        let prior_report=fs::read_to_string(dir.join("report.txt"))?;
        let epoch=epoch_entry(&prior_report,"best_epoch")?;
        if epoch==0 {return Err("initialization requires a completed checkpoint".into());}
        // Verify the actual prior corpus before claiming any split audit.
        let previous_train=dir.join("train.txt");
        let previous_valid=dir.join("validation.txt");
        for (key,path) in [("train_sha256",&previous_train),("validation_sha256",&previous_valid)] {
            if report_value(&prior_report,key)?!=hash::file(path)? {
                return Err("initialization source corpus hash mismatch".into());
            }
        }
        benchmark_passages::reject_shared_passages(&previous_train,&v)?;
        benchmark_passages::reject_shared_passages(&t,&previous_valid)?;
        let checkpoint=dir.join(format!("epoch-{epoch}.synthera"));
        let old_base=prior_report.lines().find_map(|line|fields(line).get("base_trained_bytes").copied()).map(str::parse::<u64>).transpose()?.unwrap_or(0);
        model=load_resume(&checkpoint,&config,route,epoch,previous_train.metadata()?.len(),old_base)?;
        if let Some(spec)=pathways {
            let mut requested:Vec<_>=spec.split(',').collect();
            let actual=model.pathways();
            let mut active:Vec<_>=actual.split(',').collect();
            requested.sort_unstable();active.sort_unstable();
            if requested!=active {
                // A neutral shared decoder can be appended; other replacements remain prohibited.
                if !requested.iter().any(|&s|matches!(s,"hierarchy"|"hierarchy-fixed"|"hierarchy-hard"|"chunk"|"chunk-fixed"|"chunk-local"|"chunk-ordered"|"chunk-integrated"|"chunk-semantic"|"chunk-stable"|"chunk-wide")) {return Err("init-run requires identical pathways or neutral hierarchy extension".into());}
                model.enable_pathways(spec)?;
                upgraded=true;
            }
        }
        if memory.is_some_and(|enabled|enabled!=model.has_memory()) {return Err("init-run memory mode mismatch".into());}
        base_trained_bytes=model.trained_bytes;
        init_source=Some((checkpoint,epoch,hash::file(&previous_train)?));
        console::stage(&format!("Initializing from epoch {epoch}; prior exposure {}",console::size(base_trained_bytes)));
    }else{
        model=Model::new(config.clone())?;
        if let Some(spec)=pathways {model.enable_pathways(spec)?;}
        if model.has_memory() && memory==Some(false){return Err("selective retrieval conflicts with --memory off".into());}
        if memory==Some(true){model.enable_memory();}
        model.set_routing_interval(route)?;
    }
    if let Some(spec)=development {model.enable_development(spec)?;}
    let mut report = File::create(out.join("report.txt"))?;
    writeln!(report,"gpu_forward={resident_forward} calibrate_slow={calibrate_slow}")?;
    if let Some(d)=model.development(){
        writeln!(report,"initial_banks={} grow_bytes={} shared_bytes={} eligible_banks={}",d.initial_banks,d.grow_bytes,d.shared_bytes,model.eligible_banks())?;
    }
    writeln!(report,"shared_rate={} recurrent_rate={} head_rate={} router_rate={} balance_slow={balance_slow}",rates.shared,rates.recurrent,rates.head,rates.router)?;
    writeln!(report,"base_trained_bytes={base_trained_bytes}")?;
    if let Some((path,epoch,checksum))=init_source {writeln!(report,"init_source={:?} init_epoch={epoch} prior_train_sha256={checksum}",path)?;}
    writeln!(report,"pathways={} optimizer={optimizer} curriculum={curriculum} backend={backend} sequences={sequences} sequence_context={sequence_context} lr_scale={lr_scale} lr_reference_bytes={} effective_credit={effective_credit} update_bytes={} effective_lr={effective_lr} momentum_beta={momentum_beta} momentum_scale={momentum_scale} effective_momentum_beta={effective_beta}",model.pathways(),options.reference_bytes,effective_credit*sequences)?;
    writeln!(report,"warmup_bytes={} decay_bytes={} lr_floor={} adaptive_lr={} gpu_resident_heads={resident_heads} gpu_packed_gradients={packed_gradients}",schedule.warmup_bytes,schedule.decay_bytes,schedule.floor,schedule.adaptive)?;
    let baseline = bigram(&train, &valid);
    if reasoning_enabled {reasoning::audit(&train,&valid)?;}
    if references {
        if train.len()>8*1024*1024 {return Err("n-gram reference cap is 8 MiB of unique training data".into());}
        console::stage("Fitting byte n-gram references (orders 2 to 5)...");
        ngram::write_reference(&out,&train,&valid)?;
        budget(start,seconds)?;
    }
    if model.has_memory() {
        writeln!(report, "memory_objective=mixture_plus_vocabulary")?;
    }
    writeln!(report, "preset={preset} parameters={} groups={groups} active={active} width={width} chunk={} route_every={route} seed={} lr={lr} epochs={epochs} budget_seconds={seconds} credit_window={credit_window} future_word_weight={future_word_weight} memory={} upgraded={upgraded}", model.parameter_count(), model.config.chunk, model.config.seed, model.has_memory())?;
    writeln!(report, "train_bytes={} train_sha256={}\nvalidation_bytes={} validation_sha256={}\nbigram_bpb={baseline:.6}", train.len(), hash::file(&t)?, valid.len(), hash::file(&v)?)?;
    writeln!(report, "Exact overlap audit passed on selected bytes only; near duplicates and shorter unaligned passages are not excluded.")?;
    if start_epoch > 0 {
        writeln!(report, "best_epoch={best_epoch} best_bpb={best:.6} checkpoint=epoch-{best_epoch}.synthera")?;
        writeln!(report, "latest_epoch={start_epoch} adaptive_multiplier={}",schedule.initial_multiplier)?;
        report.flush()?;
    }
    console::stage("Evaluating initial model...");
    let initial = train::evaluate_with_progress(&mut model, &v, |_, _| budget(start, seconds))?;
    console::field("Parameters loaded",console::count(model.parameter_count() as u64));
    console::field("Initial validation BPB",format!("{:.6}",initial.bits_per_byte()));
    console::field("Bigram reference",format!("{baseline:.6}"));
    writeln!(report, "initial_bpb={:.6}", initial.bits_per_byte())?;
    report.flush()?;
    let mut csv = File::create(out.join("metrics.csv"))?;
    writeln!(csv, "epoch,trained_bytes,train_bpb,validation_bpb,validation_accuracy,train_bytes_per_second,validation_bytes_per_second,train_seconds,validation_seconds,train_cpu_seconds,validation_cpu_seconds,process_peak_rss_bytes")?;
    let mut efficiency = File::create(out.join("learning-efficiency.csv"))?;
    writeln!(efficiency,"epoch,trained_bytes,optimizer_updates,epoch_train_seconds,cumulative_train_seconds,validation_bpb,bpb_improvement,bpb_improvement_per_train_second,effective_lr,update_bytes")?;
    writeln!(efficiency,"{start_epoch},{},0,0,0,{:.6},0,0,{effective_lr},{}",model.trained_bytes,initial.bits_per_byte(),effective_credit*sequences)?;
    let mut plateau=ValidationPlateau{anchor:initial.bits_per_byte(),bad:0,multiplier:1.,floor:schedule.floor};
    if validation_guided {if let Some(dir)=flags.get("--resume-dir") {
        let prior_report=fs::read_to_string(Path::new(dir).join("report.txt"))?;
        if prior_report.lines().any(|line|fields(line).get("adaptive_mode").copied()==Some("validation")) {
        if let Some(line)=prior_report.lines().rev().find(|line|fields(line).contains_key("validation_anchor")) {
            let values=fields(line);
            plateau.anchor=values.get("validation_anchor").ok_or("missing validation anchor")?.parse()?;
            plateau.bad=values.get("validation_bad").ok_or("missing validation patience")?.parse()?;
            plateau.multiplier=values.get("validation_multiplier").ok_or("missing validation multiplier")?.parse()?;
            if !plateau.anchor.is_finite() || plateau.bad>1 || !(schedule.floor..=1.).contains(&plateau.multiplier){return Err("invalid validation schedule state".into());}
        }
    }}}
    writeln!(report,"adaptive_mode={adaptive_mode} validation_anchor={} validation_bad={} validation_multiplier={}",plateau.anchor,plateau.bad,plateau.multiplier)?;
    let mut schedule_csv=File::create(out.join("schedule.csv"))?;
    writeln!(schedule_csv,"epoch,trained_bytes,final_lr,adaptive_multiplier,adaptive_reductions,next_validation_multiplier")?;
    let mut cumulative_train=0.0f64;
    let mut cumulative_updates=0u64;
    let mut semantics = File::create(out.join("semantic.csv"))?;
    writeln!(semantics, "epoch,correct,questions,paired_correct,pairs,mean_log_margin")?;
    writeln!(semantics, "{start_epoch},{}", semantic::report(&model))?;
    semantics.flush()?;
    let mut contexts = File::create(out.join("context.csv"))?;
    writeln!(contexts, "{}", context::HEADER)?;
    context::report(&model, &valid, start_epoch, &mut contexts, || budget(start, seconds))?;
    let hierarchical=model.pathways().split(',').any(|s|matches!(s,"hierarchy"|"hierarchy-fixed"|"hierarchy-hard"|"chunk"|"chunk-fixed"|"chunk-local"|"chunk-ordered"|"chunk-integrated"|"chunk-semantic"|"chunk-stable"|"chunk-wide"));
    let banked=model.pathways().split(',').any(|s|s=="banked");
    if hierarchical || banked {hierarchy_report(&model,&valid,start_epoch,&out,||budget(start,seconds))?;}
    let mut latest_epoch = start_epoch;
    let mut previous_loss=initial.bits_per_byte();
    let end_epoch = start_epoch.checked_add(u64::from(epochs)).ok_or("epoch overflow")?;
    for epoch in start_epoch + 1..=end_epoch {
        console::heading(&format!("EPOCH {epoch} / {end_epoch}"));
        console::stage("Training...");
        let mut progress=console::Progress::new();
        let before = train::process_cpu_time();
        let learning=train::Learning{credit:credit_window, auxiliary:future_word_weight, momentum:optimizer!="sgd"};
        let train_clock=Instant::now();
        let mut updates=0;
        let mut final_lr=effective_lr;
        let mut multiplier=options.schedule.initial_multiplier;
        let mut reductions=0;
        let mut last_banks=None;
        let observe = |current: &Model, event: TrainingEvent| -> Result<()> {
            budget(start, seconds)?;
            if current.development().is_some() && last_banks!=Some(current.eligible_banks()){
                last_banks=Some(current.eligible_banks());
                writeln!(report,"development_bytes={} eligible_banks={}",current.trained_bytes,current.eligible_banks())?;
            }
            if let TrainingEvent::Progress(ref s)=event {progress.update(s);}
            if let TrainingEvent::EpochCompleted(s) = event {
                updates=s.optimizer_steps;
                final_lr=s.effective_learning_rate;
                multiplier=s.adaptive_multiplier;
                reductions=s.adaptive_reductions;
                console::training(&s);
            }
            Ok(())
        };
        let sparse = optimizer == "sparse-momentum";
        let stage_lr=lr*if validation_guided{plateau.multiplier}else{1.};
        let fit = train::train_observed_batch_options(&mut model, &t, 1, stage_lr, learning,
            sparse, device, options, observe)?;
        let train_wall=train_clock.elapsed().as_secs_f64();
        options.schedule.initial_multiplier=multiplier;
        cumulative_train+=train_wall;
        cumulative_updates+=updates;
        let fitted = train::process_cpu_time();
        console::stage("Evaluating held out text...");
        let score = train::evaluate_with_progress(&mut model, &v, |_, _| budget(start, seconds))?;
        let evaluated = train::process_cpu_time();
        let peak = train::estimated_peak_rss_bytes().map(|n| n.to_string()).unwrap_or_default();
        let loss = score.bits_per_byte();
        if !loss.is_finite() { return Err("nonfinite validation loss".into()); }
        writeln!(csv, "{epoch},{},{:.6},{loss:.6},{:.6},{:.2},{:.2},{:.6},{:.6},{},{},{peak}",
            model.trained_bytes, fit.bits_per_byte(), score.accuracy(),
            fit.bytes_per_second(), score.bytes_per_second(),
            fit.elapsed.as_secs_f64(), score.elapsed.as_secs_f64(),
            cpu_seconds(before, fitted), cpu_seconds(fitted, evaluated))?;
        csv.flush()?;
        let improvement=initial.bits_per_byte()-loss;
        writeln!(efficiency,"{epoch},{},{cumulative_updates},{train_wall:.6},{cumulative_train:.6},{loss:.6},{improvement:.6},{:.6},{final_lr},{}",
            model.trained_bytes,improvement/cumulative_train.max(1e-9),effective_credit*sequences)?;
        efficiency.flush()?;
        if validation_guided && plateau.observe(loss){
            console::field("Validation LR",format!("plateau; next multiplier {:.6}",plateau.multiplier));
        }
        writeln!(schedule_csv,"{epoch},{},{final_lr},{multiplier},{reductions},{}",model.trained_bytes,plateau.multiplier)?;
        schedule_csv.flush()?;
        let semantic_result = semantic::report(&model);
        writeln!(semantics, "{epoch},{semantic_result}")?;
        semantics.flush()?;
        console::validation(&score,previous_loss,baseline,loss<best);
        previous_loss=loss;
        console::semantic(&semantic_result);
        console::field("Peak process RAM",if peak.is_empty() {"unavailable".into()}else{peak.parse::<u64>().map(console::size).unwrap_or_else(|_|"unavailable".into())});
        console::stage("Testing context dependence...");
        context::report(&model, &valid, epoch, &mut contexts, || budget(start, seconds))?;
        if hierarchical || banked {hierarchy_report(&model,&valid,epoch,&out,||budget(start,seconds))?;}
        if reasoning_enabled {
            console::stage("Evaluating 120 paired reasoning contrasts...");
            let wins=reasoning::report(&model,File::create(out.join(format!("reasoning-{epoch}.csv")))?,||budget(start,seconds))?;
            console::field("Reasoning pairs",format!("{} / 120",wins.iter().sum::<usize>()));
        }
        budget(start, seconds)?;
        let path = out.join(format!("epoch-{epoch}.synthera"));
        console::stage(&format!("Saving checkpoint: {}",path.display()));
        model.save(&path)?;
        let old_latest = latest_epoch;
        let old_best = best_epoch;
        latest_epoch = epoch;
        let improved = loss < best;
        if improved {
            best = loss;
            best_epoch = epoch;
            writeln!(report, "best_epoch={epoch} best_bpb={best:.6} checkpoint=epoch-{epoch}.synthera")?;
        }
        writeln!(report, "latest_epoch={epoch} adaptive_multiplier={multiplier} validation_anchor={} validation_bad={} validation_multiplier={}",plateau.anchor,plateau.bad,plateau.multiplier)?;
        report.flush()?;
        // Preserve only the latest and best checkpoint; never overwrite one.
        for old in [old_latest, old_best] {
            if old != 0 && old != latest_epoch && old != best_epoch {
                let stale = out.join(format!("epoch-{old}.synthera"));
                if stale.exists() { fs::remove_file(stale)?; }
            }
        }
        if improved && samples_enabled {
            console::stage("Generating language samples...");
            let mut lazy = LazyModel::load(&path, groups.min(64))?;
            let mut samples = File::create(out.join(format!("samples-{epoch}.txt")))?;
            for (i, prompt) in PROMPTS.iter().enumerate() {
                budget(start, seconds)?;
                if contains(&train, prompt.as_bytes()) || contains(&valid, prompt.as_bytes()) {
                    writeln!(samples, "SKIPPED overlapping prompt: {prompt}")?;
                    continue;
                }
                let bytes = train::generate(&mut lazy, prompt.as_bytes(), 256, 0.8, 42 + i as u64)?;
                let valid_utf8 = std::str::from_utf8(&bytes).is_ok();
                let copied = copied_windows(&train, &bytes);
                writeln!(samples, "prompt={prompt}\nvalid_utf8={valid_utf8} copied_32byte_windows={copied}/{}\ncontinuation={:?}\n", bytes.len().saturating_sub(31), String::from_utf8_lossy(&bytes))?;
            }
        }
        console::field("Checkpoint",if improved {"saved (new best)"}else{"saved (latest)"});
        console::field("Run elapsed",console::duration(start.elapsed()));
    }
    writeln!(report, "selected={} beats_bigram={} improvement_over_initial={:.6}\nManual review required: grammaticality, coherence, originality and prompt relevance. BPB alone does not establish intelligence.", out.join(format!("epoch-{best_epoch}.synthera")).display(), best < baseline, initial.bits_per_byte() - best)?;
    console::heading("TRAINING COMPLETE");
    console::field("Best epoch",best_epoch);
    console::field("Best validation BPB",format!("{best:.6}"));
    console::field("Improvement vs bigram",format!("{:+.2}%",100.*(baseline-best)/baseline.max(1e-9)));
    console::field("Total training time",console::duration(Duration::from_secs_f64(cumulative_train)));
    console::field("Total elapsed",console::duration(start.elapsed()));
    console::field("Selected checkpoint",out.join(format!("epoch-{best_epoch}.synthera")).display());
    console::field("Results",out.display());
    Ok(())
}

struct ValidationPlateau {anchor:f64,bad:u32,multiplier:f32,floor:f32}
impl ValidationPlateau {
    fn observe(&mut self,loss:f64)->bool{
        if loss<self.anchor-0.005 {self.anchor=loss;self.bad=0;return false;}
        self.bad+=1;
        if self.bad<2{return false;}
        self.bad=0;
        let next=(self.multiplier*0.5).max(self.floor);
        let changed=next<self.multiplier;self.multiplier=next;
        changed
    }
}
#[cfg(test)]
#[test]
fn validation_plateau_waits_for_two_epochs(){
    let mut p=ValidationPlateau{anchor:3.,bad:0,multiplier:1.,floor:0.1};
    assert!(!p.observe(2.9));assert!(!p.observe(2.899));
    assert!(!p.observe(2.88));assert!(!p.observe(2.88));
    assert!(p.observe(2.9));assert_eq!(p.multiplier,0.5);
}
fn hierarchy_report(model:&Model,valid:&[u8],epoch:u64,out:&Path,check:impl Fn()->Result<()>)->Result<()> {
    let mut session=model.session();
    let mut group_counts=vec![0u64;model.config.groups];
    let mut input=START;
    for (i,&byte) in valid.iter().enumerate(){
        if i%256==0 {check()?;}
        let p=model.predict(&mut session,input);
        for &g in session.active_groups(){group_counts[g]+=1;}
        session.observe(&p,byte);
        input=u16::from(byte);
    }
    let updates=group_counts.iter().sum::<u64>();
    let total=updates.max(1);
    let banks=model.config.groups.div_ceil(64);
    let mut bank_counts=vec![0u64;banks];
    for (g,&n) in group_counts.iter().enumerate(){bank_counts[((g+1)*banks-1)/model.config.groups]+=n;}
    let active=group_counts.iter().filter(|&&n|n>0).count();
    let entropy=bank_counts.iter().filter(|&&n|n>0).map(|&n|{let p=n as f64/total as f64;-p*p.ln()}).sum::<f64>();
    let largest=bank_counts.iter().copied().max().unwrap_or(0) as f64/total as f64;
    let mut summary=fs::OpenOptions::new().create(true).append(true).open(out.join("routing.csv"))?;
    if summary.metadata()?.len()==0{writeln!(summary,"epoch,group_updates,active_groups,total_groups,active_banks,total_banks,effective_banks,max_bank_share")?;}
    let effective=if updates==0{0.}else{entropy.exp()};
    let mut costs=fs::OpenOptions::new().create(true).append(true).open(out.join("population-cost.csv"))?;
    if costs.metadata()?.len()==0 {
        writeln!(costs,"epoch,trained_bytes,stored_parameters,eligible_banks,updates_per_byte,local_parameters_per_byte,local_head_parameters_per_byte")?;
    }
    let per_byte=updates as f64/valid.len().max(1) as f64;
    // Count one embedding row, eight recurrent coefficients per lane
    // and the full vocabulary projection for each selected group.
    let lanes=per_byte*model.config.width as f64;
    writeln!(costs,"{epoch},{},{},{},{per_byte:.6},{:.3},{:.3}",model.trained_bytes,
        model.parameter_count(),model.eligible_banks(),lanes*265.,lanes*256.)?;
    writeln!(summary,"{epoch},{updates},{active},{},{},{banks},{effective:.6},{largest:.8}",model.config.groups,bank_counts.iter().filter(|&&n|n>0).count())?;
    let mut group_detail=File::create(out.join(format!("group-usage-{epoch}.csv")))?;
    writeln!(group_detail,"group,bank,group_updates,share")?;
    for (g,n) in group_counts.into_iter().enumerate(){writeln!(group_detail,"{g},{},{n},{:.8}",((g+1)*banks-1)/model.config.groups,n as f64/total as f64)?;}
    let mut detail=File::create(out.join(format!("bank-usage-{epoch}.csv")))?;
    writeln!(detail,"bank,group_updates,share")?;
    for (bank,n) in bank_counts.into_iter().enumerate(){writeln!(detail,"{bank},{n},{:.8}",n as f64/total as f64)?;}
    console::field("Routing utilization",format!("{active}/{} groups | {:.2}/{banks} effective banks",model.config.groups,effective));
    let (steps,sums,hard)=session.hierarchy_statistics();
    if steps==0{return Ok(());}
    let chunk_mode=model.pathways().split(',').any(|s|matches!(s,"chunk"|"chunk-fixed"|"chunk-local"|"chunk-ordered"|"chunk-integrated"|"chunk-semantic"|"chunk-stable"|"chunk-wide"));
    let decisions=if chunk_mode {session.chunk_decisions()}else{[steps;2]};
    let (wide_steps,wide_decisions,wide_events)=session.wide_chunk_statistics();
    if wide_steps>0 {
        let mut csv=fs::OpenOptions::new().create(true).append(true).open(out.join("wide-events.csv"))?;
        if csv.metadata()?.len()==0{writeln!(csv,"epoch,bytes,medium_decisions,slow_decisions,medium_events,slow_events")?;}
        writeln!(csv,"{epoch},{wide_steps},{},{},{},{}",wide_decisions[0],wide_decisions[1],wide_events[0],wide_events[1])?;
    }
    let means=std::array::from_fn::<_,2,_>(|k|sums[k]/decisions[k].max(1) as f64);
    let file=out.join("hierarchy.csv");
    let new=!file.exists();
    let mut csv=fs::OpenOptions::new().create(true).append(true).open(file)?;
    if new {writeln!(csv,"epoch,bytes,mean_medium_gate,mean_slow_gate,medium_events_or_thresholds,slow_events_or_thresholds")?;}
    writeln!(csv,"{epoch},{steps},{:.8},{:.8},{},{}",means[0],means[1],hard[0],hard[1])?;
    console::field("Hierarchy gates",format!("medium {:.4} / slow {:.4}",means[0],means[1]));
    if chunk_mode {
        let file=out.join("chunk-events.csv");let new=!file.exists();
        let mut csv=fs::OpenOptions::new().create(true).append(true).open(file)?;
        if new {writeln!(csv,"epoch,bytes,medium_decisions,slow_decisions,medium_events,slow_events,medium_events_per_byte,slow_events_per_byte,mean_medium_probability,mean_slow_probability,slow_events_per_medium")?;}
        writeln!(csv,"{epoch},{steps},{},{},{},{},{:.8},{:.8},{:.8},{:.8},{:.8}",decisions[0],decisions[1],hard[0],hard[1],hard[0] as f64/steps as f64,hard[1] as f64/steps as f64,means[0],means[1],hard[1] as f64/hard[0].max(1) as f64)?;
    }
    if model.pathways().split(',').any(|s|matches!(s,"hierarchy-hard"|"chunk"|"chunk-fixed"|"chunk-ordered"|"chunk-integrated"|"chunk-semantic"|"chunk-stable"|"chunk-wide")) {
        console::field("Discrete state updates",format!("medium {:.2}% / slow {:.2}%",100.*hard[0] as f64/steps as f64,100.*hard[1] as f64/steps as f64));
    }
    Ok(())
}

fn main() {
    if let Err(err) = run(&env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("synthera-language: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn baseline_learns_transitions() {
        assert!(bigram(&b"ab".repeat(1024), &b"ab".repeat(32)) < 1.0);
        assert_eq!(bigram(b"", b"abc"), 8.0);
    }
    #[test]
    fn detects_prompt_overlap() {
        assert!(contains(b"one two three", b"two"));
        assert!(!contains(b"one two three", b"four"));
        assert!(!contains(b"one", b""));
    }
    #[test]
    fn resume_matches_uninterrupted_and_rejects_changed_corpus() -> Result<()> {
        let root = env::temp_dir().join(format!("synthera-language-resume-{}", std::process::id()));
        fs::create_dir(&root)?;
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
        }
        let _cleanup = Cleanup(root.clone());
        let train = root.join("train.txt");
        let valid = root.join("valid.txt");
        fs::write(&train, b"a cat sat on a mat.\na dog ran in the sun.\n".repeat(5))?;
        fs::write(&valid, b"the cat ran to the tree.\n")?;
        let execute = |name: &str, epochs: &str, prior: Option<&Path>, memory: Option<&str>| -> Result<()> {
            let mut args = vec![
                "--train".into(), train.to_string_lossy().into_owned(),
                "--valid".into(), valid.to_string_lossy().into_owned(),
                "--out".into(), root.join(name).to_string_lossy().into_owned(),
                "--epochs".into(), epochs.into(),
                "--train-kib".into(), "1".into(),
                "--valid-kib".into(), "1".into(),
            ];
            if let Some(p) = prior {
                args.extend(["--resume-dir".into(), p.to_string_lossy().into_owned()]);
            }
            if let Some(mode) = memory { args.extend(["--memory".into(), mode.into()]); }
            run(&args)
        };
        execute("whole", "3", None, None)?;
        let metrics = fs::read_to_string(root.join("whole/metrics.csv"))?;
        for row in metrics.lines().skip(1) {
            let columns: Vec<_> = row.split(',').collect();
            assert_eq!(columns.len(), 12);
            assert!(columns[7].parse::<f64>()? > 0.0 && columns[8].parse::<f64>()? > 0.0);
            if cfg!(windows) {
                assert!(columns[9].parse::<f64>()? >= 0.0 && columns[10].parse::<f64>()? >= 0.0);
                assert!(columns[11].parse::<u64>()? > 0);
            }
        }
        execute("first", "2", None, None)?;
        execute("resumed", "1", Some(&root.join("first")), None)?;
        assert_eq!(
            fs::read(root.join("whole/epoch-3.synthera"))?,
            fs::read(root.join("resumed/epoch-3.synthera"))?
        );
        let report = fs::read_to_string(root.join("resumed/report.txt"))?;
        assert_eq!(epoch_entry(&report, "latest_epoch")?, 3);
        let best = epoch_entry(&report, "best_epoch")?;
        assert!(root.join(format!("resumed/epoch-{best}.synthera")).is_file());
        execute("upgrade", "1", Some(&root.join("first")), Some("on"))?;
        assert!(Model::load(&root.join("upgrade/epoch-3.synthera"))?.has_memory());
        assert!(!Model::load(&root.join("first/epoch-2.synthera"))?.has_memory());
        execute("continued", "1", Some(&root.join("upgrade")), None)?;
        let err = execute("downgrade", "1", Some(&root.join("upgrade")), Some("off")).unwrap_err();
        assert!(err.to_string().contains("memory configuration mismatch"));
        fs::write(&train, b"changed training text\n")?;
        let err = execute("mismatch", "1", Some(&root.join("resumed")), None).unwrap_err();
        assert!(err.to_string().contains("train_sha256 mismatch"));
        Ok(())
    }

    #[test]
    fn initialize_new_data_and_resume_retains_prior_exposure() -> Result<()> {
        let root=env::temp_dir().join(format!("synthera-language-init-{}",std::process::id()));
        fs::create_dir(&root)?;
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {fn drop(&mut self){let _=fs::remove_dir_all(&self.0);}}
        let _cleanup=Cleanup(root.clone());
        let old=root.join("old.txt");let new=root.join("new.txt");let valid=root.join("valid.txt");
        fs::write(&old,b"the river flows past the town.\n".repeat(5))?;
        fs::write(&new,b"a stone fell from the bridge.\n".repeat(7))?;
        fs::write(&valid,b"water moved beneath the old bridge.\n")?;
        let execute=|data:&Path,name:&str,prior:Option<(&str,&Path)>|->Result<()> {
            let mut args=vec!["--train".into(),data.to_string_lossy().into_owned(),
                "--valid".into(),valid.to_string_lossy().into_owned(),"--out".into(),
                root.join(name).to_string_lossy().into_owned(),"--epochs".into(),"1".into(),
                "--train-kib".into(),"1".into(),"--valid-kib".into(),"1".into(),"--samples".into(),"off".into()];
            if let Some((flag,path))=prior {args.extend([flag.into(),path.to_string_lossy().into_owned()]);}
            run(&args)
        };
        execute(&old,"first",None)?;
        execute(&new,"stage",Some(("--init-run",&root.join("first"))))?;
        let prior=old.metadata()?.len();let added=new.metadata()?.len();
        let report=fs::read_to_string(root.join("stage/report.txt"))?;
        assert_eq!(report_value(&report,"base_trained_bytes")?.parse::<u64>()?,prior);
        assert_eq!(Model::load(&root.join("stage/epoch-1.synthera"))?.trained_bytes,prior+added);
        execute(&new,"continued",Some(("--resume-dir",&root.join("stage"))))?;
        assert_eq!(Model::load(&root.join("continued/epoch-2.synthera"))?.trained_bytes,prior+2*added);
        assert!(root.join("first/epoch-1.synthera").is_file());
        Ok(())
    }

    #[test]
    fn copied_passage_count_matches_naive_reference() {
        let train = b"abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz";
        let output = b"abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyzXYZ";
        assert_eq!(copied_windows(train, output),
            output.windows(32).filter(|w| contains(train, w)).count());
        assert_eq!(copied_windows(train, b"short"), 0);
    }

    #[test]
    fn auxiliary_training_changes_weights_and_resumes_exactly() -> Result<()> {
        let root = env::temp_dir().join(format!("synthera-aux-resume-{}", std::process::id()));
        fs::create_dir(&root)?;
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
        }
        let _cleanup = Cleanup(root.clone());
        let input = root.join("train.txt");
        fs::write(&input, b"red apple and green pear. the child likes fruit.\n".repeat(10))?;
        let config = Config { groups: 2, active: 2, width: 4, chunk: 64, seed: 73 };
        let mut baseline = Model::new(config.clone())?;
        let mut whole = baseline.clone();
        let mut split = baseline.clone();
        train::train_with_learning_options(&mut baseline, &input, 2, 0.04, 128, 0.0, |_| Ok(()))?;
        train::train_with_learning_options(&mut whole, &input, 2, 0.04, 128, 0.3, |_| Ok(()))?;
        train::train_with_learning_options(&mut split, &input, 1, 0.04, 128, 0.3, |_| Ok(()))?;
        split.save(&root.join("split.synthera"))?;
        let mut split = Model::load(&root.join("split.synthera"))?;
        train::train_with_learning_options(&mut split, &input, 1, 0.04, 128, 0.3, |_| Ok(()))?;
        baseline.save(&root.join("baseline.synthera"))?;
        whole.save(&root.join("whole.synthera"))?;
        split.save(&root.join("continued.synthera"))?;
        let expected = fs::read(root.join("whole.synthera"))?;
        assert_ne!(expected, fs::read(root.join("baseline.synthera"))?);
        assert_eq!(expected, fs::read(root.join("continued.synthera"))?);
        Ok(())
    }

}
