#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]
//! Synthera Studio: native, Rust-only training and research desktop.
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

use eframe::egui;
use synthera::corpus::{prepare, DownloadOptions};
use synthera::model::{Config, LazyModel, Model};
use synthera::train::{
    active_fraction, evaluate_with_progress, generate, train_with_progress, Metrics,
};
use synthera::Result;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page { Data, Models, Train, Evaluate, Benchmark, Generate }

impl Page {
    const ALL: [Self; 6] = [Self::Data, Self::Models, Self::Train, Self::Evaluate, Self::Benchmark, Self::Generate];
    fn label(self) -> &'static str {
        match self {
            Self::Data => "Datasets",
            Self::Models => "Models",
            Self::Train => "Training",
            Self::Evaluate => "Evaluation",
            Self::Benchmark => "Benchmarks",
            Self::Generate => "Generation",
        }
    }
    fn description(self) -> &'static str {
        match self {
            Self::Data => "Download reproducible public corpora with isolated held-out splits.",
            Self::Models => "Create and inspect portable SESF checkpoints.",
            Self::Train => "Train new parameters or continue from an existing checkpoint.",
            Self::Evaluate => "Measure held-out bits per byte and next-byte accuracy.",
            Self::Benchmark => "Compare sparse and all-group execution at identical parameter count.",
            Self::Generate => "Sample text from the trained recurrent model.",
        }
    }
}

enum Message {
    Log(String),
    Progress(f32),
    Generated(String),
    Finished(std::result::Result<String, String>),
}

struct Job {
    inbox: mpsc::Receiver<Message>,
    cancel: Arc<AtomicBool>,
    name: String,
    cancellable: bool,
}

struct Studio {
    page: Page,
    dataset: usize,
    sample: bool,
    sample_mib: u32,
    data_dir: String,
    train_dir: String,
    validation_dir: String,
    source_model: String,
    trained_model: String,
    seed: u64,
    groups: usize,
    active: usize,
    width: usize,
    chunk: usize,
    epochs: u32,
    lr: f32,
    benchmark_csv: String,
    prompt: String,
    bytes: usize,
    temperature: f32,
    output: String,
    logs: Vec<String>,
    progress: f32,
    job: Option<Job>,
    status: String,
}

impl Default for Studio {
    fn default() -> Self {
        Self {
            page: Page::Data, dataset: 0, sample: true, sample_mib: 16,
            data_dir: "data".into(), train_dir: "data/train".into(),
            validation_dir: "data/validation".into(),
            source_model: "seed.synthera".into(), trained_model: "trained.synthera".into(),
            seed: 73, groups: 8, active: 2, width: 32, chunk: 32,
            epochs: 1, lr: 0.04, benchmark_csv: "benchmark.csv".into(),
            prompt: "Once upon a time".into(), bytes: 128, temperature: 0.8,
            output: String::new(), logs: Vec::new(),
            progress: 0.0, job: None, status: "Ready".into(),
        }
    }
}

fn measurements(stats: &Metrics) -> String {
    format!(
        "{} bytes  |  {:.4} bits/byte  |  {:.2}% accuracy  |  {:.1} bytes/s  |  {:.2}s",
        stats.bytes, stats.bits_per_byte(), stats.accuracy() * 100.0,
        stats.bytes_per_second(), stats.elapsed.as_secs_f64()
    )
}

fn send(tx: &mpsc::Sender<Message>, msg: Message) { let _ = tx.send(msg); }

fn progress(
    done: u64, total: u64, tx: &mpsc::Sender<Message>,
    cancel: &Arc<AtomicBool>, offset: f32, span: f32,
) -> Result<()> {
    if cancel.load(Ordering::Relaxed) { return Err("Operation cancelled".into()); }
    send(tx, Message::Progress(offset + span * (done as f32 / total.max(1) as f32)));
    Ok(())
}

impl Studio {
    fn config(&self) -> Config {
        Config {
            groups: self.groups, active: self.active,
            width: self.width, chunk: self.chunk, seed: self.seed,
        }
    }

    fn launch(
        &mut self, ctx: &egui::Context, label: &str, cancellable: bool,
        task: impl FnOnce(mpsc::Sender<Message>, Arc<AtomicBool>) -> Result<String> + Send + 'static,
    ) {
        if self.job.is_some() { return; }
        self.logs.clear();
        self.progress = 0.0;
        self.status = format!("{label} in progress");
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let context = ctx.clone();
        thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || task(tx.clone(), worker_cancel)
            ));
            let outcome = match result {
                Ok(Ok(value)) => Ok(value),
                Ok(Err(error)) => Err(error.to_string()),
                Err(_) => Err("Background task panicked".into()),
            };
            send(&tx, Message::Finished(outcome));
            context.request_repaint();
        });
        self.job = Some(Job { inbox: rx, cancel, name: label.into(), cancellable });
    }

    fn collect(&mut self) {
        let mut finished = false;
        if let Some(job) = &self.job {
            while let Ok(message) = job.inbox.try_recv() {
                match message {
                    Message::Log(line) => {
                        self.logs.push(line);
                        if self.logs.len() > 400 { self.logs.drain(..100); }
                    }
                    Message::Progress(value) => self.progress = value.clamp(0.0, 1.0),
                    Message::Generated(value) => self.output = value,
                    Message::Finished(result) => {
                        finished = true;
                        match result {
                            Ok(value) => {
                                self.status = "Completed".into();
                                self.logs.push(value);
                                self.progress = 1.0;
                            }
                            Err(error) => {
                                self.status = format!("Failed: {error}");
                                self.logs.push(format!("ERROR: {error}"));
                            }
                        }
                    }
                }
            }
        }
        if finished { self.job = None; }
    }

    fn start_download(&mut self, ctx: &egui::Context) {
        let dataset = ["wikitext103", "tinystories", "all", "wikitext2"][self.dataset];
        let options = DownloadOptions {
            dataset: dataset.into(), directory: self.data_dir.clone().into(),
            max_train_mib: self.sample.then_some(self.sample_mib as u64),
        };
        self.launch(ctx, "Download", false, move |tx, _| {
            prepare(&options, |line| send(&tx, Message::Log(line.into())))?;
            Ok("Dataset downloads completed and verified".into())
        });
    }

    fn start_init(&mut self, ctx: &egui::Context) {
        let config = self.config();
        let path = PathBuf::from(&self.source_model);
        self.launch(ctx, "Create model", false, move |_, _| {
            let model = Model::new(config)?;
            model.save(&path)?;
            Ok(format!("Created {}  |  {} parameters",
                path.display(), model.config.parameter_count()))
        });
    }

    fn start_inspect(&mut self, ctx: &egui::Context) {
        let path = PathBuf::from(&self.source_model);
        self.launch(ctx, "Inspect model", false, move |_, _| {
            let model = LazyModel::load(&path, 1)?;
            Ok(format!(
                "{}  |  groups {} / active {} / width {} / chunk {}  |  parameters {}  |  trained bytes {}  |  {:.2} MiB",
                path.display(), model.config.groups, model.config.active, model.config.width,
                model.config.chunk, model.config.parameter_count(), model.trained_bytes,
                model.file_bytes as f64 / (1024.0 * 1024.0)))
        });
    }

    fn start_training(&mut self, ctx: &egui::Context) {
        let source = PathBuf::from(&self.source_model);
        let dest = PathBuf::from(&self.trained_model);
        let corpus = PathBuf::from(&self.train_dir);
        let epochs = self.epochs;
        let lr = self.lr;
        self.launch(ctx, "Training", true, move |tx, cancel| {
            if dest.exists() { return Err("Output checkpoint already exists. Choose a new path.".into()); }
            let mut model = Model::load(&source)?;
            send(&tx, Message::Log(format!("Loaded {} parameters, training for {} epochs",
                model.config.parameter_count(), epochs)));
            let stats = train_with_progress(&mut model, &corpus, epochs, lr,
                |done, total| progress(done, total, &tx, &cancel, 0.0, 0.98))?;
            if cancel.load(Ordering::Relaxed) { return Err("Operation cancelled".into()); }
            model.save(&dest)?;
            Ok(format!("Saved {}  |  {}", dest.display(), measurements(&stats)))
        });
    }

    fn start_evaluation(&mut self, ctx: &egui::Context) {
        let model_path = PathBuf::from(&self.trained_model);
        let corpus = PathBuf::from(&self.validation_dir);
        self.launch(ctx, "Held-out evaluation", true, move |tx, cancel| {
            let probe = LazyModel::load(&model_path, 1)?;
            let mut model = LazyModel::load(&model_path, probe.config.active)?;
            let stats = evaluate_with_progress(&mut model, &corpus,
                |done, total| progress(done, total, &tx, &cancel, 0.0, 1.0))?;
            Ok(format!("Held-out: {}  |  resident groups {}/{}",
                measurements(&stats), model.resident_groups(), model.config.groups))
        });
    }

    fn start_benchmark(&mut self, ctx: &egui::Context) {
        let base = self.config();
        let corpus = PathBuf::from(&self.train_dir);
        let heldout = PathBuf::from(&self.validation_dir);
        let epochs = self.epochs;
        let lr = self.lr;
        let csv = PathBuf::from(&self.benchmark_csv);
        self.launch(ctx, "Benchmark", true, move |tx, cancel| {
            base.validate()?;
            if corpus == heldout { return Err("Train and validation paths must differ".into()); }
            if csv.exists() { return Err("Benchmark CSV already exists. Choose a new path.".into()); }
            let mut rows = Vec::new();
            for (index, (name, active)) in [
                ("sesf_sparse", base.active), ("sesf_all_groups", base.groups)
            ].into_iter().enumerate() {
                let mut config = base.clone();
                config.active = active;
                let mut model = Model::new(config.clone())?;
                send(&tx, Message::Log(format!("Training {name}")));
                let trained = train_with_progress(&mut model, &corpus, epochs, lr,
                    |done, total| progress(done, total, &tx, &cancel,
                        index as f32 * 0.5, 0.35))?;
                send(&tx, Message::Log(format!("Evaluating {name}")));
                let evaluated = evaluate_with_progress(&mut model, &heldout,
                    |done, total| progress(done, total, &tx, &cancel,
                        index as f32 * 0.5 + 0.35, 0.15))?;
                send(&tx, Message::Log(format!("{name}: {}", measurements(&evaluated))));
                rows.push((name, config, trained, evaluated));
            }
            if cancel.load(Ordering::Relaxed) { return Err("Operation cancelled".into()); }
            let mut file = OpenOptions::new().write(true).create_new(true).open(&csv)?;
            writeln!(file, "architecture,parameters,groups,active,active_fraction,train_bytes,train_seconds,train_bytes_per_second,heldout_bytes,heldout_bits_per_byte,heldout_accuracy,eval_seconds,eval_bytes_per_second")?;
            for (name, config, train, eval) in rows {
                writeln!(file,
                    "{},{},{},{},{:.6},{},{:.6},{:.3},{},{:.6},{:.6},{:.6},{:.3}",
                    name, config.parameter_count(), config.groups, config.active,
                    active_fraction(&config), train.bytes, train.elapsed.as_secs_f64(),
                    train.bytes_per_second(), eval.bytes, eval.bits_per_byte(),
                    eval.accuracy(), eval.elapsed.as_secs_f64(), eval.bytes_per_second())?;
            }
            Ok(format!("Benchmark saved to {}", csv.display()))
        });
    }

    fn start_generate(&mut self, ctx: &egui::Context) {
        let path = PathBuf::from(&self.trained_model);
        let prompt = self.prompt.clone();
        let length = self.bytes;
        let temperature = self.temperature;
        let seed = self.seed;
        self.output.clear();
        self.launch(ctx, "Generation", false, move |tx, _| {
            let probe = LazyModel::load(&path, 1)?;
            let mut model = LazyModel::load(&path, probe.config.active)?;
            let bytes = generate(&mut model, prompt.as_bytes(), length, temperature, seed)?;
            let text = format!("{prompt}{}", String::from_utf8_lossy(&bytes));
            send(&tx, Message::Generated(text));
            Ok(format!("Generated {} bytes", length))
        });
    }

    fn path(ui: &mut egui::Ui, label: &str, value: &mut String) {
        ui.horizontal(|ui| {
            ui.label(label);
            ui.add_sized([ui.available_width().min(520.0), 26.0],
                egui::TextEdit::singleline(value));
        });
    }

    fn dataset_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Training corpora");
        ui.label("Public datasets downloaded locally. No Python, paid service, or account required.");
        ui.add_space(10.0);
        egui::ComboBox::from_label("Corpus")
            .selected_text(["WikiText 103 Raw · Wikipedia", "TinyStories V2 · synthetic stories",
                "Both large datasets", "WikiText 2 Raw · quick test"][self.dataset])
            .show_ui(ui, |ui| {
                for (index, title) in [
                    "WikiText 103 Raw", "TinyStories V2 GPT-4", "Both large datasets", "WikiText 2 Raw",
                ].iter().enumerate() { ui.selectable_value(&mut self.dataset, index, *title); }
            });
        Self::path(ui, "Destination", &mut self.data_dir);
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.sample, "Limit each training corpus to");
            ui.add_enabled(self.sample, egui::DragValue::new(&mut self.sample_mib).range(1..=65_536).suffix(" MiB"));
        });
        ui.small("Validation and test splits remain complete. WikiText ZIP archives are downloaded in full.");
        ui.add_space(12.0);
        if ui.add_enabled(self.job.is_none(),
            egui::Button::new("Download selected corpus").min_size([220.0, 36.0].into())).clicked() {
            self.start_download(ctx);
        }
        ui.add_space(10.0);
        ui.hyperlink_to("Dataset provenance, splits and license information",
            "https://github.com/multicody10/Synthera/blob/main/data/README.md");
        ui.small("Existing verified downloads are reused. Partial transfers can resume.");
    }

    fn model_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Portable checkpoints");
        Self::path(ui, "Model path", &mut self.source_model);
        ui.separator();
        ui.label("New SESF model settings");
        egui::Grid::new("config").num_columns(4).spacing([16.0, 10.0]).show(ui, |ui| {
            ui.label("Groups"); ui.add(egui::DragValue::new(&mut self.groups).range(1..=256));
            ui.label("Active"); ui.add(egui::DragValue::new(&mut self.active).range(1..=self.groups));
            ui.end_row();
            ui.label("Width"); ui.add(egui::DragValue::new(&mut self.width).range(1..=4096));
            ui.label("Chunk"); ui.add(egui::DragValue::new(&mut self.chunk).range(1..=4096));
            ui.end_row();
            ui.label("Seed"); ui.add(egui::DragValue::new(&mut self.seed));
            ui.label("Parameters"); ui.label(self.config().parameter_count().to_string());
            ui.end_row();
        });
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if ui.add_enabled(self.job.is_none(), egui::Button::new("Create model")).clicked() {
                self.start_init(ctx);
            }
            if ui.add_enabled(self.job.is_none(), egui::Button::new("Inspect existing model")).clicked() {
                self.start_inspect(ctx);
            }
        });
        ui.small("Saving never overwrites an existing .synthera checkpoint.");
    }

    fn train_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Train / continue learning");
        Self::path(ui, "Input model", &mut self.source_model);
        Self::path(ui, "Training data", &mut self.train_dir);
        Self::path(ui, "Output model", &mut self.trained_model);
        ui.horizontal(|ui| {
            ui.label("Epochs");
            ui.add(egui::DragValue::new(&mut self.epochs).range(1..=100_000));
            ui.label("Learning rate");
            ui.add(egui::DragValue::new(&mut self.lr).speed(0.001).range(0.00001..=1.0));
        });
        ui.small("Causal next-byte training with truncated BPTT. Large datasets are slow on CPUs.");
        ui.add_space(12.0);
        if ui.add_enabled(self.job.is_none(), egui::Button::new("Start training")).clicked() {
            self.start_training(ctx);
        }
    }

    fn evaluation_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Held-out evaluation");
        Self::path(ui, "Trained model", &mut self.trained_model);
        Self::path(ui, "Validation data", &mut self.validation_dir);
        ui.small("Uses bounded lazy weight loading; measures cross-entropy and next-byte accuracy.");
        ui.add_space(12.0);
        if ui.add_enabled(self.job.is_none(), egui::Button::new("Evaluate")).clicked() {
            self.start_evaluation(ctx);
        }
    }

    fn benchmark_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Sparse versus all-group benchmark");
        Self::path(ui, "Train", &mut self.train_dir);
        Self::path(ui, "Held-out", &mut self.validation_dir);
        Self::path(ui, "CSV output", &mut self.benchmark_csv);
        ui.horizontal(|ui| {
            ui.label("Epochs"); ui.add(egui::DragValue::new(&mut self.epochs).range(1..=100_000));
            ui.label("Learning rate"); ui.add(egui::DragValue::new(&mut self.lr).speed(0.001).range(0.00001..=1.0));
        });
        ui.small(format!("Current architecture: {} groups, {} active, {} width. Same parameters in both runs.",
            self.groups, self.active, self.width));
        ui.small("Execution ablation only; not a Transformer or compute-matched benchmark.");
        ui.add_space(12.0);
        if ui.add_enabled(self.job.is_none(), egui::Button::new("Run benchmark")).clicked() {
            self.start_benchmark(ctx);
        }
    }

    fn generation_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Generate text");
        Self::path(ui, "Trained model", &mut self.trained_model);
        ui.label("Prompt");
        ui.add_sized([ui.available_width(), 70.0], egui::TextEdit::multiline(&mut self.prompt));
        ui.horizontal(|ui| {
            ui.label("Bytes"); ui.add(egui::DragValue::new(&mut self.bytes).range(1..=65_536));
            ui.label("Temperature"); ui.add(egui::Slider::new(&mut self.temperature, 0.0..=2.0));
        });
        if ui.add_enabled(self.job.is_none(), egui::Button::new("Generate")).clicked() {
            self.start_generate(ctx);
        }
        ui.add_space(8.0);
        ui.label("Output");
        ui.add_sized([ui.available_width(), 170.0],
            egui::TextEdit::multiline(&mut self.output).desired_width(f32::INFINITY));
    }
}

impl eframe::App for Studio {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.collect();
        if self.job.is_some() { ctx.request_repaint_after(Duration::from_millis(100)); }
        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                ui.heading("SYNTHERA");
                ui.separator();
                ui.weak("Sparse Electrochemical State Fabric");
            });
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                for page in Page::ALL {
                    if ui.selectable_label(page == self.page, page.label()).clicked() {
                        self.page = page;
                    }
                }
            });
            ui.add_space(8.0);
        });
        egui::TopBottomPanel::bottom("console").resizable(true).default_height(205.0)
            .min_height(100.0).show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.strong("Activity");
                    ui.separator();
                    ui.label(&self.status);
                    if let Some(job) = &self.job {
                        ui.spinner();
                        ui.label(&job.name);
                        if job.cancellable && ui.button("Cancel").clicked() {
                            job.cancel.store(true, Ordering::Relaxed);
                            self.status = "Cancellation requested".into();
                        }
                    }
                    if ui.button("Clear").clicked() { self.logs.clear(); }
                });
                ui.add(egui::ProgressBar::new(self.progress).show_percentage());
                ui.separator();
                egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
                    for line in &self.logs { ui.monospace(line); }
                });
            });
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.add_space(14.0);
            ui.weak(self.page.description());
            ui.add_space(14.0);
            egui::ScrollArea::vertical().show(ui, |ui| {
                egui::Frame::group(ui.style()).inner_margin(18.0).show(ui, |ui| {
                    ui.set_min_width((ui.available_width() - 36.0).max(200.0));
                    match self.page {
                        Page::Data => self.dataset_page(ui, ctx),
                        Page::Models => self.model_page(ui, ctx),
                        Page::Train => self.train_page(ui, ctx),
                        Page::Evaluate => self.evaluation_page(ui, ctx),
                        Page::Benchmark => self.benchmark_page(ui, ctx),
                        Page::Generate => self.generation_page(ui, ctx),
                    }
                });
            });
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1080.0, 760.0])
            .with_min_inner_size([780.0, 520.0]).with_title("Synthera Studio"),
        ..Default::default()
    };
    eframe::run_native("Synthera Studio", options, Box::new(|cc| {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        Ok(Box::new(Studio::default()))
    }))
}
