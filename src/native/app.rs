//! Original-style, handwritten Win32/GDI desktop. No third-party GUI crate.
#[path="win.rs"]
mod win;
use win::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path,PathBuf};
use std::ptr::{null,null_mut};
use std::sync::{mpsc::{self,Receiver,Sender},Arc,atomic::{AtomicBool,Ordering}};
use std::time::{Duration,Instant};
use synthera::{Result,model::{Config,LazyModel,Model},corpus::{DownloadOptions,prepare},
    train::{train_with_events,TrainingEvent,evaluate_with_progress,generate,active_fraction,Metrics}};

const NAV: u32=100;
const PRIMARY:u32=210;
const SECONDARY:u32=211;
const CANCEL:u32=212;
const LAYOUT:u32=0x8001;
const ACTION:u32=0x8002;
const PAGES:[&str;6]=["Datasets","Models","Training","Evaluation","Benchmarks","Generation"];
const DESCRIPTIONS:[&str;6]=[
    "Acquire raw text with native HTTPS; separate train and held-out files.",
    "Create and inspect a self-contained, portable SESF checkpoint.",
    "Continue learning; training never overwrites an existing checkpoint.",
    "Measure held-out bits per byte, accuracy and throughput.",
    "Compare sparse and all-group execution with the same parameters.",
    "Sample generated text from a locally trained SESF checkpoint.",
];
const PRIMARY_LABELS:[&str;6]=[
    "Download dataset","Create new model","Start training","Evaluate","Run benchmark","Generate text",
];
fn fields(page:usize)->&'static [(&'static str,&'static str)] {
    match page {
        0=>&[("Dataset (all / wikitext103 / tinystories / wikitext2)","dataset"),
            ("Download directory","data_dir"),
            ("Training limit MiB (0 for full data)","cap")],
        1=>&[("New model path","source_model"),("Groups","groups"),("Active groups","active"),
            ("Width per group","width"),("Routing / BPTT chunk","chunk"),("Seed","seed")],
        2=>&[("Input checkpoint","source_model"),("Training corpus","train_dir"),
            ("New output checkpoint","trained_model"),("Epochs","epochs"),("Learning rate","lr")],
        3=>&[("Trained checkpoint","trained_model"),("Held-out validation","validation_dir")],
        4=>&[("Training corpus","train_dir"),("Held-out validation","validation_dir"),
            ("New benchmark CSV","benchmark_csv"),("Groups","groups"),("Active groups","active"),
            ("Width","width"),("Chunk size","chunk"),("Epochs","epochs"),("Learning rate","lr")],
        _=>&[("Trained checkpoint","trained_model"),("Prompt","prompt"),
            ("Generate bytes","bytes"),("Temperature","temperature")],
    }
}
fn defaults()->BTreeMap<&'static str,String> {
    [
        ("dataset","wikitext103"),("data_dir","data"),("cap","16"),
        ("train_dir","data/train"),("validation_dir","data/validation"),
        ("source_model","seed.synthera"),("trained_model","trained.synthera"),
        ("groups","8"),("active","2"),("width","32"),("chunk","32"),("seed","73"),
        ("epochs","1"),("lr","0.04"),("benchmark_csv","benchmark.csv"),
        ("prompt","Once upon a time"),("bytes","128"),("temperature","0.8"),
    ].into_iter().map(|(k,v)|(k,v.to_string())).collect()
}

enum Notice { Log(String),Progress(f32),Done(std::result::Result<String,String>) }
struct Job { messages:Receiver<Notice>, cancel:Arc<AtomicBool> }
struct App {
    window:H, fonts:Fonts, brush:H, page:usize,
    edits:Vec<H>,nav:Vec<H>, primary:H,secondary:H,cancel:H, console:H,
    values:BTreeMap<&'static str,String>,job:Option<Job>, logs:Vec<String>,
    status:String,progress:f32,w:i32,h:i32,
}
impl Drop for App {
    fn drop(&mut self) {
        if let Some(job)=&self.job {job.cancel.store(true,Ordering::Relaxed);}
        unsafe {DeleteObject(self.brush);}
    }
}
fn get<'a>(map:&'a BTreeMap<&'static str,String>,key:&'static str)->Result<&'a str> {
    let text=map.get(key).ok_or("missing field")?.trim();
    if text.is_empty() {return Err(format!("field {key} cannot be empty").into());}
    Ok(text)
}
fn integer<T:std::str::FromStr>(map:&BTreeMap<&'static str,String>,key:&'static str)->Result<T>
where T::Err:std::fmt::Display {
    get(map,key)?.parse::<T>().map_err(|e|format!("invalid {key}: {e}").into())
}
fn config(map:&BTreeMap<&'static str,String>)->Result<Config> {
    let config=Config {
        groups:integer(map,"groups")?,active:integer(map,"active")?,
        width:integer(map,"width")?,chunk:integer(map,"chunk")?,seed:integer(map,"seed")?,
    };
    config.validate()?;
    Ok(config)
}
fn stats(s:&Metrics)->String {
    format!("{} bytes | {:.4} bits/byte | {:.2}% accuracy | {:.1} bytes/s | {:.2}s",
        s.bytes,s.bits_per_byte(),s.accuracy()*100.0,s.bytes_per_second(),s.elapsed.as_secs_f64())
}
fn send(tx:&Sender<Notice>,message:Notice) {let _=tx.send(message);}
fn progress(
    done:u64,total:u64,tx:&Sender<Notice>,cancel:&AtomicBool,
    last:&mut u64,offset:f32,span:f32,
)->Result<()> {
    if cancel.load(Ordering::Relaxed) {return Err("Operation cancelled".into());}
    if done.saturating_sub(*last)>=128*1024 || done==total {
        *last=done;
        send(tx,Notice::Progress(offset+span*(done as f32/total.max(1) as f32)));
    }
    Ok(())
}
/// Shared log stream for Studio training and each benchmark run.
fn train_logged(
    model:&mut Model,corpus:&Path,epochs:u32,lr:f32,
    tx:&Sender<Notice>,cancel:&AtomicBool,offset:f32,span:f32,label:&str,
)->Result<Metrics> {
    let mut last_progress=0;
    let mut last_log=Instant::now();
    train_with_events(model,corpus,epochs,lr,|event| {
        if cancel.load(Ordering::Relaxed) {return Err("Training cancelled".into());}
        match event {
            TrainingEvent::Started(plan)=>{
                send(tx,Notice::Log(format!("{label} START | {}",plan.summary())));
            }
            TrainingEvent::Progress(snapshot)=>{
                progress(snapshot.bytes,snapshot.total_bytes,tx,cancel,
                    &mut last_progress,offset,span)?;
                if last_log.elapsed()>=Duration::from_secs(5) {
                    send(tx,Notice::Log(format!("{label} PROGRESS | {}",snapshot.summary())));
                    last_log=Instant::now();
                }
            }
            TrainingEvent::EpochCompleted(snapshot)=>{
                send(tx,Notice::Progress(offset+span*
                    (snapshot.bytes as f32/snapshot.total_bytes as f32)));
                send(tx,Notice::Log(format!("{label} EPOCH COMPLETE | {}",snapshot.summary())));
                last_log=Instant::now();
            }
            TrainingEvent::Finished(snapshot)=>{
                send(tx,Notice::Log(format!("{label} COMPLETE | trained bytes={} | updates in last epoch={}",
                    snapshot.trained_bytes,snapshot.optimizer_steps)));
            }
        }
        Ok(())
    })
}
fn execute(
    page:usize,secondary:bool,values:BTreeMap<&'static str,String>,
    tx:&Sender<Notice>,cancel:&AtomicBool,
)->Result<String> {
    match page {
        0=>{
            let cap: u64=integer(&values,"cap")?;
            let opts=DownloadOptions {
                dataset:get(&values,"dataset")?.into(),
                directory:get(&values,"data_dir")?.into(),
                max_train_mib:(cap!=0).then_some(cap),
            };
            prepare(&opts,|line| {
                if cancel.load(Ordering::Relaxed) {return Err("Download cancelled".into());}
                if !line.is_empty() {send(tx,Notice::Log(line.into()));}
                Ok(())
            })?;
            Ok("All selected corpus splits downloaded and verified".into())
        }
        1=>{
            let path=PathBuf::from(get(&values,"source_model")?);
            if secondary {
                let model=LazyModel::load(&path,1)?;
                Ok(format!("{} | {} parameters | {}/{} active groups | {} trained bytes | {} file bytes",
                    path.display(),model.config.parameter_count(),model.config.active,
                    model.config.groups,model.trained_bytes,model.file_bytes))
            } else {
                let model=Model::new(config(&values)?)?;
                model.save(&path)?;
                Ok(format!("Created {} with {} parameters",path.display(),model.config.parameter_count()))
            }
        }
        2=>{
            let source=Path::new(get(&values,"source_model")?);
            let target=Path::new(get(&values,"trained_model")?);
            let corpus=Path::new(get(&values,"train_dir")?);
            if target.exists() {return Err("Output model already exists; choose a new path".into());}
            let epochs=integer(&values,"epochs")?;
            let lr=integer(&values,"lr")?;
            let mut model=Model::load(source)?;
            let measured=train_logged(&mut model,corpus,epochs,lr,tx,cancel,0.0,0.98,"Training")?;
            if cancel.load(Ordering::Relaxed) {return Err("Training cancelled".into());}
            send(tx,Notice::Log(format!("Saving checkpoint to {}",target.display())));
            model.save(target)?;
            Ok(format!("Saved {} | {}",target.display(),stats(&measured)))
        }
        3=>{
            let path=Path::new(get(&values,"trained_model")?);
            let probe=LazyModel::load(path,1)?;
            let mut model=LazyModel::load(path,probe.config.active)?;
            let mut last=0;
            let metrics=evaluate_with_progress(&mut model,
                Path::new(get(&values,"validation_dir")?),
                |done,total| progress(done,total,tx,cancel,&mut last,0.0,1.0))?;
            Ok(format!("Held-out evaluation: {}",stats(&metrics)))
        }
        4=>{
            let base=config(&values)?;
            let corpus=Path::new(get(&values,"train_dir")?);
            let heldout=Path::new(get(&values,"validation_dir")?);
            if corpus==heldout {return Err("Train and validation directories must differ".into());}
            let csv=Path::new(get(&values,"benchmark_csv")?);
            if csv.exists() {return Err("Benchmark CSV already exists; choose a new path".into());}
            let epochs=integer(&values,"epochs")?;
            let lr=integer(&values,"lr")?;
            let mut rows=Vec::new();
            for (index,(name,active)) in [("sesf_sparse",base.active),
                ("sesf_all_groups",base.groups)].into_iter().enumerate() {
                let mut setup=base.clone();
                setup.active=active;
                let mut model=Model::new(setup.clone())?;
                send(tx,Notice::Log(format!("Training {name}")));
                let trained=train_logged(&mut model,corpus,epochs,lr,tx,cancel,
                    index as f32*0.5,0.35,name)?;
                let mut last=0;
                let evaluated=evaluate_with_progress(&mut model,heldout,
                    |done,total|progress(done,total,tx,cancel,&mut last,
                        index as f32*0.5+0.35,0.15))?;
                send(tx,Notice::Log(format!("{name}: {}",stats(&evaluated))));
                rows.push((name,setup,trained,evaluated));
            }
            if cancel.load(Ordering::Relaxed) {return Err("Benchmark cancelled".into());}
            let mut output=OpenOptions::new().write(true).create_new(true).open(csv)?;
            writeln!(output,"architecture,parameters,groups,active,active_fraction,train_bytes,train_s,train_bytes_per_s,heldout_bytes,heldout_bpb,heldout_accuracy,eval_s,eval_bytes_per_s")?;
            for (name,cfg,trained,evaluated) in rows {
                writeln!(output,"{},{},{},{},{:.6},{},{:.4},{:.2},{},{:.6},{:.6},{:.4},{:.2}",
                    name,cfg.parameter_count(),cfg.groups,cfg.active,active_fraction(&cfg),
                    trained.bytes,trained.elapsed.as_secs_f64(),trained.bytes_per_second(),
                    evaluated.bytes,evaluated.bits_per_byte(),evaluated.accuracy(),
                    evaluated.elapsed.as_secs_f64(),evaluated.bytes_per_second())?;
            }
            Ok(format!("Wrote {}",csv.display()))
        }
        _=>{
            let path=Path::new(get(&values,"trained_model")?);
            let probe=LazyModel::load(path,1)?;
            let mut model=LazyModel::load(path,probe.config.active)?;
            let prompt=get(&values,"prompt")?;
            let length:usize=integer(&values,"bytes")?;
            if length>65536 {return Err("limit generation to 65536 bytes".into());}
            let temperature:f32=integer(&values,"temperature")?;
            let sampled=generate(&mut model,prompt.as_bytes(),length,temperature,
                integer(&values,"seed")?)?;
            Ok(format!("{prompt}{}\n\n[{} generated bytes]",
                String::from_utf8_lossy(&sampled),sampled.len()))
        }
    }
}
thread_local! {
    static UI:RefCell<Option<App>>=const{RefCell::new(None)};
    static EDIT_BRUSH:std::cell::Cell<H>=const{std::cell::Cell::new(0)};
}
impl App {
    fn persist(&mut self) {
        for (index,(_,key)) in fields(self.page).iter().enumerate() {
            self.values.insert(*key,get_text(self.edits[index]));
        }
    }
    fn populate(&mut self) {
        for (index,(_,key)) in fields(self.page).iter().enumerate() {
            set_text(self.edits[index],self.values.get(key).map(String::as_str).unwrap_or(""));
        }
    }
    fn place(&self,handle:H,x:i32,y:i32,w:i32,h:i32,visible:bool) {
        unsafe {
            if visible {MoveWindow(handle,x,y,w.max(1),h.max(1),1);}
            ShowWindow(handle,if visible {5} else {0});
        }
    }
    fn refresh_console(&self) {
        let content=self.logs.join("\r\n");
        set_text(self.console,&content);
        unsafe {
            SendMessageW(self.console,0x00B1,content.len(),content.len() as isize);
            SendMessageW(self.console,0x00B7,0,0);
        }
    }
    fn log(&mut self,line:String) {
        self.logs.push(line);
        if self.logs.len()>90 {self.logs.drain(..30);}
        self.refresh_console();
    }
    fn redraw(&self) {
        unsafe {InvalidateRect(self.window,null(),0);}
    }
    fn layout(&mut self) {
        let mut bounds=Rect::default();
        unsafe {GetClientRect(self.window,&mut bounds);}
        self.w=bounds.right;
        self.h=bounds.bottom;
        for (i,&button) in self.nav.iter().enumerate() {
            self.place(button,16,125+i as i32*53,199,43,true);
        }
        let controls=fields(self.page);
        for (i,handle) in self.edits.iter().enumerate() {
            if i<controls.len() {
                self.place(*handle,492,172+i as i32*36,(self.w-530).max(230),26,true);
            } else {
                self.place(*handle,0,0,0,0,false);
            }
        }
        let y=185+controls.len() as i32*36;
        self.place(self.primary,264,y,202,38,true);
        self.place(self.secondary,480,y,155,38,self.page==1);
        self.place(self.cancel,650,y,130,38,self.job.is_some());
        set_text(self.primary,PRIMARY_LABELS[self.page]);
        unsafe {EnableWindow(self.primary,i32::from(self.job.is_none()));
            EnableWindow(self.secondary,i32::from(self.job.is_none()));}
        self.place(self.console,260,self.h-207,(self.w-290).max(250),165,true);
        self.redraw();
    }
    fn select(&mut self,page:usize) {
        if page==self.page {return;}
        self.persist();
        self.page=page;
        self.populate();
        self.layout();
        for &handle in &self.nav {unsafe{InvalidateRect(handle,null(),0);}}
    }
    fn start(&mut self,secondary:bool) {
        if self.job.is_some() {return;}
        self.persist();
        let snapshot=self.values.clone();
        let page=self.page;
        self.progress=0.0;
        self.logs.clear();
        self.status=format!("Running {}",PAGES[page]);
        self.refresh_console();
        let (tx,rx)=mpsc::channel::<Notice>();
        let cancel=Arc::new(AtomicBool::new(false));
        let work_cancel=Arc::clone(&cancel);
        std::thread::spawn(move || {
            let outcome=std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                ||execute(page,secondary,snapshot,&tx,&work_cancel)));
            let message=match outcome {
                Ok(Ok(value))=>Ok(value),
                Ok(Err(error))=>Err(error.to_string()),
                Err(_)=>Err("Worker panicked".into()),
            };
            send(&tx,Notice::Done(message));
        });
        self.job=Some(Job { messages:rx,cancel });
        self.layout();
    }
    fn clicked(&mut self,id:u32) {
        match id {
            x if (NAV..NAV+6).contains(&x)=>self.select((x-NAV) as usize),
            PRIMARY=>self.start(false),
            SECONDARY if self.page==1 => self.start(true),
            CANCEL=>if let Some(job)=&self.job {
                job.cancel.store(true,Ordering::Relaxed);
                self.status="Cancellation requested".into();
                self.redraw();
            },
            _=>{}
        }
    }
    fn poll(&mut self) {
        let mut events=Vec::new();
        if let Some(job)=&self.job {
            while let Ok(msg)=job.messages.try_recv() {events.push(msg);}
        }
        if events.is_empty() {return;}
        let mut finished=false;
        for event in events {
            match event {
                Notice::Log(line)=>self.log(line),
                Notice::Progress(value)=>self.progress=value.clamp(0.0,1.0),
                Notice::Done(Ok(message))=>{
                    self.status="Completed".into();self.progress=1.0;
                    self.log(message);finished=true;
                }
                Notice::Done(Err(message))=>{
                    self.status="Failed".into();self.log(format!("ERROR: {message}"));finished=true;
                }
            }
        }
        if finished {
            self.job=None;
            self.layout();
        } else {self.redraw();}
    }
    fn draw_button(&self,d:&DrawItem) {
        let canvas=Canvas{dc:d.dc,fonts:&self.fonts};
        let selected=(NAV..NAV+6).contains(&d.id) && self.page==(d.id-NAV) as usize;
        let muted=d.state&4!=0;
        let pressed=d.state&1!=0;
        let bg=if selected {rgb(0x273b41)} else if pressed {LINE} else {PANEL};
        canvas.fill(d.rect,SIDE);
        canvas.shape(Rect::xy(0,0,d.rect.right,d.rect.bottom),bg,
            if selected {MINT} else {LINE},9);
        let label=if (NAV..NAV+6).contains(&d.id) {
            PAGES[(d.id-NAV) as usize]
        } else {
            match d.id {
                PRIMARY=>PRIMARY_LABELS[self.page],
                SECONDARY=>"Inspect model",
                _=>"Cancel",
            }
        };
        canvas.text(label,2,if muted {DIM} else if selected {MINT} else {TEXT},
            Rect::xy(0,0,d.rect.right,d.rect.bottom),0x25);
    }
    fn paint(&self,dc:H) {
        let mem=unsafe{CreateCompatibleDC(dc)};
        if mem==0 {return;}
        let bmp=unsafe{CreateCompatibleBitmap(dc,self.w.max(1),self.h.max(1))};
        if bmp==0 {unsafe{DeleteDC(mem);} return;}
        let old=unsafe{SelectObject(mem,bmp)};
        let canvas=Canvas{dc:mem,fonts:&self.fonts};
        canvas.fill(Rect::xy(0,0,self.w,self.h),BG);
        canvas.fill(Rect::xy(0,0,233,self.h),SIDE);
        canvas.fill(Rect::xy(233,0,1,self.h),LINE);
        canvas.shape(Rect::xy(22,28,40,40),PANEL,MINT,10);
        canvas.line(&[(33,55),(41,40),(49,54)],GOLD,2);
        canvas.label("Synthera",75,28,150,31,3,TEXT);
        canvas.label("STUDIO",76,62,120,20,0,MUTED);
        canvas.label("FOUNDATION RESEARCH",263,28,500,18,0,MINT);
        canvas.label(PAGES[self.page],263,55,700,42,4,TEXT);
        canvas.label(DESCRIPTIONS[self.page],263,108,self.w-288,30,1,MUTED);
        canvas.shape(Rect::xy(255,146,self.w-282,(fields(self.page).len() as i32*36)+96),
            PANEL,LINE,10);
        for (i,(label,_)) in fields(self.page).iter().enumerate() {
            canvas.label(label,267,174+i as i32*36,217,27,0,TEXT);
        }
        canvas.label("ACTIVITY",263,self.h-260,160,22,2,TEXT);
        canvas.label(&self.status,390,self.h-260,self.w-420,22,1,MUTED);
        canvas.fill(Rect::xy(263,self.h-230,self.w-293,7),LINE);
        canvas.fill(Rect::xy(263,self.h-230,((self.w-293) as f32*self.progress).round() as i32,7),MINT);
        canvas.label("SESF  /  CPU REFERENCE  /  NO THIRD-PARTY CRATES",
            19,self.h-73,207,53,0,DIM);
        unsafe {
            BitBlt(dc,0,0,self.w,self.h,mem,0,0,0x00cc0020);
            SelectObject(mem,old);DeleteObject(bmp);DeleteDC(mem);
        }
    }
}
unsafe extern "system" fn proc(w:H,m:u32,p:usize,l:isize)->isize {
    match m {
        2=>{PostQuitMessage(0);0}
        5=>{PostMessageW(w,LAYOUT,0,0);0}
        0x24=>{
            let bounds=&mut *(l as *mut MinMax);
            bounds.min_track=Point{x:940,y:860};
            0
        }
        0x111 if p>>16==0=>{PostMessageW(w,ACTION,p&0xffff,0);0}
        0x14=>1,
        0x133|0x138=>{
            SetTextColor(p as H,TEXT);
            SetBkColor(p as H,PANEL);
            EDIT_BRUSH.with(|b|b.get())
        }
        0x2b=>{
            let d=&*(l as *const DrawItem);
            UI.with(|ui| {
                if let Ok(a)=ui.try_borrow() {
                    if let Some(app)=a.as_ref() {app.draw_button(d);}
                }
            });
            1
        }
        0xf=>{
            let mut ps=Paint::default();
            let dc=BeginPaint(w,&mut ps);
            UI.with(|ui| {
                if let Ok(a)=ui.try_borrow() {
                    if let Some(app)=a.as_ref() {app.paint(dc);}
                }
            });
            EndPaint(w,&ps);0
        }
        LAYOUT=>{
            UI.with(|ui| {
                if let Ok(mut a)=ui.try_borrow_mut() {
                    if let Some(app)=a.as_mut() {app.layout();}
                }
            });0
        }
        ACTION=>{
            UI.with(|ui| {
                if let Ok(mut a)=ui.try_borrow_mut() {
                    if let Some(app)=a.as_mut() {app.clicked(p as u32);}
                }
            });0
        }
        0x113=>{
            UI.with(|ui| {
                if let Ok(mut a)=ui.try_borrow_mut() {
                    if let Some(app)=a.as_mut() {app.poll();}
                }
            });0
        }
        _=>DefWindowProcW(w,m,p,l),
    }
}
pub fn message_box(error:&str) {
    unsafe {MessageBoxW(0,wide(error).as_ptr(),wide("Synthera Studio").as_ptr(),0x10);}
}
pub fn run()->Result<()> {
    unsafe {
        let instance=GetModuleHandleW(null());
        let title=wide("SyntheraNativeWindow");
        let window_class=Class {
            style:3,proc,cls_extra:0,wnd_extra:0,instance,
            icon:0,cursor:LoadCursorW(0,32512usize as *const u16),
            brush:0,menu:null(),name:title.as_ptr(),
        };
        if RegisterClassW(&window_class)==0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let window=CreateWindowExW(0,title.as_ptr(),wide("Synthera Studio").as_ptr(),
            0x02cf0000,i32::MIN,i32::MIN,1100,860,0,0,instance,null_mut());
        if window==0 {return Err(std::io::Error::last_os_error().into());}
        let dark=1i32;
        DwmSetWindowAttribute(window,20,(&dark as *const i32).cast(),4);
        let child=|class:&str,text:&str,style:u32,id:u32|->Result<H> {
            let handle=CreateWindowExW(if class=="EDIT" {0x200} else {0},
                wide(class).as_ptr(),wide(text).as_ptr(),0x40010000|style,
                0,0,1,1,window,id as H,instance,null_mut());
            if handle==0 {return Err(std::io::Error::last_os_error().into());}
            Ok(handle)
        };
        let fonts=Fonts::new();
        let mut nav=Vec::new();
        for (i,name) in PAGES.iter().enumerate() {
            nav.push(child("BUTTON",name,11,NAV+i as u32)?);
        }
        let primary=child("BUTTON","Run",11,PRIMARY)?;
        let secondary=child("BUTTON","Inspect",11,SECONDARY)?;
        let cancel=child("BUTTON","Cancel",11,CANCEL)?;
        let mut edits=Vec::new();
        for id in 0..9 {
            let handle=child("EDIT","",0x0080,300+id)?;
            SendMessageW(handle,0x30,fonts.0[1] as usize,0);
            SendMessageW(handle,0xc5,16384,0);
            edits.push(handle);
        }
        let console=child("EDIT","",0x00200844,400)?;
        SendMessageW(console,0x30,fonts.0[5] as usize,0);
        SendMessageW(console,0xc5,60000,0);
        EDIT_BRUSH.with(|cell|cell.set(CreateSolidBrush(PANEL)));
        let mut studio=App {
            window,fonts,brush:CreateSolidBrush(PANEL),page:0,
            edits,nav,primary,secondary,cancel,console,
            values:defaults(),job:None,logs:vec![
                "Ready. Select a dataset and download a small training subset first.".into()
            ],status:"Ready".into(),progress:0.0,w:1100,h:790,
        };
        studio.populate();
        studio.refresh_console();
        UI.with(|ui|*ui.borrow_mut()=Some(studio));
        PostMessageW(window,LAYOUT,0,0);
        SetTimer(window,1,100,0);
        ShowWindow(window,5);
        UpdateWindow(window);
        let mut msg=Msg::default();
        while GetMessageW(&mut msg,0,0,0)>0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        UI.with(|ui|*ui.borrow_mut()=None);
        EDIT_BRUSH.with(|cell|{let h=cell.replace(0);if h!=0 {DeleteObject(h);}});
    }
    Ok(())
}
