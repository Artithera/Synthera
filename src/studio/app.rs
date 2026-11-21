use super::win::*;
use std::{
    cell::RefCell,
    collections::VecDeque,
    path::PathBuf,
    ptr::{null, null_mut},
    sync::mpsc::{self, Receiver, Sender},
    time::{Duration, Instant},
};
use synthera::{
    bench::{self, Report},
    engine::{Engine, DEMO},
    memory::{default_path, Record},
    metrics::{self, Usage},
    Result,
};
#[path = "paint.rs"]
mod paint;

const PAGES: [&str; 4] = ["Conversation", "Memory", "Experiments", "Performance"];
const NAV: u32 = 100;
const GO: u32 = 110;
const FACT: u32 = 111;
const LOCATION: u32 = 112;
const PROGRAM: u32 = 113;
const PREV: u32 = 114;
const PROGRAM_SUITE: u32 = 116;
const DRIFT_SUITE: u32 = 117;
const NEXT: u32 = 115;
const LAYOUT: u32 = 0x8001;
const ACTION: u32 = 0x8002;
const PAGE_SIZE: usize = 12;
enum Job {
    Start,
    Ask(String),
    Browse(String, i64),
    Bench(u64, usize, usize),
    Drift(u64, usize),
}
struct Snapshot {
    history: Vec<Vec<String>>,
    count: u64,
    bytes: u64,
}
enum Output {
    Snapshot(Snapshot),
    Records(Vec<Record>),
    Bench(Report),
    Drift(synthera::world::DriftReport),
    Error(String),
}
fn worker(db: PathBuf, rx: Receiver<Job>, tx: Sender<Output>) {
    let engine = match Engine::open(&db) {
        Ok(e) => e,
        Err(e) => {
            let _ = tx.send(Output::Error(e));
            return;
        }
    };
    for job in rx {
        let run = || -> Result<Output> {
            match job {
                Job::Start | Job::Ask(_) => {
                    if let Job::Ask(ref q) = job {
                        engine.ask(q)?;
                    }
                    Ok(Output::Snapshot(Snapshot {
                        history: engine.memory.history(40)?,
                        count: engine.memory.count()?,
                        bytes: engine.memory.bytes()?,
                    }))
                }
                Job::Browse(ref search, before) => {
                    let rows = if search.trim().is_empty() {
                        engine.memory.page(before, PAGE_SIZE + 1)?
                    } else {
                        engine.memory.search(search, 50)?
                    };
                    Ok(Output::Records(rows))
                }
                Job::Bench(seed, cases, budget) => {
                    Ok(Output::Bench(bench::run(seed, cases, budget)?))
                }
                Job::Drift(seed, n) => Ok(Output::Drift(synthera::world::drift(seed, n)?)),
            }
        };
        if tx.send(run().unwrap_or_else(Output::Error)).is_err() {
            break;
        }
    }
}

thread_local! {static UI:RefCell<Option<App>>=const{RefCell::new(None)};}
thread_local! {static EDIT_BRUSH:std::cell::Cell<H>=const{std::cell::Cell::new(0)};}
struct App {
    window: H,
    input: H,
    output: H,
    buttons: Vec<(u32, H)>,
    fonts: Fonts,
    brush: H,
    w: i32,
    h: i32,
    page: usize,
    tx: Sender<Job>,
    rx: Receiver<Output>,
    busy: bool,
    err: String,
    drafts: [String; 4],
    drift_view: bool,
    suite_inputs: [String; 2],
    snapshot: Snapshot,
    records: Vec<Record>,
    cursors: Vec<i64>,
    filter: String,
    report: Option<Report>,
    drift: Option<synthera::world::DriftReport>,
    samples: VecDeque<u64>,
    usage: Usage,
    sampled: Instant,
    db: PathBuf,
    last_ask: Option<String>,
    browse_due: bool,
}
impl Drop for App {
    fn drop(&mut self) {
        unsafe {
            DeleteObject(self.brush);
        }
    }
}
impl App {
    fn handle(&self, id: u32) -> H {
        self.buttons
            .iter()
            .find(|(i, _)| *i == id)
            .map_or(0, |v| v.1)
    }
    fn invalidate(&self) {
        unsafe {
            InvalidateRect(self.window, null(), 0);
            for (_, b) in &self.buttons {
                InvalidateRect(*b, null(), 0);
            }
        }
    }
    fn place(&self, h: H, x: i32, y: i32, w: i32, height: i32, visible: bool) {
        unsafe {
            if visible {
                MoveWindow(h, x, y, w.max(1), height.max(1), 1);
            }
            ShowWindow(h, if visible { 5 } else { 0 });
        }
    }
    fn layout(&mut self) {
        let mut r = Rect::default();
        unsafe {
            GetClientRect(self.window, &mut r);
        }
        self.w = r.right;
        self.h = r.bottom;
        let x = self.left();
        let w = self.w - x - 30;
        let h = self.h;
        for i in 0..4 {
            self.place(self.handle(NAV + i), 13, 119 + i as i32 * 48, 162, 41, true);
        }
        let compose = self.page <= 2;
        let cue = [
            "Message Synthera…",
            "Search learned memory…",
            "Seed, tasks and candidate budget",
            "",
        ][self.page];
        unsafe {
            SendMessageW(self.input, 0x1501, 1, wide(cue).as_ptr() as isize);
        }
        let submit_width = if self.page == 2 { 118 } else { 83 };
        self.place(
            self.input,
            x + 16,
            h - 81,
            w - 50 - submit_width,
            27,
            compose,
        );
        self.place(
            self.handle(GO),
            x + w - submit_width - 7,
            h - 88,
            submit_width,
            39,
            compose,
        );
        set_text(
            self.handle(GO),
            ["Send", "Search", "Run suite", ""][self.page],
        );
        let empty = self.snapshot.history.is_empty();
        self.place(
            self.output,
            x + 18,
            159,
            w - 36,
            h - 306,
            (self.page == 0 && !empty) || self.page == 1,
        );
        let gap = 10;
        let cw = (w - 2 * gap) / 3;
        for (i, id) in [FACT, LOCATION, PROGRAM].into_iter().enumerate() {
            self.place(
                self.handle(id),
                x + i as i32 * (cw + gap),
                373,
                cw,
                40,
                self.page == 0 && empty,
            );
        }
        self.place(self.handle(PREV), x + w - 180, 104, 80, 31, self.page == 1);
        self.place(self.handle(NEXT), x + w - 91, 104, 91, 31, self.page == 1);
        self.place(
            self.handle(PROGRAM_SUITE),
            x + w - 207,
            104,
            98,
            31,
            self.page == 2,
        );
        self.place(
            self.handle(DRIFT_SUITE),
            x + w - 101,
            104,
            101,
            31,
            self.page == 2,
        );
        unsafe {
            EnableWindow(
                self.handle(PREV),
                i32::from(!self.busy && self.cursors.len() > 1),
            );
            EnableWindow(
                self.handle(NEXT),
                i32::from(!self.busy && self.filter.is_empty() && self.records.len() > PAGE_SIZE),
            );
            EnableWindow(self.handle(GO), i32::from(!self.busy));
        }
        self.invalidate();
    }
    fn left(&self) -> i32 {
        214
    }
    fn update_output(&self) {
        let text = match self.page {
            0 => self
                .snapshot
                .history
                .iter()
                .map(|r| {
                    format!(
                        "YOU\n{}\n\nSYNTHERA  /  {}\n{}",
                        r[0],
                        r[2].to_uppercase(),
                        r[1]
                    )
                })
                .collect::<Vec<_>>()
                .join("\n\n──────────────────────────────────────\n\n"),
            1 => {
                let limit = if self.filter.is_empty() {
                    PAGE_SIZE
                } else {
                    50
                };
                if self.records.is_empty() {
                    if self.filter.is_empty() {
                        "No memories yet.\n\nTeach a fact or a procedure in Conversation to inspect it here.".into()
                    } else {
                        "No memories matched this search.".into()
                    }
                } else {
                    self.records
                        .iter()
                        .take(limit)
                        .map(|r| {
                            format!(
                                "{}   /   #{}   ·   REV {}\n{}\n{}",
                                r.kind.to_uppercase(),
                                r.id,
                                r.revision,
                                r.key,
                                r.value
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n\n")
                }
            }
            _ => String::new(),
        };
        set_text(self.output, &text.replace('\n', "\r\n"));
        if self.page == 0 {
            unsafe {
                SendMessageW(self.output, 0xb1, usize::MAX, -1);
                SendMessageW(self.output, 0xb7, 0, 0);
            }
        }
    }
    fn dispatch(&mut self, j: Job) {
        if self.busy {
            return;
        }
        self.err.clear();
        if self.tx.send(j).is_err() {
            self.err = "The engine worker is unavailable.".into();
        } else {
            self.busy = true;
        }
        self.layout();
    }
    fn browse(&mut self) {
        if self.busy {
            self.browse_due = true;
        } else {
            self.browse_due = false;
            self.dispatch(Job::Browse(
                self.filter.clone(),
                *self.cursors.last().unwrap(),
            ));
        }
    }
    fn change(&mut self, page: usize) {
        if self.page == page {
            return;
        }
        self.drafts[self.page] = get_text(self.input);
        self.page = page;
        set_text(self.input, &self.drafts[page]);
        self.err.clear();
        self.update_output();
        self.layout();
        if page == 1 {
            self.browse();
        }
        if page < 3 {
            unsafe {
                SetFocus(self.input);
            }
        }
    }
    fn action(&mut self, id: u32) {
        if id == PROGRAM_SUITE || id == DRIFT_SUITE {
            self.suite_inputs[usize::from(self.drift_view)] = get_text(self.input);
            self.drift_view = id == DRIFT_SUITE;
            set_text(self.input, &self.suite_inputs[usize::from(self.drift_view)]);
            self.err.clear();
            self.layout();
            return;
        }
        if (NAV..NAV + 4).contains(&id) {
            self.change((id - NAV) as usize);
            return;
        }
        if [FACT, LOCATION, PROGRAM].contains(&id) {
            set_text(
                self.input,
                match id {
                    FACT => "Remember launch day = Friday",
                    LOCATION => "The field notebook is in the cabinet.",
                    _ => DEMO,
                },
            );
            unsafe {
                SetFocus(self.input);
                SendMessageW(self.input, 0xb1, usize::MAX, -1);
            }
            return;
        }
        if self.busy {
            return;
        }
        if id == PREV && self.cursors.len() > 1 {
            self.cursors.pop();
            self.browse();
            return;
        }
        if id == NEXT && self.filter.is_empty() && self.records.len() > PAGE_SIZE {
            self.cursors.push(self.records[PAGE_SIZE - 1].id);
            self.browse();
            return;
        }
        if id != GO {
            return;
        }
        let t = get_text(self.input);
        let t = t.trim();
        match self.page {
            0 if !t.is_empty() => {
                self.last_ask = Some(t.into());
                self.dispatch(Job::Ask(t.into()));
            }
            1 => {
                self.filter = t.into();
                self.cursors = vec![i64::MAX];
                self.browse();
            }
            2 => {
                if let Some(t) = t.strip_prefix("drift ") {
                    let p: Vec<_> = t.split_whitespace().collect();
                    if let [seed, n] = p.as_slice() {
                        if let (Ok(s), Ok(n)) = (seed.parse(), n.parse()) {
                            self.dispatch(Job::Drift(s, n));
                            return;
                        }
                    }
                    self.err = "Use drift SEED OBSERVATIONS, for example drift 42 32000.".into();
                    self.invalidate();
                    return;
                }
                let parts = t
                    .split_whitespace()
                    .map(str::parse::<u64>)
                    .collect::<std::result::Result<Vec<_>, _>>();
                if let Ok(p) = parts {
                    if p.len() == 3 {
                        self.dispatch(Job::Bench(p[0], p[1] as usize, p[2] as usize));
                        return;
                    }
                }
                self.err = "Enter seed, task count and budget, for example 42 64 480.".into();
                self.invalidate();
            }
            _ => {}
        }
    }
    fn tick(&mut self) {
        let mut redraw = false;
        while let Ok(out) = self.rx.try_recv() {
            self.busy = false;
            match out {
                Output::Snapshot(s) => {
                    self.snapshot = s;
                    if let Some(sent) = self.last_ask.take() {
                        if self.page == 0 {
                            if get_text(self.input).trim() == sent {
                                set_text(self.input, "");
                            }
                        } else if self.drafts[0].trim() == sent {
                            self.drafts[0].clear();
                        }
                    }
                }
                Output::Records(r) => self.records = r,
                Output::Bench(r) => {
                    self.report = Some(r);
                    self.drift_view = false;
                }
                Output::Drift(r) => {
                    self.drift = Some(r);
                    self.drift_view = true;
                }
                Output::Error(e) => {
                    self.last_ask = None;
                    self.err = e;
                }
            }
            self.update_output();
            self.layout();
            redraw = true;
        }
        if self.browse_due && !self.busy {
            self.browse();
        }
        if self.sampled.elapsed() >= Duration::from_secs(1) {
            self.sampled = Instant::now();
            self.usage = metrics::usage();
            self.samples.push_back(self.usage.working_set);
            if self.samples.len() > 80 {
                self.samples.pop_front();
            }
            redraw |= self.page == 3;
        }
        if redraw {
            self.invalidate();
        }
    }
}

unsafe extern "system" fn proc(w: H, m: u32, p: usize, l: isize) -> isize {
    match m {
        2 => {
            PostQuitMessage(0);
            0
        }
        5 => {
            PostMessageW(w, LAYOUT, 0, 0);
            0
        }
        0x24 => {
            let mm = &mut *(l as *mut MinMax);
            mm.min_track = Point { x: 880, y: 610 };
            0
        }
        0x111 if p >> 16 == 0 => {
            PostMessageW(w, ACTION, p & 0xffff, 0);
            0
        }
        0x14 => 1,
        0x133 | 0x138 => {
            SetTextColor(p as H, TEXT);
            SetBkColor(p as H, PANEL);
            EDIT_BRUSH.with(|b| b.get())
        }
        0x2b => {
            let d = &*(l as *const DrawItem);
            UI.with(|ui| {
                if let Ok(slot) = ui.try_borrow() {
                    if let Some(a) = slot.as_ref() {
                        paint::button(a, d);
                    }
                }
            });
            1
        }
        0xf => {
            let mut ps = Paint::default();
            let dc = BeginPaint(w, &mut ps);
            UI.with(|ui| {
                if let Ok(slot) = ui.try_borrow() {
                    if let Some(a) = slot.as_ref() {
                        let mem = CreateCompatibleDC(dc);
                        let bmp = CreateCompatibleBitmap(dc, a.w.max(1), a.h.max(1));
                        let old = SelectObject(mem, bmp);
                        paint::page(
                            a,
                            &Canvas {
                                dc: mem,
                                fonts: &a.fonts,
                            },
                        );
                        BitBlt(dc, 0, 0, a.w, a.h, mem, 0, 0, 0x00cc0020);
                        SelectObject(mem, old);
                        DeleteObject(bmp);
                        DeleteDC(mem);
                    }
                }
            });
            EndPaint(w, &ps);
            0
        }
        _ => DefWindowProcW(w, m, p, l),
    }
}
pub fn run() -> Result<()> {
    let db = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => default_path(),
        [flag, path] if flag == "--db" => PathBuf::from(path),
        _ => return Err("Usage: synthera-studio [--db PATH]".into()),
    };
    unsafe {
        let inst = GetModuleHandleW(null());
        let class = wide("SyntheraWorkspace01");
        let c = Class {
            style: 3,
            proc,
            cls_extra: 0,
            wnd_extra: 0,
            instance: inst,
            icon: 0,
            cursor: LoadCursorW(0, 32512usize as *const u16),
            brush: 0,
            menu: null(),
            name: class.as_ptr(),
        };
        if RegisterClassW(&c) == 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let window = CreateWindowExW(
            0,
            class.as_ptr(),
            wide("Synthera Studio").as_ptr(),
            0x02cf0000,
            i32::MIN,
            i32::MIN,
            1110,
            745,
            0,
            0,
            inst,
            null_mut(),
        );
        if window == 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let dark = 1i32;
        DwmSetWindowAttribute(window, 20, (&dark as *const i32).cast(), 4);
        let child = |class: &str, title: &str, style: u32, id: u32| -> Result<H> {
            let h = CreateWindowExW(
                0,
                wide(class).as_ptr(),
                wide(title).as_ptr(),
                0x40010000 | style,
                0,
                0,
                1,
                1,
                window,
                id as H,
                inst,
                null_mut(),
            );
            if h == 0 {
                return Err(std::io::Error::last_os_error().to_string());
            }
            Ok(h)
        };
        let fonts = Fonts::new();
        let input = child("EDIT", "", 0x80, 201)?;
        let output = child("EDIT", "", 0x00200844, 202)?;
        for h in [input, output] {
            SendMessageW(h, 0x30, fonts.0[1] as usize, 0);
        }
        SendMessageW(input, 0xc5, 16384, 0);
        SendMessageW(output, 0xc5, 2_000_000, 0);
        let mut buttons = vec![];
        for (i, name) in PAGES.iter().enumerate() {
            buttons.push((NAV + i as u32, child("BUTTON", name, 11, NAV + i as u32)?));
        }
        for (id, name) in [
            (GO, "Send"),
            (FACT, "Teach a fact"),
            (LOCATION, "Place an object"),
            (PROGRAM, "Learn a program"),
            (PREV, "Newer"),
            (PROGRAM_SUITE, "Programs"),
            (DRIFT_SUITE, "Transitions"),
            (NEXT, "Older"),
        ] {
            buttons.push((id, child("BUTTON", name, 11, id)?));
        }
        let (tx, jobs) = mpsc::channel();
        let (done, rx) = mpsc::channel();
        let path = db.clone();
        std::thread::spawn(move || worker(path, jobs, done));
        let mut a = App {
            window,
            input,
            output,
            buttons,
            fonts,
            brush: CreateSolidBrush(PANEL),
            w: 0,
            h: 0,
            page: 0,
            tx,
            rx,
            busy: false,
            err: String::new(),
            drafts: [
                String::new(),
                String::new(),
                "42 64 480".into(),
                String::new(),
            ],
            snapshot: Snapshot {
                history: vec![],
                count: 0,
                bytes: 0,
            },
            records: vec![],
            cursors: vec![i64::MAX],
            filter: String::new(),
            report: None,
            drift: None,
            drift_view: false,
            suite_inputs: ["42 64 480".into(), "drift 42 32000".into()],
            samples: VecDeque::new(),
            usage: metrics::usage(),
            sampled: Instant::now(),
            db,
            last_ask: None,
            browse_due: false,
        };
        EDIT_BRUSH.with(|b| b.set(a.brush));
        SetWindowTheme(output, wide("DarkMode_Explorer").as_ptr(), null());
        a.dispatch(Job::Start);
        UI.with(|u| *u.borrow_mut() = Some(a));
        SetTimer(window, 1, 120, 0);
        ShowWindow(window, 5);
        UpdateWindow(window);
        SetFocus(input);
        let mut msg = Msg::default();
        loop {
            match GetMessageW(&mut msg, 0, 0, 0) {
                0 => break,
                -1 => return Err(std::io::Error::last_os_error().to_string()),
                _ => {}
            }
            let handled = UI.with(|u| {
                let mut u = u.borrow_mut();
                let a = u.as_mut().unwrap();
                match msg.message {
                    LAYOUT => a.layout(),
                    ACTION => a.action(msg.wp as u32),
                    0x113 => a.tick(),
                    0x100 if (0x70..=0x73).contains(&msg.wp) => a.change(msg.wp - 0x70),
                    0x100 if msg.wp == 13 && GetFocus() == a.input => a.action(GO),
                    0x100 if msg.wp == 9 => {
                        let dest =
                            GetNextDlgTabItem(window, GetFocus(), i32::from(GetKeyState(0x10) < 0));
                        if dest != 0 {
                            SetFocus(dest);
                        }
                    }
                    _ => return false,
                }
                true
            });
            if !handled {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        UI.with(|u| u.borrow_mut().take());
        Ok(())
    }
}
