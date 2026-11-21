use super::*;
fn icon(c: &Canvas, idx: usize, x: i32, y: i32, col: u32) {
    let paths: &[&[(i32, i32)]] = match idx {
        0 => &[&[
            (1, 2),
            (18, 2),
            (18, 13),
            (9, 13),
            (4, 17),
            (4, 13),
            (1, 13),
            (1, 2),
        ]],
        1 => &[
            &[(1, 5), (10, 1), (19, 5), (10, 10), (1, 5)],
            &[(1, 9), (10, 14), (19, 9)],
            &[(1, 13), (10, 18), (19, 13)],
        ],
        2 => &[
            &[(6, 1), (14, 1)],
            &[
                (8, 2),
                (8, 7),
                (2, 16),
                (3, 18),
                (17, 18),
                (18, 16),
                (12, 7),
                (12, 2),
            ],
            &[(6, 12), (14, 12)],
        ],
        _ => &[&[(0, 11), (5, 11), (8, 3), (12, 17), (15, 9), (20, 9)]],
    };
    for path in paths {
        let pts = path.iter().map(|(a, b)| (x + a, y + b)).collect::<Vec<_>>();
        c.line(&pts, col, 2);
    }
}
pub(super) fn button(a: &App, d: &DrawItem) {
    let c = Canvas {
        dc: d.dc,
        fonts: &a.fonts,
    };
    let r = d.rect;
    let w = r.right;
    let h = r.bottom;
    let active = d.id == NAV + a.page as u32;
    let down = d.state & 1 != 0;
    let disabled = d.state & 4 != 0;
    if (NAV..NAV + 4).contains(&d.id) {
        c.fill(r, SIDE);
        if active || down {
            c.shape(Rect::xy(0, 0, w, h), rgb(0x262b30), rgb(0x373a3b), 9);
        }
        let i = (d.id - NAV) as usize;
        let ink = if active { GOLD } else { MUTED };
        icon(&c, i, 13, (h - 20) / 2, ink);
        c.label(PAGES[i], 44, 0, w - 50, h, if active { 2 } else { 1 }, ink);
    } else {
        c.fill(r, if d.id == GO { PANEL } else { BG });
        let (bg, fg, edge) = if disabled {
            (PANEL, DIM, LINE)
        } else if d.id == GO {
            (if down { rgb(0xcbab80) } else { GOLD }, SIDE, GOLD)
        } else if (d.id == DRIFT_SUITE && a.drift_view) || (d.id == PROGRAM_SUITE && !a.drift_view)
        {
            (rgb(0x22342f), MINT, rgb(0x456359))
        } else {
            (if down { LINE } else { PANEL }, TEXT, LINE)
        };
        c.shape(Rect::xy(0, 0, w, h), bg, edge, 9);
        c.text(
            &get_text(d.hwnd),
            if d.id == GO { 2 } else { 1 },
            fg,
            r,
            0x25,
        );
    }
    if d.state & 0x10 != 0 {
        c.line(
            &[(8, h - 4), (w - 9, h - 4)],
            if d.id == GO { SIDE } else { MINT },
            1,
        );
    }
}
fn sidebar(a: &App, c: &Canvas) {
    c.fill(Rect::xy(0, 0, 188, a.h), SIDE);
    c.fill(Rect::xy(187, 0, 1, a.h), LINE);
    c.shape(Rect::xy(20, 24, 37, 37), rgb(0x2d2c28), rgb(0x575042), 11);
    let pts = [(27, 46), (33, 36), (41, 49), (49, 37)];
    c.line(&pts, GOLD, 2);
    for (x, y) in pts {
        c.circle(x, y, 2, GOLD);
    }
    c.label("Synthera", 67, 18, 119, 32, 3, TEXT);
    c.label("STUDIO", 68, 44, 110, 16, 5, MUTED);
    c.label("WORKSPACE", 24, 86, 140, 24, 5, DIM);
    c.line(&[(20, a.h - 101), (167, a.h - 101)], LINE, 1);
    c.circle(28, a.h - 70, 4, MINT);
    c.label("Local runtime", 41, a.h - 84, 128, 27, 2, TEXT);
    c.label("CPU  /  Rust  /  v0.1", 24, a.h - 55, 150, 20, 5, DIM);
}
pub(super) fn page(a: &App, c: &Canvas) {
    c.fill(Rect::xy(0, 0, a.w, a.h), BG);
    sidebar(a, c);
    let x = a.left();
    let w = a.w - x - 30;
    c.label(
        "Studio    /    Local workspace",
        x,
        17,
        w - 145,
        25,
        0,
        MUTED,
    );
    c.circle(a.w - 125, 30, 3, if a.busy { GOLD } else { MINT });
    c.label(
        if a.busy { "Processing" } else { "On device" },
        a.w - 114,
        17,
        100,
        25,
        0,
        MUTED,
    );
    c.line(&[(x, 53), (x + w, 53)], LINE, 1);
    c.label(PAGES[a.page], x, 64, w, 48, 4, TEXT);
    let sub = match a.page {
        0 => "Dialogue and continual learning",
        1 => "Stored knowledge and learned procedures",
        2 => "Program induction and changing-world prediction",
        _ => "Live process measurements",
    };
    c.label(
        sub,
        x,
        109,
        if a.page == 1 || a.page == 2 {
            w - 216
        } else {
            w
        },
        25,
        1,
        MUTED,
    );
    match a.page {
        0 if a.snapshot.history.is_empty() => welcome(c, x, w),
        0 | 1 => c.shape(Rect::xy(x, 145, w, a.h - 275), PANEL, LINE, 12),
        2 => lab(a, c, x, w),
        _ => performance(a, c, x, w),
    }
    if a.page <= 2 {
        c.shape(Rect::xy(x, a.h - 95, w, 54), PANEL, LINE, 12);
        let hint = match a.page {
            0 => "Enter to send   ·   Type help for examples",
            1 => "Search indexed words   ·   Submit an empty field to browse",
            _ if a.drift_view => "drift   /   Seed   /   Number of observations",
            _ => "Seed   /   Number of tasks   /   Candidate budget",
        };
        let msg = if !a.err.is_empty() {
            a.err.as_str()
        } else if a.busy {
            "Working…"
        } else {
            hint
        };
        c.label(
            msg,
            x + 2,
            a.h - 38,
            w - 2,
            29,
            0,
            if a.err.is_empty() { MUTED } else { GOLD },
        );
    } else if !a.err.is_empty() {
        c.label(&a.err, x, a.h - 42, w, 35, 0, GOLD);
    }
}
fn welcome(c: &Canvas, x: i32, w: i32) {
    c.shape(Rect::xy(x, 147, w, 182), rgb(0x1b2229), rgb(0x36424b), 14);
    c.fill(Rect::xy(x + 1, 186, 3, 62), MINT);
    let left = (w * 55 / 100).min(430);
    c.label("PROGRAM INDUCTION", x + 24, 166, left - 26, 20, 5, MINT);
    c.label(
        "Learn a transformation",
        x + 23,
        193,
        left - 20,
        38,
        6,
        TEXT,
    );
    c.text("Give Synthera example inputs and outputs. Inspect the pipeline it learns and run it on a new list.",1,MUTED,Rect::xy(x+24,243,left-44,70),0x10);
    // The diagram traces the actual first demonstration of the starter program.
    let x1 = x + left + 32;
    let x2 = x + w - 41;
    let mid = (x1 + x2) / 2;
    c.label("INPUT", x1 - 20, 159, 65, 23, 5, DIM);
    c.label("OUTPUT", x2 - 34, 159, 66, 23, 5, DIM);
    for j in 0..3 {
        let yy = 200 + j * 44;
        let dst = [2, 1, 0][j as usize];
        let end = 200 + dst * 44;
        let col = [rgb(0x94cdbf), rgb(0xc3a6d9), GOLD][j as usize];
        c.line(
            &[
                (x1 + 18, yy),
                (mid - 22, yy),
                (mid + 22, end),
                (x2 - 19, end),
            ],
            col,
            2,
        );
        c.shape(Rect::xy(x1 - 18, yy - 13, 37, 27), PANEL, LINE, 7);
        c.shape(Rect::xy(x2 - 20, end - 13, 41, 27), PANEL, LINE, 7);
        c.text(
            ["3", "1", "−2"][j as usize],
            5,
            col,
            Rect::xy(x1 - 18, yy - 13, 37, 27),
            0x25,
        );
        c.text(
            ["6", "2", "−4"][j as usize],
            5,
            col,
            Rect::xy(x2 - 20, end - 13, 41, 27),
            0x25,
        );
    }
    c.label("Try an example", x, 337, w, 28, 2, TEXT);
}
fn lab(a: &App, c: &Canvas, x: i32, w: i32) {
    if a.drift_view && a.drift.is_none() {
        c.shape(Rect::xy(x, 150, w, 195), PANEL, LINE, 12);
        c.label("TRANSITION LEARNING", x + 23, 170, w - 46, 23, 5, MINT);
        c.label("Predict a changing world", x + 23, 202, w - 46, 37, 6, TEXT);
        c.text("Four readouts predict the next outcome before seeing it. The stream contains noise and unannounced changes. Compare overall accuracy with the first eight observations after each change.",1,MUTED,Rect::xy(x+24,250,w-55,83),0x10);
        return;
    }
    if let Some(r) = a.drift.as_ref().filter(|_| a.drift_view) {
        c.shape(Rect::xy(x, 150, w, 234), PANEL, LINE, 12);
        c.label("TRANSITION READOUT", x + 18, 161, w / 3, 24, 5, DIM);
        let s = x + w * 43 / 100;
        let e = x + w * 72 / 100;
        c.label("HIDDEN STATE", s, 161, w / 4, 24, 5, DIM);
        c.label("AFTER CHANGE", e, 161, w / 4, 24, 5, DIM);
        for (i, name) in synthera::world::READOUTS.iter().enumerate() {
            let y = 196 + i as i32 * 43;
            c.line(&[(x + 17, y - 4), (x + w - 17, y - 4)], LINE, 1);
            c.label(name, x + 18, y, w / 3, 30, 2, TEXT);
            c.label(
                &format!("{:.1}%", 100. * r.accurate[i] as f64 / r.events as f64),
                s,
                y,
                w / 4,
                30,
                2,
                MINT,
            );
            let early = if r.early == 0 {
                "—".to_string()
            } else {
                format!("{:.1}%", 100. * r.after_change[i] as f64 / r.early as f64)
            };
            c.label(&early, e, y, w / 4, 30, 1, MUTED);
        }
        c.label(
            &format!(
                "Seed {}   ·   {} observations   ·   {} regime changes",
                r.seed, r.events, r.changes
            ),
            x,
            393,
            w,
            26,
            0,
            MUTED,
        );
        return;
    }
    if let Some(r) = &a.report {
        c.shape(Rect::xy(x, 150, w, 272), PANEL, LINE, 12);
        let score = x + w * 45 / 100;
        let p95 = x + w * 78 / 100;
        c.label("METHOD", x + 18, 161, w / 3, 24, 5, DIM);
        c.label("EXACT / TASKS", score, 161, w / 4, 24, 5, DIM);
        c.label("P95 LATENCY", p95, 161, w / 5, 24, 5, DIM);
        for (i, s) in r.rows.iter().enumerate() {
            let y = 189 + i as i32 * 32;
            let color = if i + 1 == r.rows.len() { MINT } else { TEXT };
            c.line(&[(x + 17, y - 3), (x + w - 17, y - 3)], LINE, 1);
            c.label(&s.name, x + 18, y, w / 3, 30, 2, color);
            c.label(
                &format!("{} / {}", s.exact, r.cases),
                score,
                y,
                82,
                30,
                2,
                color,
            );
            let bw = (w / 6 - 21).max(10);
            c.fill(Rect::xy(score + 78, y + 14, bw, 4), LINE);
            c.fill(
                Rect::xy(score + 78, y + 14, bw * s.exact as i32 / r.cases as i32, 4),
                color,
            );
            c.label(&format!("{} µs", s.p95_us), p95, y, w / 5, 30, 1, MUTED);
        }
        c.label(
            &format!(
                "Seed {}   ·   {} candidates per task   ·   8 unseen outputs required",
                r.seed, r.budget
            ),
            x,
            426,
            w,
            26,
            0,
            MUTED,
        );
    } else {
        c.shape(Rect::xy(x, 150, w, 227), PANEL, LINE, 12);
        c.label("BENCHMARK SETUP", x + 23, 171, w - 46, 23, 5, MINT);
        c.label(
            "Which search generalizes?",
            x + 23,
            203,
            w - 46,
            37,
            6,
            TEXT,
        );
        c.text("Give seven solvers the same four demonstrations and candidate budget. Score each proposed program on eight held-out lists, including longer inputs.",1,MUTED,Rect::xy(x+24,251,w-55,65),0x10);
        c.line(&[(x + 24, 320), (x + w - 24, 320)], LINE, 1);
        c.label(
            "Replay, one-way search, two-way search and a quantized neural controller",
            x + 24,
            328,
            w - 48,
            32,
            0,
            TEXT,
        );
    }
}
fn performance(a: &App, c: &Canvas, x: i32, w: i32) {
    let unit = (w - 20) / 3;
    for (i, (name, val)) in [
        ("WORKING SET", metrics::bytes(a.usage.working_set)),
        ("PEAK WORKING SET", metrics::bytes(a.usage.peak)),
        ("DATABASE", metrics::bytes(a.snapshot.bytes)),
    ]
    .into_iter()
    .enumerate()
    {
        let left = x + i as i32 * (unit + 10);
        c.shape(Rect::xy(left, 150, unit, 83), PANEL, LINE, 10);
        c.label(name, left + 15, 161, unit - 27, 20, 5, DIM);
        c.label(&val, left + 14, 183, unit - 27, 34, 6, TEXT);
    }
    c.shape(Rect::xy(x, 247, w, 171), PANEL, LINE, 12);
    c.label("Resident memory", x + 17, 257, w / 2, 27, 2, TEXT);
    c.text(
        "1 second / sample",
        5,
        MUTED,
        Rect::xy(x + w - 161, 258, 142, 24),
        0x26,
    );
    let left = x + 21;
    let right = x + w - 18;
    let base = 394;
    let high = a.samples.iter().max().copied().unwrap_or(1).max(1) as f64 * 1.18;
    for offset in [0, 31, 62, 93] {
        c.line(&[(left, base - offset), (right, base - offset)], LINE, 1);
    }
    let points: Vec<_> = a
        .samples
        .iter()
        .enumerate()
        .map(|(i, n)| {
            (
                right - ((a.samples.len() - i - 1) as i32 * (right - left) / 79),
                base - (*n as f64 / high * 96.) as i32,
            )
        })
        .collect();
    c.line(&points, MINT, 2);
    if let Some(&(xx, yy)) = points.last() {
        c.circle(xx, yy, 3, MINT);
    }
    c.label(
        &format!(
            "{} records   ·   4 MiB SQLite page cache   ·   CPU inference",
            a.snapshot.count
        ),
        x,
        425,
        w,
        27,
        1,
        TEXT,
    );
    let last = a
        .snapshot
        .history
        .last()
        .map(|r| {
            format!(
                "Last turn   /   {}   ·   {} µs before commit   ·   {} steps",
                r[2], r[3], r[4]
            )
        })
        .unwrap_or_else(|| "Last turn   /   No conversation yet".into());
    c.label(&last, x, 456, w, 26, 0, MUTED);
    c.label(
        &format!(
            "Process I/O   /   {} read   ·   {} written",
            metrics::bytes(a.usage.read_bytes),
            metrics::bytes(a.usage.write_bytes)
        ),
        x,
        483,
        w,
        26,
        0,
        MUTED,
    );
    c.label(&a.db.display().to_string(), x, 514, w, 28, 5, DIM);
}
