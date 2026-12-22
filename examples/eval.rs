//! Quality and speed of the frame-generation models, through the engine's own
//! passes: `cargo xtask eval` runs it (see its usage below).
//!
//! The held-out windows of `train/dataset.py` are five consecutive frames of
//! a 120 fps recording. For a multiplier N the real frames are window frames
//! 0 and N, and the N−1 frames between them are what the engine generates, at
//! times 1/N … (N−1)/N; the recorded frames at those times are the reference.
//! Each generated frame is scored by its PSNR to the reference on rows
//! 48..1072 (the recording's performance overlay strip is left out, as in
//! training), averaged over the windows. Two baselines frame the scores:
//! repeating the previous real frame, and the blend of the two real frames
//! weighted by time. A second score keeps only the pixels that stay put
//! through the whole window (every channel within `STATIC_STEPS` steps over
//! the five frames), where a HUD sits: the full-frame PSNR barely sees them,
//! since they are few, and a warp that drags them along with the background
//! loses most there. A third keeps the moving pixels within `RING` pixels of
//! a static one, the background around a HUD, which a static pixel leaks
//! into when the warp samples it or the coarse motion field blends the HUD's
//! motion with the background's.
//!
//! The engine runs as the layer runs it: real frame 0 is fed alone (it only
//! primes the history), then real frame 1 with its generated frames, which
//! are read back. The speed is the GPU time of the whole chain per real frame,
//! generated frames included, over back-to-back frames, like
//! `engine_throughput`.
//!
//! It needs a Vulkan device, and the dataset of `train/dataset.py`. Without a
//! device it skips itself (a failure under `VKFRAMEGEN_REQUIRE_GPU=1`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::process::ExitCode;
use std::time::Instant;

use ash::vk;
use serde_json::{Value, json};
use vkframegen::devctx::engine_flow_scale;
use vkframegen::fgi::Model;
use vkframegen::fgi::context::Chain;
use vkframegen::fgi::core::buffer::Buffer;
use vkframegen::fgi::core::commandbuffer::CommandBuffer;
use vkframegen::fgi::core::image::Image;
use vkframegen::fgi::pass::EngineCtx;
use vkframegen::fgi::pass::tiny::snap_flow_scale;
use vkframegen::fgi::pool::resource::ResourcePool;
use vkframegen::fgi::pool::shader::ShaderPool;

#[path = "../tests/common/gpu.rs"]
mod gpu;
#[path = "../tests/common/require_gpu.rs"]
mod require_gpu;

use gpu::{Gpu, download, image, read_back, rgba, submit_and_wait, upload};

const USAGE: &str = "usage: eval [--root DIR] [--windows N] [--models lsfg,tiny]
            [--multipliers 2,3,4] [--flow-scales 1.0,0.5] [--frames N]
            [--out FILE] [--baseline FILE]

  --root DIR          training working directory holding data/test.npy
                      (default: $VKFG_TRAIN_ROOT)
  --windows N         score N windows spread over the file (default: all)
  --models LIST       models to run (default: lsfg,tiny; tiny in a build
                      without the lsfg feature)
  --multipliers LIST  multipliers, 2 to 4 (default: 2,3,4)
  --flow-scales LIST  flow scales, 0.25 to 1.0 (default: 1.0,0.5); tiny runs
                      each at the nearest of 1.0, 0.5 and 0.25
  --frames N          real frames per speed measurement (default: 200)
  --out FILE          write the results as JSON
  --baseline FILE     compare with the JSON of an earlier run";

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// Rows scored: below the recording's performance overlay strip.
const ROWS: std::ops::Range<usize> = 48..1072;
/// Frames in a window.
const SPAN: usize = 5;
/// Largest change of a channel over a window, in 8-bit steps, for its pixel
/// to count as static.
const STATIC_STEPS: u8 = 2;
/// Chebyshev distance, in pixels, from a static pixel within which a moving
/// pixel belongs to the ring around it.
const RING: usize = 8;

/// A `.npy` array of 8-bit values `[windows, SPAN, HEIGHT, WIDTH, 3]`, read
/// one window at a time.
struct Windows {
    file: File,
    count: usize,
    data_offset: u64,
}

impl Windows {
    fn open(path: &str) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut head = [0u8; 10];
        file.read_exact(&mut head)
            .map_err(|e| format!("{path}: {e}"))?;
        if &head[..6] != b"\x93NUMPY" || head[6] != 1 {
            return Err(format!("{path}: not a version 1 .npy file"));
        }
        let len = u16::from_le_bytes([head[8], head[9]]) as usize;
        let mut text = vec![0u8; len];
        file.read_exact(&mut text)
            .map_err(|e| format!("{path}: {e}"))?;
        let text = String::from_utf8_lossy(&text);
        if !text.contains("'|u1'") || !text.contains("'fortran_order': False") {
            return Err(format!("{path}: need C-ordered uint8, got {text}"));
        }
        let shape = text
            .split("'shape': (")
            .nth(1)
            .and_then(|s| s.split(')').next())
            .ok_or_else(|| format!("{path}: no shape in {text}"))?;
        let shape: Vec<usize> = shape
            .split(',')
            .filter_map(|n| n.trim().parse().ok())
            .collect();
        if shape.len() != 5 || shape[1..] != [SPAN, HEIGHT as usize, WIDTH as usize, 3] {
            return Err(format!(
                "{path}: shape {shape:?}, want [N, {SPAN}, {HEIGHT}, {WIDTH}, 3]; \
                 rebuild the dataset with train/dataset.py"
            ));
        }
        let count = shape[0];
        if count == 0 {
            return Err(format!("{path}: no windows"));
        }
        let data_offset = 10 + len as u64;
        let frame_bytes = u64::from(WIDTH * HEIGHT * 3);
        let want = (count as u64)
            .checked_mul(SPAN as u64 * frame_bytes)
            .and_then(|n| n.checked_add(data_offset))
            .ok_or_else(|| format!("{path}: shape {shape:?} is too large"))?;
        let size = file.metadata().map_err(|e| format!("{path}: {e}"))?.len();
        if size != want {
            return Err(format!(
                "{path}: {size} bytes, want {want} for {count} windows (truncated?); \
                 rebuild the dataset with train/dataset.py"
            ));
        }
        Ok(Self {
            file,
            count,
            data_offset,
        })
    }

    /// The `SPAN` RGB frames of window `j`.
    fn get(&mut self, j: usize) -> Vec<Vec<u8>> {
        let frame = (WIDTH * HEIGHT * 3) as usize;
        self.file
            .seek(SeekFrom::Start(
                self.data_offset + (j * SPAN * frame) as u64,
            ))
            .expect("seek");
        (0..SPAN)
            .map(|_| {
                let mut f = vec![0u8; frame];
                self.file.read_exact(&mut f).expect("read window");
                f
            })
            .collect()
    }
}

/// PSNR from a mean squared error on the 0..255 scale.
fn psnr_of(mse: f64) -> f64 {
    if mse <= 0.0 {
        100.0
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

/// The scored part of an RGB frame.
fn scored(frame: &[u8]) -> &[u8] {
    let row = WIDTH as usize * 3;
    &frame[ROWS.start * row..ROWS.end * row]
}

/// Which pixels of the scored rows of `window` are static: no channel moves
/// by more than `STATIC_STEPS` over its frames.
fn static_pixels(window: &[Vec<u8>]) -> Vec<bool> {
    let frames: Vec<&[u8]> = window.iter().map(|f| scored(f)).collect();
    (0..frames[0].len() / 3)
        .map(|px| {
            (3 * px..3 * px + 3).all(|k| {
                let (lo, hi) = frames
                    .iter()
                    .fold((u8::MAX, 0), |(lo, hi), f| (lo.min(f[k]), hi.max(f[k])));
                hi - lo <= STATIC_STEPS
            })
        })
        .collect()
}

/// Which pixels of the scored rows are not in `still` but lie within `RING`
/// pixels (Chebyshev distance) of one that is: `still` dilated by a
/// `2 RING + 1` square, minus `still`. Distances stop at the scored rows,
/// outside which no pixel is known to be static.
fn ring_pixels(still: &[bool]) -> Vec<bool> {
    let w = WIDTH as usize;
    let h = still.len() / w;
    // whether any of `get(0..len)` within `RING` of each index is set, by a
    // running count over the window
    let dilate = |len: usize, get: &dyn Fn(usize) -> bool| -> Vec<bool> {
        let mut out = vec![false; len];
        let mut count = 0usize;
        for k in 0..len + RING {
            if k < len && get(k) {
                count += 1;
            }
            if k > 2 * RING && get(k - 2 * RING - 1) {
                count -= 1;
            }
            if k >= RING {
                out[k - RING] = count > 0;
            }
        }
        out
    };
    let mut rows = vec![false; still.len()];
    for y in 0..h {
        let row = dilate(w, &|x| still[y * w + x]);
        rows[y * w..(y + 1) * w].copy_from_slice(&row);
    }
    let mut ring = vec![false; still.len()];
    for x in 0..w {
        for (y, near) in dilate(h, &|y| rows[y * w + x]).into_iter().enumerate() {
            ring[y * w + x] = near && !still[y * w + x];
        }
    }
    ring
}

/// Mean of `err(k)` over the channels `k` of the scored rows, at the pixels
/// `keep` marks when given; `None` when it marks none.
fn mean_over(channels: usize, keep: Option<&[bool]>, err: impl Fn(usize) -> f64) -> Option<f64> {
    let (sum, count) = (0..channels)
        .filter(|&k| keep.is_none_or(|keep| keep[k / 3]))
        .fold((0.0, 0usize), |(sum, count), k| (sum + err(k), count + 1));
    (count > 0).then(|| sum / count as f64)
}

fn mse(a: &[u8], b: &[u8], keep: Option<&[bool]>) -> Option<f64> {
    let (a, b) = (scored(a), scored(b));
    mean_over(a.len(), keep, |k| f64::from(a[k].abs_diff(b[k])).powi(2))
}

/// MSE of the blend `(1 - t) prev + t next` against `real`.
fn mse_blend(prev: &[u8], next: &[u8], real: &[u8], t: f32, keep: Option<&[bool]>) -> Option<f64> {
    let (p, n, r) = (scored(prev), scored(next), scored(real));
    mean_over(p.len(), keep, |k| {
        let d = (1.0 - t) * f32::from(p[k]) + t * f32::from(n[k]) - f32::from(r[k]);
        f64::from(d * d)
    })
}

/// The pixel masks of a window's masked scores: its static pixels and the
/// ring of moving pixels around them.
struct Masks {
    still: Vec<bool>,
    ring: Vec<bool>,
}

impl Masks {
    fn of(window: &[Vec<u8>]) -> Self {
        let still = static_pixels(window);
        let ring = ring_pixels(&still);
        Self { still, ring }
    }

    /// `mse` over the whole frame, the static pixels and the ring.
    fn score(&self, mse: impl Fn(Option<&[bool]>) -> Option<f64>) -> Scores<f64> {
        Scores {
            all: mse(None).expect("scored rows"),
            still: mse(Some(&self.still)),
            ring: mse(Some(&self.ring)),
        }
    }
}

/// A generated frame's score over the whole frame, and over the static
/// pixels and the ring when there are any.
#[derive(Clone, Copy)]
struct Scores<T> {
    all: T,
    still: Option<T>,
    ring: Option<T>,
}

/// A sum of per-window PSNRs and the number of windows in it.
#[derive(Default, Clone, Copy)]
struct Sum {
    psnr: f64,
    windows: usize,
}

impl Sum {
    fn add(&mut self, mse: Option<f64>) {
        if let Some(mse) = mse {
            self.psnr += psnr_of(mse);
            self.windows += 1;
        }
    }

    fn mean(&self) -> Option<f64> {
        (self.windows > 0).then(|| self.psnr / self.windows as f64)
    }
}

/// Sums of per-window PSNRs, averaged at the end: over every window for the
/// whole frame, over the windows that have any for the static pixels and the
/// ring.
#[derive(Default, Clone, Copy)]
struct Sums {
    all: Sum,
    still: Sum,
    ring: Sum,
}

impl Sums {
    fn add(&mut self, mses: Scores<f64>) {
        self.all.add(Some(mses.all));
        self.still.add(mses.still);
        self.ring.add(mses.ring);
    }

    fn mean(&self) -> Scores<f64> {
        Scores {
            all: self
                .all
                .mean()
                .expect("every window scores the whole frame"),
            still: self.still.mean(),
            ring: self.ring.mean(),
        }
    }
}

/// Opaque RGBA texels back to RGB rows.
fn rgb(rgba: &[u8]) -> Vec<u8> {
    rgba.chunks(4).flat_map(|p| [p[0], p[1], p[2]]).collect()
}

/// A row of the quality table: multiplier `n`, generated frame `i`.
fn case(n: u64, i: u64) -> String {
    format!("x{n} t={}/{n}", i + 1)
}

#[derive(Clone, Copy)]
struct Config {
    model: Model,
    /// The user-facing flow scale.
    flow_scale: f32,
    multiplier: u64,
}

impl Config {
    fn method(&self) -> String {
        match self.model {
            #[cfg(feature = "lsfg")]
            Model::Lsfg if self.flow_scale != 1.0 => format!("lsfg fs{}", self.flow_scale),
            #[cfg(feature = "lsfg")]
            Model::Lsfg => "lsfg".to_owned(),
            Model::Tiny if self.flow_scale != 1.0 => format!("tiny fs{}", self.flow_scale),
            Model::Tiny => "tiny".to_owned(),
        }
    }
}

/// What one configuration scored: the mean PSNR of each generated frame,
/// over the whole frame, its static pixels and the ring around them, and the
/// GPU time per real frame.
struct Measured {
    psnr: Vec<Scores<f64>>,
    micros: f64,
}

/// Run `cfg` over `windows` (indices into `npy`), then time `frames` real
/// frames back to back.
fn measure(
    gpu: &Gpu,
    shaders: &ShaderPool,
    cfg: Config,
    npy: &mut Windows,
    windows: &[usize],
    frames: u64,
) -> Result<Measured, String> {
    let n = cfg.multiplier;
    let generated = (n - 1) as usize;
    let resources = ResourcePool::new(false, engine_flow_scale(cfg.flow_scale));
    let ctx = EngineCtx {
        device: gpu.device.clone(),
        command_pool: gpu.command_pool.clone(),
        descriptor_pool: gpu.descriptor_pool.clone(),
        generation_count: n - 1,
        flow_scale: engine_flow_scale(cfg.flow_scale),
        is_hdr: false,
        model: cfg.model,
        shaders,
        resources: &resources,
    };
    let extent = vk::Extent2D {
        width: WIDTH,
        height: HEIGHT,
    };
    let in_0 = image(gpu, extent, vk::ImageUsageFlags::TRANSFER_DST);
    let in_1 = image(gpu, extent, vk::ImageUsageFlags::TRANSFER_DST);
    let outs: Vec<Image> = (0..generated)
        .map(|_| image(gpu, extent, vk::ImageUsageFlags::TRANSFER_SRC))
        .collect();
    let chain = Chain::with_outputs(&ctx, &in_0, &in_1, outs.clone())
        .map_err(|e| format!("{}: {e}", cfg.method()))?;

    let new_cmd = || {
        let mut cmd = CommandBuffer::new(&gpu.device, &gpu.command_pool).expect("command buffer");
        cmd.begin().expect("begin");
        cmd
    };
    let mut sums = vec![Sums::default(); generated];
    for &j in windows {
        let w = npy.get(j);
        let masks = Masks::of(&w);
        // real frame 0 only primes the history; frame 1 is the next frame
        // and generates the frames between the two
        let mut cmd = new_cmd();
        let _staging0 = upload(gpu, &cmd, &in_0, &rgba(&w[0]));
        chain.dispatch_frame(&cmd, 0).expect("frame 0");
        cmd.end().expect("end");
        submit_and_wait(gpu, &mut cmd);

        let mut cmd = new_cmd();
        let _staging1 = upload(gpu, &cmd, &in_1, &rgba(&w[n as usize]));
        chain.dispatch_frame(&cmd, 1).expect("frame 1");
        let mut readbacks: Vec<Buffer> = Vec::with_capacity(generated);
        for (i, out) in outs.iter().enumerate() {
            chain.dispatch_pass(&cmd, 1, i as u64).expect("pass");
            readbacks.push(download(gpu, &cmd, out));
        }
        cmd.end().expect("end");
        submit_and_wait(gpu, &mut cmd);
        for (i, buffer) in readbacks.iter().enumerate() {
            let frame = rgb(&read_back(gpu, buffer));
            sums[i].add(masks.score(|keep| mse(&frame, &w[i + 1], keep)));
        }
    }

    // speed: `frames` real frames and their generated frames in one
    // submission, after one to bring the GPU to its working clocks
    let run = || {
        let mut cmd = new_cmd();
        for fc in 0..frames {
            chain.dispatch_frame(&cmd, fc).expect("frame");
            for p in 0..generated {
                chain.dispatch_pass(&cmd, fc, p as u64).expect("pass");
            }
        }
        cmd.end().expect("end");
        let start = Instant::now();
        submit_and_wait(gpu, &mut cmd);
        start.elapsed()
    };
    run();
    let repeats = 3;
    let total: std::time::Duration = (0..repeats).map(|_| run()).sum();
    Ok(Measured {
        psnr: sums.iter().map(Sums::mean).collect(),
        micros: total.as_secs_f64() * 1e6 / (repeats as u64 * frames) as f64,
    })
}

/// Everything a run measured, in the order it prints.
#[derive(Default)]
struct Report {
    windows: usize,
    /// Columns of the quality table.
    methods: Vec<String>,
    /// Rows of the quality table.
    cases: Vec<String>,
    psnr: BTreeMap<(String, String), f64>,
    /// The same over the static pixels.
    static_psnr: BTreeMap<(String, String), f64>,
    /// Windows with at least one static pixel, which the static score
    /// averages over.
    static_windows: usize,
    /// Share of the scored pixels that are static, over all windows.
    static_share: f64,
    /// The same over the ring around the static pixels.
    ring_psnr: BTreeMap<(String, String), f64>,
    /// Windows with at least one ring pixel, which the ring score averages
    /// over.
    ring_windows: usize,
    /// Share of the scored pixels in the ring, over all windows.
    ring_share: f64,
    /// Rows of the speed table: `x3 tiny`, µs per real frame.
    speed: Vec<(String, f64)>,
}

impl Report {
    fn add_method(&mut self, method: &str) {
        if !self.methods.iter().any(|m| m == method) {
            self.methods.push(method.to_owned());
        }
    }

    fn add_psnr(&mut self, case: &str, method: &str, scores: Scores<f64>) {
        if !self.cases.iter().any(|c| c == case) {
            self.cases.push(case.to_owned());
        }
        let key = (case.to_owned(), method.to_owned());
        if let Some(still) = scores.still {
            self.static_psnr.insert(key.clone(), still);
        }
        if let Some(ring) = scores.ring {
            self.ring_psnr.insert(key.clone(), ring);
        }
        self.psnr.insert(key, scores.all);
    }

    fn json(&self) -> Value {
        let table = |psnr: &BTreeMap<(String, String), f64>| {
            self.cases.iter().fold(
                BTreeMap::<&str, BTreeMap<&str, f64>>::new(),
                |mut acc, c| {
                    let row = acc.entry(c.as_str()).or_default();
                    for m in &self.methods {
                        if let Some(v) = psnr.get(&(c.clone(), m.clone())) {
                            row.insert(m.as_str(), *v);
                        }
                    }
                    acc
                },
            )
        };
        json!({
            "windows": self.windows,
            "cases": self.cases,
            "methods": self.methods,
            "psnr_db": table(&self.psnr),
            "static_windows": self.static_windows,
            "static_share": self.static_share,
            "static_psnr_db": table(&self.static_psnr),
            "ring_windows": self.ring_windows,
            "ring_share": self.ring_share,
            "ring_psnr_db": table(&self.ring_psnr),
            "micros_per_real_frame": self.speed.iter().cloned().collect::<BTreeMap<_, _>>(),
        })
    }

    /// The table of `psnr` (`key` in the JSON), each cell with its change
    /// from `earlier` when given.
    fn print_psnr(
        &self,
        psnr: &BTreeMap<(String, String), f64>,
        key: &str,
        earlier: Option<&Value>,
    ) {
        let mut rows = vec![
            std::iter::once("case".to_owned())
                .chain(self.methods.iter().cloned())
                .collect::<Vec<_>>(),
        ];
        for c in &self.cases {
            let mut row = vec![c.clone()];
            for m in &self.methods {
                row.push(match psnr.get(&(c.clone(), m.clone())) {
                    Some(&v) => cell(v, earlier.and_then(|e| e[key][c][m].as_f64()), 2),
                    None => "-".to_owned(),
                });
            }
            rows.push(row);
        }
        print_table(&rows);
    }

    /// Print the tables; with `earlier`, each cell also shows its change.
    fn print(&self, earlier: Option<&Value>) {
        let before_speed = |name: &str| earlier?["micros_per_real_frame"][name].as_f64();

        println!(
            "\nPSNR to the recorded frame, dB, mean over {} windows (higher is better)\n",
            self.windows
        );
        if let Some(e) = earlier
            && e["windows"].as_u64() != Some(self.windows as u64)
        {
            println!(
                "note: the baseline scored {} windows, so the changes below compare \
                 different frames\n",
                e["windows"]
            );
        }
        self.print_psnr(&self.psnr, "psnr_db", earlier);

        println!(
            "\nPSNR on the static pixels ({:.1}% of the scored pixels, none moving more \
             than {STATIC_STEPS} steps over the window), dB, mean over the {} windows \
             that have any (higher is better)\n",
            100.0 * self.static_share,
            self.static_windows
        );
        self.print_psnr(&self.static_psnr, "static_psnr_db", earlier);

        println!(
            "\nPSNR on the ring around the static pixels ({:.1}% of the scored pixels, \
             moving but within {RING} pixels of a static one), dB, mean over the {} \
             windows that have any (higher is better)\n",
            100.0 * self.ring_share,
            self.ring_windows
        );
        self.print_psnr(&self.ring_psnr, "ring_psnr_db", earlier);

        println!("\nGPU time per real frame, generated frames included, µs (lower is better)\n");
        let mut rows = vec![vec!["configuration".to_owned(), "µs".to_owned()]];
        for (name, v) in &self.speed {
            rows.push(vec![name.clone(), cell(*v, before_speed(name), 0)]);
        }
        print_table(&rows);
    }
}

/// A table cell: `now`, with its change from `before` when given.
fn cell(now: f64, before: Option<f64>, digits: usize) -> String {
    match before {
        Some(b) => format!("{now:.digits$} ({:+.digits$})", now - b),
        None => format!("{now:.digits$}"),
    }
}

fn print_table(rows: &[Vec<String>]) {
    let columns = rows[0].len();
    let widths: Vec<usize> = (0..columns)
        .map(|c| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0))
        .collect();
    for (k, row) in rows.iter().enumerate() {
        let line: Vec<String> = row
            .iter()
            .zip(&widths)
            .enumerate()
            .map(|(c, (cell, &w))| {
                let pad = " ".repeat(w - cell.chars().count());
                if c == 0 {
                    format!("{cell}{pad}")
                } else {
                    format!("{pad}{cell}")
                }
            })
            .collect();
        println!("{}", line.join("  "));
        if k == 0 {
            println!(
                "{}",
                "-".repeat(widths.iter().sum::<usize>() + 2 * (columns - 1))
            );
        }
    }
}

struct Args {
    root: String,
    windows: Option<usize>,
    models: Vec<Model>,
    multipliers: Vec<u64>,
    flow_scales: Vec<f32>,
    frames: u64,
    out: Option<String>,
    baseline: Option<String>,
}

fn parse_list<T: std::str::FromStr>(flag: &str, value: &str) -> Result<Vec<T>, String> {
    value
        .split(',')
        .map(|v| {
            v.trim()
                .parse()
                .map_err(|_| format!("{flag}: bad value {v:?}"))
        })
        .collect()
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut parsed = Args {
        root: std::env::var("VKFG_TRAIN_ROOT").unwrap_or_default(),
        windows: None,
        models: vec![
            #[cfg(feature = "lsfg")]
            Model::Lsfg,
            Model::Tiny,
        ],
        multipliers: vec![2, 3, 4],
        flow_scales: vec![1.0, 0.5],
        frames: 200,
        out: None,
        baseline: None,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        match flag.as_str() {
            "--root" => parsed.root = value()?,
            "--windows" => {
                let n: usize = value()?.parse().map_err(|_| "--windows: bad number")?;
                if n == 0 {
                    return Err("--windows needs at least 1".to_owned());
                }
                parsed.windows = Some(n);
            }
            "--models" => {
                parsed.models = value()?
                    .split(',')
                    .map(|m| match m.trim() {
                        #[cfg(feature = "lsfg")]
                        "lsfg" => Ok(Model::Lsfg),
                        #[cfg(not(feature = "lsfg"))]
                        "lsfg" => Err("--models: lsfg needs `cargo xtask eval --lsfg`".to_owned()),
                        "tiny" => Ok(Model::Tiny),
                        other => Err(format!("--models: unknown model {other:?}")),
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--multipliers" => {
                parsed.multipliers = parse_list("--multipliers", &value()?)?;
                if parsed.multipliers.iter().any(|n| !(2..=4).contains(n)) {
                    return Err("--multipliers: need values from 2 to 4".to_owned());
                }
            }
            "--flow-scales" => {
                parsed.flow_scales = parse_list("--flow-scales", &value()?)?;
                if parsed.flow_scales.iter().any(|s| !(0.25..=1.0).contains(s)) {
                    return Err("--flow-scales: need values from 0.25 to 1.0".to_owned());
                }
            }
            "--frames" => {
                parsed.frames = value()?.parse().map_err(|_| "--frames: bad number")?;
                if parsed.frames == 0 {
                    return Err("--frames needs at least 1".to_owned());
                }
            }
            "--out" => parsed.out = Some(value()?),
            "--baseline" => parsed.baseline = Some(value()?),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if parsed.root.is_empty() {
        return Err("no --root and no $VKFG_TRAIN_ROOT".to_owned());
    }
    Ok(parsed)
}

fn run(args: Args) -> Result<(), String> {
    let path = format!("{}/data/test.npy", args.root);
    let mut npy = Windows::open(&path)?;
    let windows: Vec<usize> = match args.windows {
        Some(n) if n < npy.count => (0..n).map(|k| k * npy.count / n).collect(),
        _ => (0..npy.count).collect(),
    };
    let earlier = match &args.baseline {
        Some(file) => Some(
            serde_json::from_str::<Value>(
                &std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?,
            )
            .map_err(|e| format!("{file}: {e}"))?,
        ),
        None => None,
    };
    let Some(gpu) = Gpu::open() else {
        require_gpu::skip("eval skipped: no usable Vulkan device");
        return Ok(());
    };
    let shaders = ShaderPool::new();

    let mut report = Report {
        windows: windows.len(),
        ..Report::default()
    };

    // the baselines need no device: the frames alone
    report.add_method("repeat");
    report.add_method("blend");
    let mut repeat = BTreeMap::<_, Sums>::new();
    let mut blend = BTreeMap::<_, Sums>::new();
    let mut static_count = 0usize;
    let mut ring_count = 0usize;
    let mut scored_count = 0usize;
    for &j in &windows {
        let w = npy.get(j);
        let masks = Masks::of(&w);
        let count = masks.still.iter().filter(|&&s| s).count();
        let ring = masks.ring.iter().filter(|&&s| s).count();
        static_count += count;
        ring_count += ring;
        scored_count += masks.still.len();
        report.static_windows += usize::from(count > 0);
        report.ring_windows += usize::from(ring > 0);
        for &n in &args.multipliers {
            for i in 0..n - 1 {
                let real = &w[i as usize + 1];
                let t = (i + 1) as f32 / n as f32;
                repeat
                    .entry((n, i))
                    .or_default()
                    .add(masks.score(|keep| mse(&w[0], real, keep)));
                blend
                    .entry((n, i))
                    .or_default()
                    .add(masks.score(|keep| mse_blend(&w[0], &w[n as usize], real, t, keep)));
            }
        }
    }
    report.static_share = static_count as f64 / scored_count as f64;
    report.ring_share = ring_count as f64 / scored_count as f64;
    for (&(n, i), v) in &repeat {
        report.add_psnr(&case(n, i), "repeat", v.mean());
    }
    for (&(n, i), v) in &blend {
        report.add_psnr(&case(n, i), "blend", v.mean());
    }

    let mut configs = Vec::new();
    for &model in &args.models {
        let scales = match model {
            #[cfg(feature = "lsfg")]
            Model::Lsfg => args.flow_scales.clone(),
            Model::Tiny => {
                let mut snapped: Vec<f32> = Vec::new();
                for &s in &args.flow_scales {
                    let s = 1.0 / snap_flow_scale(engine_flow_scale(s));
                    if !snapped.contains(&s) {
                        snapped.push(s);
                    }
                }
                snapped
            }
        };
        for flow_scale in scales {
            for &multiplier in &args.multipliers {
                configs.push(Config {
                    model,
                    flow_scale,
                    multiplier,
                });
            }
        }
    }
    for cfg in configs {
        eprintln!("eval: {} x{} ...", cfg.method(), cfg.multiplier);
        let measured = measure(&gpu, &shaders, cfg, &mut npy, &windows, args.frames)?;
        report.add_method(&cfg.method());
        for (i, v) in measured.psnr.iter().enumerate() {
            report.add_psnr(&case(cfg.multiplier, i as u64), &cfg.method(), *v);
        }
        report.speed.push((
            format!("{} x{}", cfg.method(), cfg.multiplier),
            measured.micros,
        ));
    }

    report.print(earlier.as_ref());
    if let Some(file) = &args.out {
        let text = serde_json::to_string_pretty(&report.json()).expect("json");
        std::fs::write(file, text + "\n").map_err(|e| format!("{file}: {e}"))?;
        eprintln!("eval: wrote {file}");
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match parse_args(&args).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("eval: {e}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}
