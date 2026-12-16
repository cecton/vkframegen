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
//! weighted by time.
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
  --models LIST       models to run (default: lsfg,tiny)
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

fn mse(a: &[u8], b: &[u8]) -> f64 {
    let (a, b) = (scored(a), scored(b));
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| u64::from(x.abs_diff(y)).pow(2))
        .sum();
    sum as f64 / a.len() as f64
}

/// MSE of the blend `(1 - t) prev + t next` against `real`.
fn mse_blend(prev: &[u8], next: &[u8], real: &[u8], t: f32) -> f64 {
    let (p, n, r) = (scored(prev), scored(next), scored(real));
    let sum: f64 = p
        .iter()
        .zip(n)
        .zip(r)
        .map(|((&p, &n), &r)| {
            let d = (1.0 - t) * f32::from(p) + t * f32::from(n) - f32::from(r);
            f64::from(d * d)
        })
        .sum();
    sum / p.len() as f64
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
            Model::Lsfg if self.flow_scale != 1.0 => format!("lsfg fs{}", self.flow_scale),
            Model::Lsfg => "lsfg".to_owned(),
            Model::Tiny if self.flow_scale != 1.0 => format!("tiny fs{}", self.flow_scale),
            Model::Tiny => "tiny".to_owned(),
        }
    }
}

/// What one configuration scored: the mean PSNR of each generated frame, and
/// the GPU time per real frame.
struct Measured {
    psnr: Vec<f64>,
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
    let mut sums = vec![0.0f64; generated];
    for &j in windows {
        let w = npy.get(j);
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
            sums[i] += psnr_of(mse(&rgb(&read_back(gpu, buffer)), &w[i + 1]));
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
        psnr: sums.iter().map(|s| s / windows.len() as f64).collect(),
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
    /// Rows of the speed table: `x3 tiny`, µs per real frame.
    speed: Vec<(String, f64)>,
}

impl Report {
    fn add_method(&mut self, method: &str) {
        if !self.methods.iter().any(|m| m == method) {
            self.methods.push(method.to_owned());
        }
    }

    fn add_psnr(&mut self, case: &str, method: &str, value: f64) {
        if !self.cases.iter().any(|c| c == case) {
            self.cases.push(case.to_owned());
        }
        self.psnr
            .insert((case.to_owned(), method.to_owned()), value);
    }

    fn json(&self) -> Value {
        let psnr: BTreeMap<&str, BTreeMap<&str, f64>> =
            self.cases.iter().fold(BTreeMap::new(), |mut acc, c| {
                let row = acc.entry(c.as_str()).or_default();
                for m in &self.methods {
                    if let Some(v) = self.psnr.get(&(c.clone(), m.clone())) {
                        row.insert(m.as_str(), *v);
                    }
                }
                acc
            });
        json!({
            "windows": self.windows,
            "cases": self.cases,
            "methods": self.methods,
            "psnr_db": psnr,
            "micros_per_real_frame": self.speed.iter().cloned().collect::<BTreeMap<_, _>>(),
        })
    }

    /// Print both tables; with `earlier`, each cell also shows its change.
    fn print(&self, earlier: Option<&Value>) {
        let before_psnr = |case: &str, method: &str| earlier?["psnr_db"][case][method].as_f64();
        let before_speed = |name: &str| earlier?["micros_per_real_frame"][name].as_f64();
        let cell = |now: f64, before: Option<f64>, digits: usize| match before {
            Some(b) => format!("{now:.digits$} ({:+.digits$})", now - b),
            None => format!("{now:.digits$}"),
        };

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
        let mut rows = vec![
            std::iter::once("case".to_owned())
                .chain(self.methods.iter().cloned())
                .collect::<Vec<_>>(),
        ];
        for c in &self.cases {
            let mut row = vec![c.clone()];
            for m in &self.methods {
                row.push(match self.psnr.get(&(c.clone(), m.clone())) {
                    Some(&v) => cell(v, before_psnr(c, m), 2),
                    None => "-".to_owned(),
                });
            }
            rows.push(row);
        }
        print_table(&rows);

        println!("\nGPU time per real frame, generated frames included, µs (lower is better)\n");
        let mut rows = vec![vec!["configuration".to_owned(), "µs".to_owned()]];
        for (name, v) in &self.speed {
            rows.push(vec![name.clone(), cell(*v, before_speed(name), 0)]);
        }
        print_table(&rows);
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
        models: vec![Model::Lsfg, Model::Tiny],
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
                        "lsfg" => Ok(Model::Lsfg),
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
    let mut repeat = BTreeMap::new();
    let mut blend = BTreeMap::new();
    for &j in &windows {
        let w = npy.get(j);
        for &n in &args.multipliers {
            for i in 0..n - 1 {
                let real = &w[i as usize + 1];
                let t = (i + 1) as f32 / n as f32;
                *repeat.entry((n, i)).or_insert(0.0) += psnr_of(mse(&w[0], real));
                *blend.entry((n, i)).or_insert(0.0) +=
                    psnr_of(mse_blend(&w[0], &w[n as usize], real, t));
            }
        }
    }
    for (&(n, i), v) in &repeat {
        report.add_psnr(&case(n, i), "repeat", v / windows.len() as f64);
    }
    for (&(n, i), v) in &blend {
        report.add_psnr(&case(n, i), "blend", v / windows.len() as f64);
    }

    let mut configs = Vec::new();
    for &model in &args.models {
        let scales = match model {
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
