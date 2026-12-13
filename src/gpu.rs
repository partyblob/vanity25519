//! OpenCL GPU backend (tested on Intel Arc B580 with Intel's compute-runtime).
//!
//! Each work-item runs the same centre ± j·8B Montgomery batches as the CPU engine.
//! The GPU only applies a coarse 4-character bitmap; survivors come back as
//! (work-item, batch, slot, low 48 bits of the public key). The host then runs the
//! exact `PrefixFilter`, rebuilds the private key from the work-item's known
//! starting scalar, and verifies it with an independent scalar multiplication.

use super::*;
use opencl3::command_queue::{CommandQueue, CL_QUEUE_PROFILING_ENABLE};
use opencl3::context::Context;
use opencl3::device::{Device, CL_DEVICE_TYPE_GPU};
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::platform::get_platforms;
use opencl3::program::Program;
use opencl3::types::{CL_BLOCKING, CL_NON_BLOCKING};
use rayon::prelude::*;
use std::ptr;

const KERNEL_SRC: &str = include_str!("gpu.cl");

pub struct GpuConfig {
    /// work-items (independent centres)
    pub g: usize,
    /// table slots (keys per batch = 2n - 1)
    pub n: usize,
    /// batches per kernel launch
    pub batches: usize,
    pub local: usize,
    /// score by '/' count in the Base64 public key instead of prefix matching
    pub slashes: bool,
}

impl Default for GpuConfig {
    fn default() -> Self {
        // Arc B580: n=512 amortises the inversion better; 2^17 items keep the
        // prefix scratch at G·N·40 B = 2.7 GB and the GPU fully busy
        GpuConfig { g: 1 << 17, n: 512, batches: 2, local: 64, slashes: false }
    }
}

/// radix 2^51 → 20 canonical radix-2^13 limbs (the kernel's representation)
pub fn fe_to_r13(x: Fe) -> [u32; 20] {
    let x = x.reduce().0;
    let mut bits = [0u128; 2];
    // pack 5×51 bits into 255 bits
    for k in 0..5 {
        let pos = 51 * k;
        let v = x[k] as u128;
        bits[pos / 128] |= v << (pos % 128);
        if pos % 128 + 51 > 128 {
            bits[pos / 128 + 1] |= v >> (128 - pos % 128);
        }
    }
    let mut o = [0u32; 20];
    for (i, limb) in o.iter_mut().enumerate() {
        let pos = 13 * i;
        let mut v = bits[pos / 128] >> (pos % 128);
        if pos % 128 + 13 > 128 && pos / 128 + 1 < 2 {
            v |= bits[pos / 128 + 1] << (128 - pos % 128);
        }
        *limb = (v & 0x1fff) as u32;
    }
    o
}

/// One GPU bitmap pass. The private key is derived lazily (most hits are rejected
/// by the exact host filter first).
#[derive(Clone, Copy)]
pub struct Hit {
    gid: u32,
    /// scalar offset relative to the work-item's *current* base
    delta: i64,
    pub lo48: u64,
    /// '/' count reported by the GPU (slashes mode only, else 0)
    pub slashes: u32,
}

pub struct GpuSearch {
    pub cfg: GpuConfig,
    pub device_name: String,
    queue: CommandQueue,
    kernel: Kernel,
    _program: Program,
    _context: Context,
    tu: Buffer<u32>,
    tv: Buffer<u32>,
    tnv: Buffer<u32>,
    centre: Buffer<u32>,
    prefix: Buffer<u16>,
    bitmap: Buffer<u32>,
    bitmap5: Buffer<u32>,
    out: Buffer<u32>,
    count: Buffer<u32>,
    cap: usize,
    out_host: Vec<u32>,
    /// centre scalar of each work-item at the start of the next launch
    base: Vec<[u8; 32]>,
    pub bitmap_depth: usize,
    pub overflowed: u64,
    /// total GPU execution time of all launches (from profiling events)
    pub kernel_secs: f64,
}

fn pick_device() -> Result<(Device, String), String> {
    let mut fallback = None;
    for p in get_platforms().map_err(|e| format!("no OpenCL platforms: {e}"))? {
        let pname = p.name().unwrap_or_default();
        let Ok(devs) = p.get_devices(CL_DEVICE_TYPE_GPU) else { continue };
        for d in devs {
            let dev = Device::new(d);
            let name = format!("{} ({})", dev.name().unwrap_or_default(), pname);
            // prefer vendor runtimes over Mesa rusticl
            if !pname.to_lowercase().contains("rusticl") {
                return Ok((dev, name));
            }
            fallback.get_or_insert((dev, name));
        }
    }
    fallback.ok_or_else(|| "no OpenCL GPU found".to_string())
}

impl GpuSearch {
    pub fn new(tbl: &TableW6, cfg: GpuConfig) -> Result<Self, String> {
        if cfg.g % 16 != 0 || cfg.local % 16 != 0 {
            return Err("--gpu-items and --gpu-local must be multiples of 16".into());
        }
        let (device, device_name) = pick_device()?;
        let context = Context::from_device(&device).map_err(|e| format!("context: {e}"))?;
        let queue = CommandQueue::create_default_with_properties(&context, CL_QUEUE_PROFILING_ENABLE, 0)
            .map_err(|e| format!("queue: {e}"))?;
        let extra = std::env::var("VANITY_CL_OPTS").unwrap_or_default();
        // Large register file + SIMD16: the field arithmetic spills badly otherwise
        // (measured on Arc B580: ~0.9 → ~1.5 Gkeys/s). Override with VANITY_CL_OPTS.
        let tuned = if extra.is_empty() && device_name.contains("Intel(R) OpenCL") {
            "-cl-intel-256-GRF-per-thread -DSGSIZE=16 -DINTEL_ASM"
        } else {
            ""
        };
        let mode = if cfg.slashes { "-DSLASHES" } else { "" };
        let opts = format!("-cl-std=CL2.0 -DN={}u -DBATCHES={}u {} {} {}", cfg.n, cfg.batches, mode, tuned, extra);
        // developer override: VANITY_CL_SRC=path/to/kernel.cl (same interface as gpu.cl)
        let src = match std::env::var("VANITY_CL_SRC") {
            Ok(p) => std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?,
            Err(_) => KERNEL_SRC.to_string(),
        };
        let program = Program::create_and_build_from_source(&context, &src, &opts)
            .map_err(|e| format!("kernel build failed:\n{e}"))?;
        let kernel = Kernel::create(&program, "search").map_err(|e| format!("kernel: {e}"))?;

        // Table in [n][32] layout: each entry's 20 limbs are one 128-byte line, so the
        // kernel fetches an entry (the same for the whole sub-group) in two block loads
        let mt = build_mont_table_n(tbl, cfg.n);
        let mut tu_h = vec![0u32; 32 * cfg.n];
        let mut tv_h = vec![0u32; 32 * cfg.n];
        let mut tnv_h = vec![0u32; 32 * cfg.n];
        for j in 0..cfg.n {
            let (u, v, nv) = (fe_to_r13(mt.u[j]), fe_to_r13(mt.v[j]), fe_to_r13(mt.v[j].neg()));
            for l in 0..20 {
                tu_h[j * 32 + l] = u[l];
                tv_h[j * 32 + l] = v[l];
                tnv_h[j * 32 + l] = nv[l];
            }
        }

        // Random starting centres, layout [20][g]
        let starts: Vec<([u8; 32], [u32; 20], [u32; 20])> = (0..cfg.g)
            .into_par_iter()
            .map(|_| {
                let k = random_clamped_key();
                let p = ext_to_mont(&scalar_mult_w6(tbl, &k), mt.c);
                (k, fe_to_r13(p.u), fe_to_r13(p.v))
            })
            .collect();
        let mut centre_h = vec![0u32; 40 * cfg.g];
        let mut base = Vec::with_capacity(cfg.g);
        for (i, (k, u, v)) in starts.iter().enumerate() {
            for l in 0..20 {
                centre_h[l * cfg.g + i] = u[l];
                centre_h[(20 + l) * cfg.g + i] = v[l];
            }
            base.push(*k);
        }

        // Survivor buffer: generous so even the early low-threshold phase rarely overflows
        let cap = (cfg.g * cfg.batches * (2 * cfg.n - 1) / 16).clamp(1 << 16, 1 << 23);

        unsafe {
            let mk = |flags, n: usize| {
                Buffer::<u32>::create(&context, flags, n.max(1), ptr::null_mut()).map_err(|e| format!("alloc: {e}"))
            };
            let mut tu = mk(CL_MEM_READ_ONLY, tu_h.len())?;
            let mut tv = mk(CL_MEM_READ_ONLY, tv_h.len())?;
            let mut tnv = mk(CL_MEM_READ_ONLY, tnv_h.len())?;
            let mut centre = mk(CL_MEM_READ_WRITE, centre_h.len())?;
            let prefix = Buffer::<u16>::create(&context, CL_MEM_READ_WRITE, cfg.n * 20 * cfg.g, ptr::null_mut())
                .map_err(|e| format!("alloc: {e}"))?;
            // slashes mode: bitmap[0] is the minimum '/' count, bitmap5 is unused
            let (bm4_len, bm5_len) = if cfg.slashes { (1, 1) } else { (BM4_WORDS, BM5_WORDS) };
            let bitmap = mk(CL_MEM_READ_ONLY, bm4_len)?;
            let bitmap5 = mk(CL_MEM_READ_ONLY, bm5_len)?;
            let out = mk(CL_MEM_READ_WRITE, 5 * cap)?;
            let count = mk(CL_MEM_READ_WRITE, 1)?;
            let w = |q: &CommandQueue, b: &mut Buffer<u32>, d: &[u32]| {
                q.enqueue_write_buffer(b, CL_BLOCKING, 0, d, &[]).map(|_| ()).map_err(|e| format!("write: {e}"))
            };
            w(&queue, &mut tu, &tu_h)?;
            w(&queue, &mut tv, &tv_h)?;
            w(&queue, &mut tnv, &tnv_h)?;
            w(&queue, &mut centre, &centre_h)?;

            let mut s = GpuSearch {
                cfg,
                device_name,
                queue,
                kernel,
                _program: program,
                _context: context,
                tu,
                tv,
                tnv,
                centre,
                prefix,
                bitmap,
                bitmap5,
                out,
                count,
                cap,
                out_host: vec![0u32; 5 * cap],
                base,
                bitmap_depth: 0,
                overflowed: 0,
                kernel_secs: 0.0,
            };
            if s.cfg.slashes {
                s.set_min_slashes(u32::MAX)?; // report nothing until told otherwise
            } else {
                s.set_bitmap(&vec![0u32; BM4_WORDS], &vec![0u32; BM5_WORDS], 0)?;
            }
            Ok(s)
        }
    }

    /// Resize the survivor buffer to hold every key of a launch (self-test mode).
    pub fn set_cap_all(&mut self) -> Result<(), String> {
        let cap = self.keys_per_launch() as usize;
        self.out = unsafe { Buffer::<u32>::create(&self._context, CL_MEM_READ_WRITE, 5 * cap, ptr::null_mut()) }
            .map_err(|e| format!("alloc: {e}"))?;
        self.out_host = vec![0u32; 5 * cap];
        self.cap = cap;
        Ok(())
    }

    pub fn keys_per_launch(&self) -> u64 {
        (self.cfg.g * self.cfg.batches * (2 * self.cfg.n - 1)) as u64
    }

    pub fn set_bitmap(&mut self, bm4: &[u32], bm5: &[u32], depth: usize) -> Result<(), String> {
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.bitmap, CL_BLOCKING, 0, bm4, &[])
                .map_err(|e| format!("bitmap write: {e}"))?;
            self.queue
                .enqueue_write_buffer(&mut self.bitmap5, CL_BLOCKING, 0, bm5, &[])
                .map_err(|e| format!("bitmap write: {e}"))?;
        }
        self.bitmap_depth = depth;
        Ok(())
    }

    /// Slashes mode: only keys with at least `n` '/' characters are reported.
    pub fn set_min_slashes(&mut self, n: u32) -> Result<(), String> {
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.bitmap, CL_BLOCKING, 0, &[n], &[])
                .map_err(|e| format!("threshold write: {e}"))?;
        }
        self.bitmap_depth = n as usize;
        Ok(())
    }

    pub fn priv_for(&self, h: &Hit) -> [u8; 32] {
        scalar_add_i64(&self.base[h.gid as usize], h.delta)
    }

    /// Runs one launch and returns the bitmap passes. Use `priv_for` to get a hit's key.
    pub fn launch(&mut self) -> Result<Vec<Hit>, String> {
        let cfg = &self.cfg;
        unsafe {
            self.queue
                .enqueue_write_buffer(&mut self.count, CL_NON_BLOCKING, 0, &[0u32], &[])
                .map_err(|e| format!("count reset: {e}"))?;
            let cap = self.cap as u32;
            let ev = ExecuteKernel::new(&self.kernel)
                .set_arg(&self.tu)
                .set_arg(&self.tv)
                .set_arg(&self.tnv)
                .set_arg(&self.centre)
                .set_arg(&self.prefix)
                .set_arg(&self.bitmap)
                .set_arg(&self.bitmap5)
                .set_arg(&self.out)
                .set_arg(&self.count)
                .set_arg(&cap)
                .set_global_work_size(cfg.g)
                .set_local_work_size(cfg.local)
                .enqueue_nd_range(&self.queue)
                .map_err(|e| format!("launch: {e}"))?;
            let mut cnt = [0u32];
            let _ = ev.wait();
            self.kernel_secs += match (ev.profiling_command_start(), ev.profiling_command_end()) {
                (Ok(a), Ok(b)) => (b.saturating_sub(a)) as f64 * 1e-9,
                _ => 0.0,
            };
            self.queue
                .enqueue_read_buffer(&self.count, CL_BLOCKING, 0, &mut cnt, &[])
                .map_err(|e| format!("count read: {e}"))?;
            let n = (cnt[0] as usize).min(self.cap);
            if cnt[0] as usize > self.cap {
                self.overflowed += (cnt[0] as usize - self.cap) as u64;
            }
            if n > 0 {
                self.queue
                    .enqueue_read_buffer(&self.out, CL_BLOCKING, 0, &mut self.out_host[..5 * n], &[])
                    .map_err(|e| format!("out read: {e}"))?;
            }

            let step = 8 * (2 * cfg.n as i64 - 1);
            let adv = step * cfg.batches as i64;
            // deltas are relative to the base *after* this launch's advance
            let surv = self.out_host[..5 * n]
                .chunks_exact(5)
                .map(|r| {
                    let (batch, slot) = (r[1] as i64, r[2]);
                    let j = 8 * (slot & 0x7fff_ffff) as i64;
                    let off = if slot >> 31 == 1 { -j } else { j };
                    Hit {
                        gid: r[0],
                        delta: step * batch + off - adv,
                        lo48: r[3] as u64 | (((r[4] & 0xffff) as u64) << 32),
                        slashes: r[4] >> 16,
                    }
                })
                .collect();
            self.base.par_iter_mut().for_each(|k| *k = scalar_add_i64(k, adv));
            Ok(surv)
        }
    }
}

pub const BM4_WORDS: usize = (1 << 24) / 32;
pub const BM5_WORDS: usize = (1 << 30) / 32;

fn set_bit_range(bits: &mut [u32], lo: u64, hi: u64) {
    let mut i = lo;
    while i < hi && i % 32 != 0 {
        bits[(i / 32) as usize] |= 1 << (i % 32);
        i += 1;
    }
    while i + 32 <= hi {
        bits[(i / 32) as usize] = u32::MAX;
        i += 32;
    }
    while i < hi {
        bits[(i / 32) as usize] |= 1 << (i % 32);
        i += 1;
    }
}

/// Bitmap over the first `chars` Base64 chars (6·chars bits): a bit is set if those
/// chars can begin a match of depth min(len, depth) for some spec.
pub fn build_bitmap(specs: &[PrefixSpec], depth: usize, chars: usize) -> Vec<u32> {
    let mut canon6 = [0u8; 64];
    for (v, c) in canon6.iter_mut().enumerate() {
        *c = b64_index(canon_char(BASE64_CHARS[v])).unwrap() as u8;
    }
    let mut uniq = std::collections::HashSet::new();
    for s in specs {
        let m = s.text.len().min(depth).min(chars);
        let codes: Vec<u8> = s.text[..m]
            .iter()
            .map(|&c| if s.case_sensitive { b64_index(c).unwrap() as u8 } else { b64_index(canon_char(c)).unwrap() as u8 })
            .collect();
        uniq.insert((s.case_sensitive, codes));
    }
    let mut bits = vec![0u32; (1usize << (6 * chars)) / 32];
    for (cs, codes) in uniq {
        // all raw prefixes of length m matching `codes`, each a range over the wildcards
        let mut prefixes: Vec<u64> = vec![0];
        for &c in &codes {
            let opts: Vec<u64> = if cs {
                vec![c as u64]
            } else {
                (0..64u64).filter(|&r| canon6[r as usize] == c).collect()
            };
            prefixes = prefixes.iter().flat_map(|&p| opts.iter().map(move |&o| (p << 6) | o)).collect();
        }
        let span = 6 * (chars - codes.len()) as u32;
        for p in prefixes {
            set_bit_range(&mut bits, p << span, (p + 1) << span);
        }
    }
    bits
}

/// GPU driver loop for vanity search (runs on its own thread).
pub fn gpu_worker(
    tbl: &TableW6,
    specs: &[PrefixSpec],
    pf: &PrefixFilter,
    cfg: GpuConfig,
    tx: std::sync::mpsc::Sender<Entry>,
    status: std::sync::Arc<Mutex<String>>,
) {
    let mut gpu = match GpuSearch::new(tbl, cfg) {
        Ok(g) => g,
        Err(e) => {
            *status.lock().unwrap() = format!("GPU disabled: {e}");
            return;
        }
    };
    *status.lock().unwrap() = format!("GPU: {}", gpu.device_name);
    let start = Instant::now();
    let mut gpu_keys: u64 = 0;
    loop {
        let thresh = THRESHOLD.load(Ordering::Relaxed) as usize;
        let depth = thresh.clamp(1, 4);
        if depth != gpu.bitmap_depth {
            let (b4, b5) = rayon::join(|| build_bitmap(specs, depth, 4), || build_bitmap(specs, depth, 5));
            if let Err(e) = gpu.set_bitmap(&b4, &b5, depth) {
                *status.lock().unwrap() = format!("GPU error: {e}");
                return;
            }
        }
        let hits = match gpu.launch() {
            Ok(s) => s,
            Err(e) => {
                *status.lock().unwrap() = format!("GPU error: {e}");
                return;
            }
        };
        // exact filter in parallel (large prefix lists can produce many bitmap passes)
        let thresh = THRESHOLD.load(Ordering::Relaxed) as usize;
        let hits: Vec<Hit> = if hits.len() > 4096 {
            hits.into_par_iter().filter(|h| pf.pass(h.lo48, thresh)).collect()
        } else {
            hits.into_iter().filter(|h| pf.pass(h.lo48, thresh)).collect()
        };
        for h in hits {
            if !pf.pass(h.lo48, THRESHOLD.load(Ordering::Relaxed) as usize) {
                continue;
            }
            let priv_key = gpu.priv_for(&h);
            let pub_key = x25519_single(tbl, &priv_key);
            let lo = u64::from_le_bytes([pub_key[0], pub_key[1], pub_key[2], pub_key[3], pub_key[4], pub_key[5], 0, 0]);
            if lo != h.lo48 || !is_clamped(&priv_key) {
                eprintln!("GPU result failed CPU verification, skipping");
                continue;
            }
            let (pfx_idx, score, full) = best_match(specs, &pub_key);
            if !(full || score >= THRESHOLD.load(Ordering::Relaxed) as usize) {
                continue;
            }
            let e = Entry { pub_b64: B64.encode(pub_key), priv_b64: B64.encode(priv_key), score, pfx_idx };
            record(e.clone());
            if full {
                let _ = tx.send(e);
                return;
            }
        }
        let k = gpu.keys_per_launch();
        gpu_keys += k;
        TOTAL.fetch_add(k, Ordering::Relaxed);
        let mut st = format!(
            "GPU: {}  |  {}",
            gpu.device_name,
            fmt_rate(gpu_keys as f64 / start.elapsed().as_secs_f64())
        );
        if gpu.overflowed > 0 {
            st += &format!("  |  {} early low-threshold survivors dropped", fmt_count(gpu.overflowed as f64));
        }
        *status.lock().unwrap() = st;
    }
}

/// GPU driver loop for --find-slashes (runs on its own thread).
pub fn gpu_worker_slashes(tbl: &TableW6, mut cfg: GpuConfig, status: std::sync::Arc<Mutex<String>>) {
    cfg.slashes = true;
    let mut gpu = match GpuSearch::new(tbl, cfg) {
        Ok(g) => g,
        Err(e) => {
            *status.lock().unwrap() = format!("GPU disabled: {e}");
            return;
        }
    };
    *status.lock().unwrap() = format!("GPU: {}", gpu.device_name);
    let start = Instant::now();
    let mut gpu_keys: u64 = 0;
    loop {
        // Floor of 8 keeps the host verification load small (~1 in 2M keys) while
        // the top list is still filling up; anything below that is easy to beat.
        let min = (THRESHOLD.load(Ordering::Relaxed) as u32).max(8);
        if min as usize != gpu.bitmap_depth {
            if let Err(e) = gpu.set_min_slashes(min) {
                *status.lock().unwrap() = format!("GPU error: {e}");
                return;
            }
        }
        let hits = match gpu.launch() {
            Ok(s) => s,
            Err(e) => {
                *status.lock().unwrap() = format!("GPU error: {e}");
                return;
            }
        };
        let thresh = THRESHOLD.load(Ordering::Relaxed) as u32;
        let hits: Vec<Hit> = hits.into_iter().filter(|h| h.slashes >= thresh).collect();
        // independent scalar multiplication for each candidate (parallel: early launches can
        // report a few hundred)
        let cands: Vec<(Hit, [u8; 32])> = hits.into_iter().map(|h| (h, gpu.priv_for(&h))).collect();
        let verified: Vec<Entry> = cands
            .into_par_iter()
            .filter_map(|(h, priv_key)| {
                let pub_key = x25519_single(tbl, &priv_key);
                let lo = u64::from_le_bytes([pub_key[0], pub_key[1], pub_key[2], pub_key[3], pub_key[4], pub_key[5], 0, 0]);
                let score = slash_count(&pub_key);
                if lo != h.lo48 || score as u32 != h.slashes || !is_clamped(&priv_key) {
                    eprintln!("GPU result failed CPU verification, skipping");
                    return None;
                }
                Some(Entry { pub_b64: B64.encode(pub_key), priv_b64: B64.encode(priv_key), score, pfx_idx: 0 })
            })
            .collect();
        for e in verified {
            if e.score >= THRESHOLD.load(Ordering::Relaxed) as usize {
                record(e);
            }
        }
        let k = gpu.keys_per_launch();
        gpu_keys += k;
        TOTAL.fetch_add(k, Ordering::Relaxed);
        let mut st = format!(
            "GPU: {}  |  {}",
            gpu.device_name,
            fmt_rate(gpu_keys as f64 / start.elapsed().as_secs_f64())
        );
        if gpu.overflowed > 0 {
            st += &format!("  |  {} survivors dropped", fmt_count(gpu.overflowed as f64));
        }
        *status.lock().unwrap() = st;
    }
}

/// --gpu-selftest: every key the GPU emits must match the CPU, and none may be missing.
/// Runs both kernel variants (prefix and slashes).
pub fn selftest(tbl: &TableW6) -> Result<(), String> {
    selftest_mode(tbl, false)?;
    selftest_mode(tbl, true)
}

fn selftest_mode(tbl: &TableW6, slashes: bool) -> Result<(), String> {
    let cfg = GpuConfig { g: 256, n: 64, batches: 3, local: 64, slashes };
    let mut gpu = GpuSearch::new(tbl, cfg)?;
    println!("device: {}  ({} kernel)", gpu.device_name, if slashes { "slashes" } else { "prefix" });
    if slashes {
        gpu.set_min_slashes(0)?;
    } else {
        gpu.set_bitmap(&vec![u32::MAX; BM4_WORDS], &vec![u32::MAX; BM5_WORDS], 0)?;
    }
    gpu.set_cap_all()?;
    for launch in 0..2 {
        let surv = gpu.launch()?;
        let want = gpu.keys_per_launch() as usize;
        if surv.len() != want {
            return Err(format!("launch {launch}: got {} keys, expected {want}", surv.len()));
        }
        let keys: Vec<([u8; 32], u64, u32)> = surv.iter().map(|h| (gpu.priv_for(h), h.lo48, h.slashes)).collect();
        let uniq: std::collections::HashSet<_> = keys.iter().map(|k| k.0).collect();
        if uniq.len() != want {
            return Err("duplicate key".into());
        }
        let bad = keys
            .par_iter()
            .filter(|(k, lo48, sl)| {
                let p = x25519_single(tbl, k);
                let lo = u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], 0, 0]);
                lo != *lo48 || !is_clamped(k) || (slashes && slash_count(&p) as u32 != *sl)
            })
            .count();
        if bad > 0 {
            return Err(format!("launch {launch}: {bad}/{want} keys mismatch the CPU"));
        }
        println!("launch {launch}: all {want} keys match the CPU reference");
    }
    Ok(())
}

/// --gpu-bench: throughput with a never-matching bitmap.
pub fn bench(tbl: &TableW6, cfg: GpuConfig, secs: f64) -> Result<f64, String> {
    let mut gpu = GpuSearch::new(tbl, cfg)?;
    gpu.launch()?; // warm-up (first launch includes JIT/caches)
    gpu.kernel_secs = 0.0;
    let t = Instant::now();
    let mut keys = 0u64;
    while t.elapsed().as_secs_f64() < secs {
        gpu.launch()?;
        keys += gpu.keys_per_launch();
    }
    let wall = t.elapsed().as_secs_f64();
    eprintln!(
        "GPU busy {:.1}% of wall time; kernel-only rate {:.1} Mkeys/s",
        100.0 * gpu.kernel_secs / wall,
        keys as f64 / gpu.kernel_secs / 1e6
    );
    Ok(keys as f64 / wall)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmaps_never_reject_qualifying_keys() {
        let specs = parse_prefix_list("[s'Cat9z', i'meow', i'l1ly', s'Q', i'ab', s'xyzzy+/']").unwrap();
        let mut rng = Xoshiro256PlusPlus::new(5);
        for depth in 1..=6usize {
            let b4 = build_bitmap(&specs, depth, 4);
            let b5 = build_bitmap(&specs, depth, 5);
            let mut positives = 0;
            for n in 0..200_000 {
                let mut key = [0u8; 32];
                rng.fill_bytes32(&mut key);
                if n % 2 == 0 {
                    // plant a mutated spec prefix
                    let s = &specs[(rng.next_u64() % specs.len() as u64) as usize];
                    let mut chars = B64.encode(key).into_bytes();
                    for (i, &c) in s.text.iter().enumerate() {
                        let opts: Vec<u8> = BASE64_CHARS.iter().copied()
                            .filter(|&x| if s.case_sensitive { x == c } else { match_char(x, c) }).collect();
                        chars[i] = opts[(rng.next_u64() % opts.len() as u64) as usize];
                    }
                    let mut v = 0u64;
                    for &c in &chars[..8] { v = (v << 6) | b64_index(c).unwrap(); }
                    key[..6].copy_from_slice(&v.to_be_bytes()[2..]);
                }
                let (_, score, full) = best_match(&specs, &key);
                if score >= depth || full {
                    positives += 1;
                    let k24 = ((key[0] as usize) << 16) | ((key[1] as usize) << 8) | key[2] as usize;
                    let k30 = ((key[0] as usize) << 22) | ((key[1] as usize) << 14) | ((key[2] as usize) << 6) | (key[3] as usize >> 2);
                    assert!((b4[k24 >> 5] >> (k24 & 31)) & 1 == 1, "bitmap4 rejected depth {depth} score {score}");
                    assert!((b5[k30 >> 5] >> (k30 & 31)) & 1 == 1, "bitmap5 rejected depth {depth} score {score}");
                }
            }
            assert!(positives > 1000, "depth {depth}: too few positives");
        }
    }
}
