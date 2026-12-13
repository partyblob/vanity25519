//! Field-arithmetic microbenchmark for OpenCL kernels.
//!
//! usage: clbench <file.cl> <kernel> <global> <iters> [build options...]
//!
//! Kernel signature: kernel(__global const uint *in, __global uint *out, uint iters)
//!   in:  [16][G]  x (8 LE words, < p), y (8 LE words, < p)
//!   out: [8][G]   canonical result
//! Prints time per launch and a checksum of `out` so variants can be compared.

use opencl3::command_queue::{CommandQueue, CL_QUEUE_PROFILING_ENABLE};
use opencl3::context::Context;
use opencl3::device::{Device, CL_DEVICE_TYPE_GPU};
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::platform::get_platforms;
use opencl3::program::Program;
use opencl3::types::{CL_BLOCKING, CL_NON_BLOCKING};
use std::ptr;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string(&a[1]).unwrap();
    let kname = &a[2];
    let g: usize = a[3].parse().unwrap();
    let iters: u32 = a[4].parse().unwrap();
    let opts = a[5..].join(" ");

    let mut dev = None;
    for p in get_platforms().unwrap() {
        if p.name().unwrap_or_default().to_lowercase().contains("rusticl") {
            continue;
        }
        if let Ok(d) = p.get_devices(CL_DEVICE_TYPE_GPU) {
            if let Some(&d) = d.first() {
                dev = Some(Device::new(d));
                break;
            }
        }
    }
    let dev = dev.expect("no gpu");
    let ctx = Context::from_device(&dev).unwrap();
    let q = CommandQueue::create_default_with_properties(&ctx, CL_QUEUE_PROFILING_ENABLE, 0).unwrap();
    let prog = match Program::create_and_build_from_source(&ctx, &src, &opts) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("build failed: {e}");
            std::process::exit(1)
        }
    };
    let k = Kernel::create(&prog, kname).unwrap();

    // deterministic inputs < p
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut host = vec![0u32; 16 * g];
    for w in 0..16 {
        for i in 0..g {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let mut v = s as u32;
            if w % 8 == 7 {
                v &= 0x3fff_ffff;
            }
            host[w * g + i] = v;
        }
    }
    let mut inb = unsafe { Buffer::<u32>::create(&ctx, CL_MEM_READ_ONLY, 16 * g, ptr::null_mut()).unwrap() };
    let outb = unsafe { Buffer::<u32>::create(&ctx, CL_MEM_READ_WRITE, 8 * g, ptr::null_mut()).unwrap() };
    unsafe { q.enqueue_write_buffer(&mut inb, CL_BLOCKING, 0, &host, &[]).unwrap() };

    let run = || {
        let ev = unsafe {
            ExecuteKernel::new(&k)
                .set_arg(&inb)
                .set_arg(&outb)
                .set_arg(&iters)
                .set_global_work_size(g)
                .set_local_work_size(64)
                .enqueue_nd_range(&q)
                .unwrap()
        };
        ev.wait().unwrap();
        let t0 = ev.profiling_command_start().unwrap();
        let t1 = ev.profiling_command_end().unwrap();
        (t1 - t0) as f64 * 1e-9
    };
    run();
    let t = Instant::now();
    let mut best = f64::MAX;
    for _ in 0..5 {
        best = best.min(run());
    }
    let _ = t;
    let mut out = vec![0u32; 8 * g];
    unsafe { q.enqueue_read_buffer(&outb, CL_NON_BLOCKING, 0, &mut out, &[]).unwrap() };
    q.finish().unwrap();
    let mut h = 0xcbf29ce484222325u64;
    for &w in &out {
        h = (h ^ w as u64).wrapping_mul(0x100000001b3);
    }
    let ops = g as f64 * iters as f64;
    println!(
        "{kname}: {:.3} ms  {:.2} G ops/s  ({:.2} ns/op/item)  checksum {:016x}",
        best * 1e3,
        ops / best / 1e9,
        best * 1e9 / ops * g as f64 / 1e3,
        h
    );
}
