//! Raw Linux x86_64 ROCr/HSA runtime ABI (single-producer AQL queue, no HIP/C++ wrapper).

use super::Kernel;
use std::{
    cell::{OnceCell, RefCell},
    ffi::{CStr, c_char, c_void},
    ptr,
    sync::atomic::{AtomicU32, Ordering},
};

const COUNT: usize = 4096;
const STRIDE: usize = 512;

#[repr(C)]
struct Queue {
    kind: u32,
    features: u32,
    base: *mut Packet,
    doorbell: u64,
    size: u32,
    reserved: u32,
    id: u64,
}

#[repr(C, align(64))]
struct Packet {
    header: AtomicU32,
    workgroup: [u16; 3],
    reserved: u16,
    grid: [u32; 3],
    private: u32,
    group: u32,
    object: u64,
    args: *mut u8,
    reserved2: u64,
    completion: u64,
}

const _: () = assert!(size_of::<Packet>() == 64 && size_of::<Queue>() == 40);

/// HSA handles (agents, pools, symbols, readers, executables, signals) are opaque `u64`s.
type Visit = unsafe extern "C" fn(u64, *mut c_void) -> u32;

#[link(name = "hsa-runtime64")]
unsafe extern "C" {
    fn hsa_init() -> u32;
    fn hsa_status_string(status: u32, msg: *mut *const c_char) -> u32;
    fn hsa_iterate_agents(visit: Visit, ctx: *mut c_void) -> u32;
    fn hsa_agent_get_info(agent: u64, attr: u32, out: *mut c_void) -> u32;
    fn hsa_amd_agent_iterate_memory_pools(agent: u64, visit: Visit, ctx: *mut c_void) -> u32;
    fn hsa_amd_memory_pool_get_info(pool: u64, attr: u32, out: *mut c_void) -> u32;
    fn hsa_amd_memory_pool_allocate(pool: u64, bytes: usize, flags: u32, out: *mut *mut u8) -> u32;
    fn hsa_amd_agents_allow_access(
        count: u32,
        agents: *const u64,
        flags: *const u32,
        ptr: *mut u8,
    ) -> u32;
    fn hsa_memory_copy(dst: *mut u8, src: *const u8, size: usize) -> u32;
    fn hsa_queue_create(
        gpu: u64,
        size: u32,
        kind: u32,
        cb: *const c_void,
        ctx: *mut c_void,
        private: u32,
        group: u32,
        out: *mut *mut Queue,
    ) -> u32;
    fn hsa_queue_add_write_index_relaxed(q: *mut Queue, n: u64) -> u64;
    fn hsa_signal_create(initial: i64, count: u32, agents: *const u64, out: *mut u64) -> u32;
    fn hsa_signal_store_relaxed(signal: u64, v: i64);
    fn hsa_signal_store_screlease(signal: u64, v: i64);
    fn hsa_signal_wait_scacquire(signal: u64, cond: u32, v: i64, timeout: u64, wait: u32) -> i64;
    fn hsa_code_object_reader_create_from_memory(src: *const u8, n: usize, out: *mut u64) -> u32;
    fn hsa_executable_create_alt(
        profile: u32,
        round: u32,
        options: *const c_char,
        out: *mut u64,
    ) -> u32;
    fn hsa_executable_load_agent_code_object(
        exe: u64,
        agent: u64,
        reader: u64,
        options: *const c_char,
        out: *mut u64,
    ) -> u32;
    fn hsa_executable_freeze(exe: u64, options: *const c_char) -> u32;
    fn hsa_code_object_reader_destroy(reader: u64) -> u32;
    fn hsa_executable_get_symbol_by_name(
        exe: u64,
        name: *const c_char,
        agent: *const u64,
        out: *mut u64,
    ) -> u32;
    fn hsa_executable_symbol_get_info(sym: u64, attr: u32, out: *mut c_void) -> u32;
    fn hsa_amd_profiling_set_profiler_enabled(q: *mut Queue, enable: i32) -> u32;
    fn hsa_amd_profiling_get_dispatch_time(agent: u64, signal: u64, t: *mut [u64; 2]) -> u32;
    fn hsa_system_get_info(attr: u32, out: *mut c_void) -> u32;
    fn hsa_signal_destroy(s: u64) -> u32;
}

#[track_caller]
fn check(status: u32) {
    if status != 0 {
        let mut msg = ptr::null();
        unsafe {
            hsa_status_string(status, &mut msg);
            if !msg.is_null() {
                panic!("ROCr: {:?}", CStr::from_ptr(msg));
            }
        }
        panic!("ROCr error {status}")
    }
}

unsafe extern "C" fn agent(a: u64, ctx: *mut c_void) -> u32 {
    unsafe {
        let mut name = [0u8; 64];
        let mut kind = 0u32;
        let mut s = hsa_agent_get_info(a, 0, name.as_mut_ptr().cast());
        if s != 0 {
            return s;
        }
        s = hsa_agent_get_info(a, 17, ptr::from_mut(&mut kind).cast());
        if s != 0 {
            return s;
        }
        let agents = &mut *ctx.cast::<[u64; 2]>();
        if kind == 0 {
            agents[0] = a;
        } else if name.starts_with(b"gfx1100\0") {
            agents[1] = a;
        }
        0
    }
}

unsafe extern "C" fn pool(p: u64, ctx: *mut c_void) -> u32 {
    unsafe {
        let mut segment = 0u32;
        let mut flags = 0u32;
        let s = hsa_amd_memory_pool_get_info(p, 0, ptr::from_mut(&mut segment).cast());
        if s != 0 || segment != 0 {
            return s;
        }
        let s = hsa_amd_memory_pool_get_info(p, 1, ptr::from_mut(&mut flags).cast());
        if s != 0 {
            return s;
        }
        let info = &mut *ctx.cast::<(u32, u64)>();
        if flags & info.0 != 0 {
            info.1 = p;
        }
        0
    }
}

fn find_pool(agent: u64, flag: u32) -> u64 {
    let mut ctx = (flag, 0u64);
    unsafe {
        check(hsa_amd_agent_iterate_memory_pools(
            agent,
            pool,
            ptr::from_mut(&mut ctx).cast(),
        ));
    }
    assert_ne!(ctx.1, 0, "missing HSA pool");
    ctx.1
}

fn allocate(pool: u64, n: usize) -> *mut u8 {
    let mut p = ptr::null_mut();
    unsafe { check(hsa_amd_memory_pool_allocate(pool, n, 0, &mut p)) };
    p
}

fn signal() -> u64 {
    let mut s = 0;
    unsafe { check(hsa_signal_create(1, 0, ptr::null(), &mut s)) };
    s
}

struct State {
    gpu: u64,
    device: u64,
    exe: u64,
    queue: *mut Queue,
    args: *mut u8,
    done: u64,
    first: u64,
    pending: usize,
    profile: usize,
    names: Vec<(u64, String)>,
}

thread_local! {
    static STATE: OnceCell<RefCell<State>> = const { OnceCell::new() };
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    STATE.with(|cell| {
        f(&mut cell
            .get()
            .expect("GPU not initialized on this thread")
            .borrow_mut())
    })
}

pub(super) fn start_gpu(code: &'static [u8]) {
    unsafe {
        check(hsa_init());
        let mut ids = [0u64; 2];
        check(hsa_iterate_agents(agent, ptr::from_mut(&mut ids).cast()));
        let [cpu, gpu] = ids;
        assert!(cpu != 0 && gpu != 0, "CPU or gfx1100 agent not found");

        // Pool flags: 4 = coarse-grained VRAM on GPU, 1 = kernarg pool on CPU.
        let device = find_pool(gpu, 4);
        let args = allocate(find_pool(cpu, 1), COUNT * STRIDE);
        check(hsa_amd_agents_allow_access(1, &gpu, ptr::null(), args));
        ptr::write_bytes(args, 0, COUNT * STRIDE);

        let mut queue = ptr::null_mut();
        check(hsa_queue_create(
            gpu,
            COUNT as u32,
            1,
            ptr::null(),
            ptr::null_mut(),
            u32::MAX,
            u32::MAX,
            &mut queue,
        ));

        let mut reader = 0;
        let mut exe = 0;
        check(hsa_code_object_reader_create_from_memory(
            code.as_ptr(),
            code.len(),
            &mut reader,
        ));
        check(hsa_executable_create_alt(1, 0, ptr::null(), &mut exe));
        check(hsa_executable_load_agent_code_object(
            exe,
            gpu,
            reader,
            ptr::null(),
            ptr::null_mut(),
        ));
        check(hsa_executable_freeze(exe, ptr::null()));
        check(hsa_code_object_reader_destroy(reader));

        let state = State {
            gpu,
            device,
            exe,
            queue,
            args,
            done: signal(),
            first: 0,
            pending: 0,
            profile: std::env::var("MGIP_GFX1100_PROFILE_STEP")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            names: Vec::new(),
        };
        STATE.with(|c| assert!(c.set(RefCell::new(state)).is_ok()));
    }
}

pub(super) fn vram(n: usize) -> u64 {
    with(|state| allocate(state.device, n) as u64)
}

pub(super) unsafe fn transfer(dst: u64, src: u64, n: usize) {
    unsafe {
        check(hsa_memory_copy(dst as *mut u8, src as *const u8, n));
    }
}

pub(super) fn lookup(name: &CStr) -> Kernel {
    with(|s| unsafe {
        let mut sym = 0;
        check(hsa_executable_get_symbol_by_name(
            s.exe,
            name.as_ptr(),
            &s.gpu,
            &mut sym,
        ));

        let mut k = Kernel {
            object: 0,
            group: 0,
            private: 0,
        };
        let mut bytes = 0u32;
        check(hsa_executable_symbol_get_info(
            sym,
            22,
            ptr::from_mut(&mut k.object).cast(),
        ));
        check(hsa_executable_symbol_get_info(
            sym,
            13,
            ptr::from_mut(&mut k.group).cast(),
        ));
        check(hsa_executable_symbol_get_info(
            sym,
            14,
            ptr::from_mut(&mut k.private).cast(),
        ));
        check(hsa_executable_symbol_get_info(
            sym,
            11,
            ptr::from_mut(&mut bytes).cast(),
        ));
        assert!(bytes as usize <= STRIDE);

        if s.profile > 0 {
            s.names
                .push((k.object, name.to_string_lossy().into_owned()));
        }
        k
    })
}

pub(super) fn dispatch(k: Kernel, groups: u32, width: u16, params: &[u64]) {
    with(|s| unsafe {
        assert!(s.pending < COUNT && params.len() <= 24 && groups > 0);
        let slot = (s.first as usize + s.pending) % COUNT;
        let a = s.args.add(slot * STRIDE);

        // Zero the full explicit parameter area so stale bytes cannot alias implicit AMDHSA args.
        ptr::write_bytes(a, 0, 24 * size_of::<u64>());
        ptr::copy_nonoverlapping(params.as_ptr(), a.cast(), params.len());

        let p = s.packet(s.pending);
        // Header stays invalid until flush_gpu publishes the whole batch.
        (*p).workgroup = [width, 1, 1];
        (*p).grid = [groups * u32::from(width), 1, 1];
        (*p).private = k.private;
        (*p).group = k.group;
        (*p).object = k.object;
        (*p).args = a;
        (*p).completion = 0;
        s.pending += 1;
    })
}

pub(super) fn flush_gpu() {
    with(|s| unsafe {
        if s.pending == 0 {
            return;
        }
        let last = s.pending - 1;
        let large_batch = s.pending > 100;
        if large_batch && s.profile > 0 {
            s.profile -= 1;
            if s.profile == 0 {
                check(hsa_amd_profiling_set_profiler_enabled(s.queue, 1));
                for i in 0..last {
                    (*s.packet(i)).completion = signal();
                }
            }
        }
        let profile = s.profile == 0 && !s.names.is_empty() && large_batch;

        hsa_signal_store_relaxed(s.done, 1);
        (*s.packet(last)).completion = s.done;
        let first = hsa_queue_add_write_index_relaxed(s.queue, s.pending as u64);
        assert_eq!(first, s.first);

        for i in 0..s.pending {
            // 1D kernel dispatch + barrier; system fence scope at batch boundaries, agent inside.
            let acquire = if i == 0 { 2 } else { 1 };
            let release = if i == last { 2 } else { 1 };
            let word = (1 << 16) | 2 | (1 << 8) | (acquire << 9) | (release << 11);
            (*s.packet(i)).header.store(word, Ordering::Release);
        }
        hsa_signal_store_screlease((*s.queue).doorbell, (first + last as u64) as i64);

        loop {
            match hsa_signal_wait_scacquire(s.done, 2, 1, u64::MAX, 1) {
                0 => break,
                n if n < 0 => panic!("AQL error {n}"),
                _ => {}
            }
        }
        if profile {
            s.report();
        }
        s.first += s.pending as u64;
        s.pending = 0;
    })
}

impl State {
    unsafe fn packet(&self, i: usize) -> *mut Packet {
        unsafe { (*self.queue).base.add((self.first as usize + i) % COUNT) }
    }

    unsafe fn report(&mut self) {
        unsafe {
            let mut hz = 0u64;
            check(hsa_system_get_info(3, ptr::from_mut(&mut hz).cast()));
            let mut prev = 0;
            let us = 1e6 / hz as f64;
            for i in 0..self.pending {
                let p = &*self.packet(i);
                let mut time = [0, 0];
                check(hsa_amd_profiling_get_dispatch_time(
                    self.gpu,
                    p.completion,
                    &mut time,
                ));
                let name = self
                    .names
                    .iter()
                    .find(|n| n.0 == p.object)
                    .map_or("?", |n| n.1.as_str());
                let args = p.args.cast::<u64>();
                let (groups, rows) = match name {
                    "mv_i8.kd" | "matrix_i8.kd" => (*args.add(7), *args.add(8)),
                    "matrix.kd" => (*args.add(5), *args.add(6)),
                    _ => (0, 0),
                };
                let gap = if prev == 0 {
                    0.
                } else {
                    (time[0] as f64 - prev as f64) * us
                };
                eprintln!(
                    "profile {name} {:.3} {gap:.3} {groups} {rows}",
                    (time[1] - time[0]) as f64 * us
                );
                if p.completion != self.done {
                    check(hsa_signal_destroy(p.completion));
                }
                prev = time[1];
            }
            self.names.clear();
            check(hsa_amd_profiling_set_profiler_enabled(self.queue, 0));
        }
    }
}
