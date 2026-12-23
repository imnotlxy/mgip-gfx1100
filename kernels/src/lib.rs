#![no_std]
#![feature(
    abi_gpu_kernel,
    link_llvm_intrinsics,
    simd_ffi,
    portable_simd,
    f16,
    gpu_intrinsics,
    core_intrinsics
)]
#![allow(
    internal_features,
    improper_ctypes,
    improper_ctypes_definitions,
    unsafe_op_in_unsafe_fn
)]

//! Native gfx1100 Wave32 device kernels.
//! All entry points are unsafe FFI boundaries; the host validates shapes, pointers, and grid sizes.

mod attention;
mod draft;
mod fused;
mod linear;
mod vision;

use core::{array::from_fn, intrinsics::assume, mem::transmute, simd::Simd};

type H16 = Simd<f16, 16>;
type F8 = Simd<f32, 8>;
type I8 = Simd<i32, 8>;
type I4 = Simd<i32, 4>;
type U2 = Simd<u32, 2>;

unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.amdgcn.workitem.id.x"]
    fn tid() -> u32;
    #[link_name = "llvm.amdgcn.workgroup.id.x"]
    fn gid() -> u32;
    #[link_name = "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16"]
    fn mma(a: H16, b: H16, c: F8) -> F8;
    #[link_name = "llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32"]
    fn mma8(sa: bool, a: I4, sb: bool, b: I4, c: I8, sat: bool) -> I8;
    #[link_name = "llvm.amdgcn.sudot4"]
    fn dot4(sa: bool, a: i32, sb: bool, b: i32, c: i32, sat: bool) -> i32;
    #[link_name = "llvm.amdgcn.mov.dpp.i32"]
    fn dpp(x: u32, ctrl: u32, row: u32, bank: u32, bound: bool) -> u32;
    #[link_name = "llvm.amdgcn.ds.bpermute"]
    fn perm(l: u32, x: u32) -> u32;
    #[link_name = "llvm.amdgcn.sched.barrier"]
    fn sched(mask: u32);
    #[link_name = "llvm.amdgcn.rsq.f32"]
    fn rsq(v: f32) -> f32;
    #[link_name = "llvm.amdgcn.exp2.f32"]
    fn exp2(v: f32) -> f32;
    #[link_name = "llvm.amdgcn.sin.f32"]
    fn sin(v: f32) -> f32;
    #[link_name = "llvm.amdgcn.cos.f32"]
    fn cos(v: f32) -> f32;
    #[link_name = "llvm.floor.f32"]
    fn floor(v: f32) -> f32;
    #[link_name = "llvm.rint.f32"]
    fn rint(v: f32) -> f32;
    #[link_name = "llvm.fma.f32"]
    fn fma(x: f32, y: f32, z: f32) -> f32;
}

#[inline(always)]
unsafe fn lane() -> usize {
    let l = tid();
    assume(l < 32);
    l as usize
}

#[inline(always)]
unsafe fn group() -> usize {
    gid() as usize
}

#[inline(always)]
unsafe fn idx() -> usize {
    group() * 32 + lane()
}

#[inline(always)]
unsafe fn swap(x: f32, mask: u32) -> f32 {
    f32::from_bits(perm(((tid() & 31) ^ mask) * 4, x.to_bits()))
}

/// Full-wave butterfly reduction via DPP within 16-lane rows, then a single cross-half permute.
#[inline(always)]
unsafe fn reduce(mut a: f32, op: impl Fn(f32, f32) -> f32) -> f32 {
    a = op(a, f32::from_bits(dpp(a.to_bits(), 0xb1, 15, 15, true)));
    a = op(a, f32::from_bits(dpp(a.to_bits(), 0x4e, 15, 15, true)));
    a = op(a, f32::from_bits(dpp(a.to_bits(), 0x141, 15, 15, true)));
    a = op(a, f32::from_bits(dpp(a.to_bits(), 0x140, 15, 15, true)));
    op(a, swap(a, 16))
}

#[inline(always)]
unsafe fn sum(a: f32) -> f32 {
    reduce(a, |x, y| x + y)
}

#[inline(always)]
unsafe fn max(a: f32) -> f32 {
    reduce(a, f32::max)
}

#[inline(always)]
unsafe fn min(a: f32) -> f32 {
    reduce(a, f32::min)
}

#[inline(always)]
unsafe fn ex(x: f32) -> f32 {
    exp2(x * core::f32::consts::LOG2_E)
}

#[inline(always)]
unsafe fn sigmoid(x: f32) -> f32 {
    1. / (1. + ex(-x))
}

#[inline(always)]
fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

#[inline(always)]
fn round_bf(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits((u + 32767 + ((u >> 16) & 1)) & 0xffff0000)
}

/// Compile-time unroll to keep register tiles out of scratch (private) memory.
macro_rules! unroll {
    (2,$i:ident,$body:block)=>{{let $i:usize=0;$body let $i:usize=1;$body}};
    (4,$i:ident,$body:block)=>{unroll!(2,b, {let $i=b*2;$body let $i=b*2+1;$body})};
    (8,$i:ident,$body:block)=>{unroll!(4,b, {let $i=b*2;$body let $i=b*2+1;$body})};
    (16,$i:ident,$body:block)=>{unroll!(8,b, {let $i=b*2;$body let $i=b*2+1;$body})};
}

use unroll;
