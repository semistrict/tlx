//! Test-only IR twin of `tlx_fp_words` (tlx_abi.h).

use cranelift_codegen::ir::{InstBuilder, MemFlags, Value};
use cranelift_frontend::FunctionBuilder;

use super::super::I64;

/// `tlx_fp_words(s, n)` (tlx_abi.h), unrolled for a fixed `n`.
pub(in crate::jit) fn fp_words_ir(b: &mut FunctionBuilder, s: Value, n: usize) -> Value {
    const K0: i64 = 0x2d358dccaa6c78a5u64 as i64;
    const K1: i64 = 0x8bb84b93962eacc9u64 as i64;
    const K2: i64 = 0x4b33a62ed433d4a3u64 as i64;
    const K3: i64 = 0x4d5a2da51de1aa47u64 as i64;
    const K4: i64 = 0xa0761d6478bd642fu64 as i64;
    const K5: i64 = 0xe7037ed1a0b428dbu64 as i64;

    fn wymix(b: &mut FunctionBuilder, x: Value, y: Value) -> Value {
        let lo = b.ins().imul(x, y);
        let hi = b.ins().umulhi(x, y);
        b.ins().bxor(lo, hi)
    }

    fn xor_k(b: &mut FunctionBuilder, x: Value, k: i64) -> Value {
        let c = b.ins().iconst(I64, k);
        b.ins().bxor(x, c)
    }

    let load = |b: &mut FunctionBuilder, i: usize| b.ins().load(I64, MemFlags::trusted(), s, (i * 8) as i32);
    let mix_pair = |b: &mut FunctionBuilder, i: usize, k: i64, h: Value| {
        let w0 = load(b, i);
        let a = xor_k(b, w0, k);
        let w1 = load(b, i + 1);
        let bv = b.ins().bxor(w1, h);
        wymix(b, a, bv)
    };
    let n64 = n as i64;
    let mut h0 = b.ins().iconst(I64, K4 ^ n64);
    if n <= 4 {
        if n == 4 {
            let w0 = load(b, 0);
            let a0 = xor_k(b, w0, K0);
            let w1 = load(b, 1);
            let a1 = xor_k(b, w1, K1);
            let a = wymix(b, a0, a1);
            let w2 = load(b, 2);
            let b0 = xor_k(b, w2, K2);
            let w3 = load(b, 3);
            let b1 = xor_k(b, w3, K3);
            let bv = wymix(b, b0, b1);
            let x = b.ins().bxor(a, h0);
            let y = xor_k(b, bv, K5);
            return wymix(b, x, y);
        }
        let (a, bv) = match n {
            0 => (b.ins().iconst(I64, K0), b.ins().iconst(I64, K1)),
            1 => {
                let w0 = load(b, 0);
                (xor_k(b, w0, K0), b.ins().iconst(I64, K1 ^ (K4 ^ n64)))
            }
            2 => {
                let w0 = load(b, 0);
                let a = xor_k(b, w0, K0);
                let w1 = load(b, 1);
                let bv = xor_k(b, w1, K1);
                (a, bv)
            }
            3 => {
                let w0 = load(b, 0);
                let t0 = xor_k(b, w0, K0);
                let w1 = load(b, 1);
                let t1 = xor_k(b, w1, K1);
                let t = wymix(b, t0, t1);
                let w2 = load(b, 2);
                let a = xor_k(b, w2, K2);
                let bv = xor_k(b, t, K3);
                (a, bv)
            }
            _ => unreachable!(),
        };
        let m = wymix(b, a, bv);
        let x = b.ins().bxor(m, h0);
        let y = b.ins().iconst(I64, K5 ^ n64);
        return wymix(b, x, y);
    }

    let mut h1 = b.ins().iconst(I64, K5 ^ n64);
    let mut h2 = b.ins().iconst(I64, K0 ^ n64);
    let mut h3 = b.ins().iconst(I64, K1 ^ n64);
    let mut i = 0;
    while i + 8 <= n {
        h0 = mix_pair(b, i, K0, h0);
        h1 = mix_pair(b, i + 2, K1, h1);
        h2 = mix_pair(b, i + 4, K2, h2);
        h3 = mix_pair(b, i + 6, K3, h3);
        i += 8;
    }
    if i + 2 <= n {
        h0 = mix_pair(b, i, K0, h0);
        i += 2;
    }
    if i + 2 <= n {
        h1 = mix_pair(b, i, K1, h1);
        i += 2;
    }
    if i + 2 <= n {
        h2 = mix_pair(b, i, K2, h2);
        i += 2;
    }
    if i < n {
        let w = load(b, i);
        let a3 = xor_k(b, w, K3);
        let b3 = xor_k(b, h3, K4);
        h3 = wymix(b, a3, b3);
    }
    let x0 = xor_k(b, h0, K4);
    let x1 = xor_k(b, h1, K5);
    let a = wymix(b, x0, x1);
    let y0 = xor_k(b, h2, K0);
    let y1 = xor_k(b, h3, K1);
    let bv = wymix(b, y0, y1);
    let x = xor_k(b, a, K2);
    let y = xor_k(b, bv, K3 ^ n64);
    wymix(b, x, y)
}
