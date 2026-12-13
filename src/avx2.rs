//! AVX2 4-lane field arithmetic and the vectorised Montgomery centre±j batch.
//!
//! Each `Fe4` holds four independent GF(2^255-19) elements, one per 64-bit lane,
//! in radix 2^25.5 (10 limbs alternating 26/25 bits) so `vpmuludq`
//! (32×32→64, four at a time) can do the limb products.
//!
//! Lane c of every vector corresponds to batch-inversion chain c, so the
//! scalar engine's 4 interleaved chains map 1:1 onto SIMD lanes.
//!
//! Bounds (unsigned, no signed tricks):
//!  * "reduced" = mul/sq output: even limbs < 2^26, odd limbs < 2^25 (+tiny on 1, 5)
//!  * `sub(b)` adds 2p, so it needs b reduced (or b = reduced + A); output < 2^27.6
//!  * `mul` needs every limb < 2^27.6 so that b·19 < 2^32 and sums fit in u64.

#![allow(unused_unsafe)]

use super::*;
use std::arch::x86_64::*;

const M26: i64 = (1 << 26) - 1;
const M25: i64 = (1 << 25) - 1;

#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct Fe4(pub [__m256i; 10]);

#[inline(always)]
fn splat(x: u64) -> __m256i {
    unsafe { _mm256_set1_epi64x(x as i64) }
}
#[inline(always)]
fn vadd(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_add_epi64(a, b) }
}
#[inline(always)]
fn vsub(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_sub_epi64(a, b) }
}
#[inline(always)]
fn vmul(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_mul_epu32(a, b) }
}
#[inline(always)]
fn vand(a: __m256i, m: i64) -> __m256i {
    unsafe { _mm256_and_si256(a, _mm256_set1_epi64x(m)) }
}
#[inline(always)]
fn vshr<const S: i32>(a: __m256i) -> __m256i {
    unsafe { _mm256_srli_epi64::<S>(a) }
}
#[inline(always)]
fn vshl<const S: i32>(a: __m256i) -> __m256i {
    unsafe { _mm256_slli_epi64::<S>(a) }
}
/// x·19 without the 32-bit operand limit of vpmuludq.
#[inline(always)]
fn vmul19(x: __m256i) -> __m256i {
    vadd(vadd(x, vshl::<1>(x)), vshl::<4>(x))
}

/// 2p in radix 2^25.5
const TWO_P: [u64; 10] = [
    2 * ((1 << 26) - 19), 2 * ((1 << 25) - 1), 2 * ((1 << 26) - 1), 2 * ((1 << 25) - 1),
    2 * ((1 << 26) - 1), 2 * ((1 << 25) - 1), 2 * ((1 << 26) - 1), 2 * ((1 << 25) - 1),
    2 * ((1 << 26) - 1), 2 * ((1 << 25) - 1),
];

/// radix 2^51 (reduced) → radix 2^25.5 limbs
#[inline(always)]
fn split51(x: Fe) -> [u64; 10] {
    let x = x.reduce().0;
    let mut o = [0u64; 10];
    for k in 0..5 {
        o[2 * k] = x[k] & M26 as u64;
        o[2 * k + 1] = x[k] >> 26;
    }
    o
}

/// radix 2^25.5 limbs → radix 2^51 (value-preserving, not necessarily reduced)
#[inline(always)]
fn join51(l: &[u64; 10]) -> Fe {
    let mut x = [0u64; 5];
    for k in 0..5 {
        x[k] = l[2 * k] + (l[2 * k + 1] << 26);
    }
    Fe(x).reduce()
}

impl Fe4 {
    pub fn pack(f: [Fe; 4]) -> Fe4 {
        let s = [split51(f[0]), split51(f[1]), split51(f[2]), split51(f[3])];
        let mut v = [splat(0); 10];
        for (i, vi) in v.iter_mut().enumerate() {
            *vi = unsafe {
                _mm256_set_epi64x(s[3][i] as i64, s[2][i] as i64, s[1][i] as i64, s[0][i] as i64)
            };
        }
        Fe4(v)
    }

    pub fn splat_fe(f: Fe) -> Fe4 {
        Fe4::pack([f; 4])
    }

    #[inline(always)]
    fn limbs(&self) -> [[u64; 4]; 10] {
        let mut out = [[0u64; 4]; 10];
        for i in 0..10 {
            unsafe { _mm256_storeu_si256(out[i].as_mut_ptr() as *mut __m256i, self.0[i]) };
        }
        out
    }

    pub fn lane(&self, l: usize) -> Fe {
        let t = self.limbs();
        let mut x = [0u64; 10];
        for i in 0..10 {
            x[i] = t[i][l];
        }
        join51(&x)
    }

    pub fn unpack(&self) -> [Fe; 4] {
        [self.lane(0), self.lane(1), self.lane(2), self.lane(3)]
    }

    #[inline(always)]
    pub fn add(&self, b: &Fe4) -> Fe4 {
        let mut o = self.0;
        for i in 0..10 {
            o[i] = vadd(o[i], b.0[i]);
        }
        Fe4(o)
    }

    #[inline(always)]
    pub fn sub(&self, b: &Fe4) -> Fe4 {
        let mut o = self.0;
        for i in 0..10 {
            o[i] = vsub(vadd(o[i], splat(TWO_P[i])), b.0[i]);
        }
        Fe4(o)
    }

    /// ref10-style interleaved carry of 10 64-bit accumulators.
    #[inline(always)]
    fn carry(mut h: [__m256i; 10]) -> Fe4 {
        macro_rules! c26 { ($i:expr) => {{ let c = vshr::<26>(h[$i]); h[$i] = vand(h[$i], M26); h[$i + 1] = vadd(h[$i + 1], c); }}; }
        macro_rules! c25 { ($i:expr) => {{ let c = vshr::<25>(h[$i]); h[$i] = vand(h[$i], M25); h[$i + 1] = vadd(h[$i + 1], c); }}; }
        c26!(0); c26!(4);
        c25!(1); c25!(5);
        c26!(2); c26!(6);
        c25!(3); c25!(7);
        c26!(4); c26!(8);
        let c = vshr::<25>(h[9]);
        h[9] = vand(h[9], M25);
        h[0] = vadd(h[0], vmul19(c));
        c26!(0);
        Fe4(h)
    }

    #[inline(always)]
    pub fn mul(&self, b: &Fe4) -> Fe4 {
        let a = &self.0;
        let b = &b.0;
        let m = vmul;
        let a2 = [splat(0), vadd(a[1], a[1]), splat(0), vadd(a[3], a[3]), splat(0),
                  vadd(a[5], a[5]), splat(0), vadd(a[7], a[7]), splat(0), vadd(a[9], a[9])];
        let b19 = [splat(0), vmul19(b[1]), vmul19(b[2]), vmul19(b[3]), vmul19(b[4]),
                   vmul19(b[5]), vmul19(b[6]), vmul19(b[7]), vmul19(b[8]), vmul19(b[9])];
        let s = |v: &[__m256i]| v.iter().fold(splat(0), |a, &b| vadd(a, b));
        let h = [
            s(&[m(a[0], b[0]), m(a2[1], b19[9]), m(a[2], b19[8]), m(a2[3], b19[7]), m(a[4], b19[6]), m(a2[5], b19[5]), m(a[6], b19[4]), m(a2[7], b19[3]), m(a[8], b19[2]), m(a2[9], b19[1])]),
            s(&[m(a[0], b[1]), m(a[1], b[0]), m(a[2], b19[9]), m(a[3], b19[8]), m(a[4], b19[7]), m(a[5], b19[6]), m(a[6], b19[5]), m(a[7], b19[4]), m(a[8], b19[3]), m(a[9], b19[2])]),
            s(&[m(a[0], b[2]), m(a2[1], b[1]), m(a[2], b[0]), m(a2[3], b19[9]), m(a[4], b19[8]), m(a2[5], b19[7]), m(a[6], b19[6]), m(a2[7], b19[5]), m(a[8], b19[4]), m(a2[9], b19[3])]),
            s(&[m(a[0], b[3]), m(a[1], b[2]), m(a[2], b[1]), m(a[3], b[0]), m(a[4], b19[9]), m(a[5], b19[8]), m(a[6], b19[7]), m(a[7], b19[6]), m(a[8], b19[5]), m(a[9], b19[4])]),
            s(&[m(a[0], b[4]), m(a2[1], b[3]), m(a[2], b[2]), m(a2[3], b[1]), m(a[4], b[0]), m(a2[5], b19[9]), m(a[6], b19[8]), m(a2[7], b19[7]), m(a[8], b19[6]), m(a2[9], b19[5])]),
            s(&[m(a[0], b[5]), m(a[1], b[4]), m(a[2], b[3]), m(a[3], b[2]), m(a[4], b[1]), m(a[5], b[0]), m(a[6], b19[9]), m(a[7], b19[8]), m(a[8], b19[7]), m(a[9], b19[6])]),
            s(&[m(a[0], b[6]), m(a2[1], b[5]), m(a[2], b[4]), m(a2[3], b[3]), m(a[4], b[2]), m(a2[5], b[1]), m(a[6], b[0]), m(a2[7], b19[9]), m(a[8], b19[8]), m(a2[9], b19[7])]),
            s(&[m(a[0], b[7]), m(a[1], b[6]), m(a[2], b[5]), m(a[3], b[4]), m(a[4], b[3]), m(a[5], b[2]), m(a[6], b[1]), m(a[7], b[0]), m(a[8], b19[9]), m(a[9], b19[8])]),
            s(&[m(a[0], b[8]), m(a2[1], b[7]), m(a[2], b[6]), m(a2[3], b[5]), m(a[4], b[4]), m(a2[5], b[3]), m(a[6], b[2]), m(a2[7], b[1]), m(a[8], b[0]), m(a2[9], b19[9])]),
            s(&[m(a[0], b[9]), m(a[1], b[8]), m(a[2], b[7]), m(a[3], b[6]), m(a[4], b[5]), m(a[5], b[4]), m(a[6], b[3]), m(a[7], b[2]), m(a[8], b[1]), m(a[9], b[0])]),
        ];
        Fe4::carry(h)
    }

    /// Squaring with the symmetric terms written out once (55 products instead of 100).
    #[inline(always)]
    pub fn sq(&self) -> Fe4 {
        let x = &self.0;
        let m = vmul;
        let d = |v: __m256i| vadd(v, v);
        // doubled and ×19 / ×38 variants (ref10 fe_sq)
        let x0_2 = d(x[0]); let x1_2 = d(x[1]); let x2_2 = d(x[2]); let x3_2 = d(x[3]);
        let x4_2 = d(x[4]); let x5_2 = d(x[5]); let x6_2 = d(x[6]); let x7_2 = d(x[7]);
        let x5_38 = d(vmul19(x[5])); let x6_19 = vmul19(x[6]); let x7_38 = d(vmul19(x[7]));
        let x8_19 = vmul19(x[8]); let x9_38 = d(vmul19(x[9]));
        let (x0, x1, x2, x3, x4, x5, x6, x7, x8, x9) = (x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9]);
        let s = |v: &[__m256i]| v.iter().fold(splat(0), |a, &b| vadd(a, b));
        let h = [
            s(&[m(x0, x0), m(x1_2, x9_38), m(x2_2, x8_19), m(x3_2, x7_38), m(x4_2, x6_19), m(x5, x5_38)]),
            s(&[m(x0_2, x1), m(x2, x9_38), m(x3_2, x8_19), m(x4, x7_38), m(x5_2, x6_19)]),
            s(&[m(x0_2, x2), m(x1_2, x1), m(x3_2, x9_38), m(x4_2, x8_19), m(x5_2, x7_38), m(x6, x6_19)]),
            s(&[m(x0_2, x3), m(x1_2, x2), m(x4, x9_38), m(x5_2, x8_19), m(x6, x7_38)]),
            s(&[m(x0_2, x4), m(x1_2, x3_2), m(x2, x2), m(x5_2, x9_38), m(x6_2, x8_19), m(x7, x7_38)]),
            s(&[m(x0_2, x5), m(x1_2, x4), m(x2_2, x3), m(x6, x9_38), m(x7_2, x8_19)]),
            s(&[m(x0_2, x6), m(x1_2, x5_2), m(x2_2, x4), m(x3_2, x3), m(x7_2, x9_38), m(x8, x8_19)]),
            s(&[m(x0_2, x7), m(x1_2, x6), m(x2_2, x5), m(x3_2, x4), m(x8, x9_38)]),
            s(&[m(x0_2, x8), m(x1_2, x7_2), m(x2_2, x6), m(x3_2, x5_2), m(x4, x4), m(x9, x9_38)]),
            s(&[m(x0_2, x9), m(x1_2, x8), m(x2_2, x7), m(x3_2, x6), m(x4_2, x5)]),
        ];
        Fe4::carry(h)
    }

    /// Low 48 bits of each lane's canonical encoding (public key bytes 0..6).
    #[inline(always)]
    pub fn low48(&self) -> [u64; 4] {
        let mut h = self.0;
        for i in 0..9 {
            if i & 1 == 0 {
                let c = vshr::<26>(h[i]);
                h[i] = vand(h[i], M26);
                h[i + 1] = vadd(h[i + 1], c);
            } else {
                let c = vshr::<25>(h[i]);
                h[i] = vand(h[i], M25);
                h[i + 1] = vadd(h[i + 1], c);
            }
        }
        let c = vshr::<25>(h[9]);
        h[9] = vand(h[9], M25);
        h[0] = vadd(h[0], vmul19(c));
        let c = vshr::<26>(h[0]);
        h[0] = vand(h[0], M26);
        h[1] = vadd(h[1], c);
        // t = floor((h + 19) / 2^255) ∈ {0, 1}
        let mut t = vshr::<26>(vadd(h[0], splat(19)));
        for i in 1..10 {
            t = if i & 1 == 1 { vshr::<25>(vadd(h[i], t)) } else { vshr::<26>(vadd(h[i], t)) };
        }
        let lo = vand(vadd(vadd(h[0], vmul19(t)), vshl::<26>(h[1])), (1i64 << 48) - 1);
        let mut out = [0u64; 4];
        unsafe { _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, lo) };
        out
    }
}

pub const NB: usize = MB_N / 4;
/// Independent vector product chains (each 4 lanes wide) in the batch inversion.
const VC: usize = 4;

/// Montgomery table in 4-lane layout: block b holds slots 4b..4b+3.
pub struct MontTable4 {
    pub u: Box<[Fe4]>,
    pub v: Box<[Fe4]>,
}

pub fn build_mont_table4(mt: &MontTable) -> MontTable4 {
    let mut u = Vec::with_capacity(NB);
    let mut v = Vec::with_capacity(NB);
    for b in 0..NB {
        let s = 4 * b;
        u.push(Fe4::pack([mt.u[s], mt.u[s + 1], mt.u[s + 2], mt.u[s + 3]]));
        v.push(Fe4::pack([mt.v[s], mt.v[s + 1], mt.v[s + 2], mt.v[s + 3]]));
    }
    MontTable4 { u: u.into_boxed_slice(), v: v.into_boxed_slice() }
}

pub struct MontScratch4 {
    prefix: Box<[Fe4]>,
}
impl MontScratch4 {
    pub fn new() -> Self {
        Self { prefix: vec![Fe4([splat(0); 10]); NB].into_boxed_slice() }
    }
}

/// AVX2 version of `mont_batch`. `filter(low48)` is evaluated for every key; only keys
/// that pass are converted back to scalar and handed to `hit(u, delta)`.
/// Returns the next centre (k + 8·MB_KEYS)·B.
#[inline(always)]
pub fn mont_batch_avx2(
    mt: &MontTable,
    mt4: &MontTable4,
    p: MontPt,
    scratch: &mut MontScratch4,
    filter: impl Fn(u64) -> bool,
    mut hit: impl FnMut(Fe, i64),
) -> MontPt {
    let (tu, tv) = (&mt4.u[..NB], &mt4.v[..NB]);
    let prefix = &mut scratch.prefix[..NB];
    let upv = Fe4::splat_fe(p.u);
    let vpv = Fe4::splat_fe(p.v);
    let upav = Fe4::splat_fe(p.u.add(MONT_A));

    // ── Pass 1: VC vector chains × 4 lanes of prefix products ──────────────
    for b in 0..VC {
        prefix[b] = tu[b].sub(&upv);
    }
    for b in VC..NB {
        prefix[b] = prefix[b - VC].mul(&tu[b].sub(&upv));
    }

    // ── Invert all 4·VC chain totals with one scalar inversion ─────────────
    let mut tot = [ZERO; 4 * VC];
    for c in 0..VC {
        let l = prefix[NB - VC + c].unpack();
        tot[4 * c..4 * c + 4].copy_from_slice(&l);
    }
    let mut pre = [ZERO; 4 * VC];
    pre[0] = tot[0];
    for i in 1..4 * VC {
        pre[i] = pre[i - 1].mul(tot[i]);
    }
    let mut iv = pre[4 * VC - 1].invert();
    let mut tinv = [ZERO; 4 * VC];
    for i in (1..4 * VC).rev() {
        tinv[i] = iv.mul(pre[i - 1]);
        iv = iv.mul(tot[i]);
    }
    tinv[0] = iv;
    let mut acc: [Fe4; VC] = std::array::from_fn(|c| {
        Fe4::pack([tinv[4 * c], tinv[4 * c + 1], tinv[4 * c + 2], tinv[4 * c + 3]])
    });

    // ── Centre key ─────────────────────────────────────────────────────────
    if filter(p.u.encode_low48()) {
        hit(p.u, 0);
    }

    // ── Pass 2 ─────────────────────────────────────────────────────────────
    let mut next = p;
    for b in (0..NB).rev() {
        let d = tu[b].sub(&upv);
        let c = b % VC;
        let inv = if b < VC { acc[c] } else { acc[c].mul(&prefix[b - VC]) };
        acc[c] = acc[c].mul(&d);

        let lp = tv[b].sub(&vpv).mul(&inv);
        let lm = tv[b].add(&vpv).mul(&inv);
        let uplus = lp.sq().sub(&upav).sub(&tu[b]);
        let uminus = lm.sq().sub(&upav).sub(&tu[b]);
        let lo_p = uplus.low48();
        let lo_m = uminus.low48();

        let first = if b == 0 { 1 } else { 0 };
        for lane in first..4 {
            let off = 8 * (4 * b + lane) as i64;
            if filter(lo_p[lane]) {
                hit(uplus.lane(lane), off);
            }
            if filter(lo_m[lane]) {
                hit(uminus.lane(lane), -off);
            }
        }

        if b == 0 {
            // Lane 0 / slot 0 is the centre step S: P' = P + S (scalar).
            let inv0 = inv.lane(0);
            let s = p.u.add(MONT_A).add(mt.u[0]);
            let l = mt.v[0].sub(p.v).mul(inv0);
            let u3 = l.sq().sub(s).reduce();
            let v3 = l.mul(p.u.sub(u3)).sub(p.v).reduce();
            next = MontPt { u: u3, v: v3 };
        }
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_fe(rng: &mut Xoshiro256PlusPlus) -> Fe {
        let mut b = [0u8; 32];
        rng.fill_bytes32(&mut b);
        Fe::decode(&b)
    }

    #[test]
    fn fe4_ops_match_scalar() {
        let mut rng = Xoshiro256PlusPlus::new(42);
        for _ in 0..500 {
            let a: [Fe; 4] = std::array::from_fn(|_| rand_fe(&mut rng));
            let b: [Fe; 4] = std::array::from_fn(|_| rand_fe(&mut rng));
            let (va, vb) = (Fe4::pack(a), Fe4::pack(b));
            // exercise the worst-case input bounds: sub outputs into mul/sq
            let ms = va.sub(&vb).mul(&vb.sub(&va)).unpack();
            let sq = va.mul(&vb).sq().unpack();
            let s2 = va.mul(&vb).sq().sub(&va).sub(&vb);
            let lo = s2.low48();
            let s2l = s2.unpack();
            let ad = va.add(&vb).mul(&va).unpack();
            for l in 0..4 {
                assert!(ms[l].ct_eq(a[l].sub(b[l]).mul(b[l].sub(a[l]))), "mul/sub lane {l}");
                assert!(sq[l].ct_eq(a[l].mul(b[l]).sq()), "sq lane {l}");
                assert!(ad[l].ct_eq(a[l].add(b[l]).mul(a[l])), "add lane {l}");
                let want = a[l].mul(b[l]).sq().sub(a[l]).sub(b[l]);
                assert!(s2l[l].ct_eq(want));
                assert_eq!(lo[l], want.encode_low48(), "low48 lane {l}");
                assert_eq!(lo[l] & 0xffff_ffff_ffff, u64::from_le_bytes({ let e = want.encode(); [e[0], e[1], e[2], e[3], e[4], e[5], 0, 0] }));
            }
        }
    }

    #[test]
    fn avx2_batch_matches_scalar_batch() {
        let tbl = build_table_w6();
        let mt = build_mont_table(&tbl);
        let mt4 = build_mont_table4(&mt);
        let mut s1 = MontScratch::new();
        let mut s4 = MontScratch4::new();
        let k = random_clamped_key();
        let mut p = ext_to_mont(&scalar_mult_w6(&tbl, &k), mt.c);
        for _ in 0..3 {
            let mut want = std::collections::HashMap::new();
            let n1 = mont_batch(&mt, p, &mut s1, |u, d| { want.insert(d, u.encode()); });
            let mut got = std::collections::HashMap::new();
            let n4 = mont_batch_avx2(&mt, &mt4, p, &mut s4, |_| true, |u, d| { got.insert(d, u.encode()); });
            assert_eq!(got.len(), MB_KEYS);
            assert_eq!(got, want);
            assert!(n1.u.ct_eq(n4.u) && n1.v.ct_eq(n4.v), "next centre differs");
            p = n4;
        }
    }
}

#[cfg(test)]
mod microbench {
    use super::*;
    #[test]
    #[ignore]
    fn mul_throughput() {
        let mut rng = Xoshiro256PlusPlus::new(1);
        let mut f = || { let mut b = [0u8; 32]; rng.fill_bytes32(&mut b); Fe::decode(&b) };
        let n = 20_000_000u64;
        // 8 independent scalar chains (throughput)
        let mut s: [Fe; 8] = std::array::from_fn(|_| f());
        let m = f();
        let t = Instant::now();
        for _ in 0..n / 8 { for x in s.iter_mut() { *x = x.mul(m); } }
        let ns_s = t.elapsed().as_nanos() as f64 / n as f64;
        std::hint::black_box(s);
        // 2 independent Fe4 chains = 8 field muls
        let mut v = [Fe4::pack([f(), f(), f(), f()]), Fe4::pack([f(), f(), f(), f()])];
        let mv = Fe4::pack([m; 4]);
        let t = Instant::now();
        for _ in 0..n / 8 { for x in v.iter_mut() { *x = x.mul(&mv); } }
        let ns_v = t.elapsed().as_nanos() as f64 / n as f64;
        std::hint::black_box(v[0].lane(0));
        let mut q = [Fe4::pack([f(), f(), f(), f()]), Fe4::pack([f(), f(), f(), f()])];
        let t = Instant::now();
        for _ in 0..n / 8 { for x in q.iter_mut() { *x = x.sq(); } }
        let ns_q = t.elapsed().as_nanos() as f64 / n as f64;
        std::hint::black_box(q[0].lane(0));
        println!("scalar mul: {ns_s:.2} ns/fe   avx2 mul: {ns_v:.2} ns/fe   avx2 sq: {ns_q:.2} ns/fe");
    }
}
