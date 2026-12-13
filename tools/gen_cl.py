#!/usr/bin/env python3
# Generates src/gpu.cl from src/gpu.cl.in (expands the unrolled field mul/sq).
# usage: python3 tools/gen_cl.py src/gpu.cl.in > src/gpu.cl
#
# Field elements are 20 signed limbs in radix 2^13 (value = sum v_i 2^(13 i), 260 bits;
# 2^260 = 32 * 2^255 = 608 mod p). Every limb product a_i * b_j is one native Xe2
# `mad` (32-bit += 32-bit x 16-bit), and column sums stay inside 32 bits, so the
# whole multiply needs no 64-bit arithmetic. See the bounds notes in gpu.cl.in.
import sys

def fold_upper(sub_w=False):
    # Upper columns c20..c38 fold independently (no serial carry chain): split each
    # into 13-bit lo / hi and add 608·lo at k-20, 608·hi at k-19 (bounds: <= 1.35e9).
    s = []
    if sub_w:
        for k in range(20):
            s.append(f'    c{k} -= w.v[{k}];')
    for k in range(20, 39):
        s.append(f'    {{ int h = c{k} >> 13, l = c{k} & 8191; c{k-20} = MAD(c{k-20}, l, 608); c{k-19} = MAD(c{k-19}, h, 608); }}')
    return s

def carry_tail():
    # Two independent half chains (limbs 0..9 and 10..19) halve the serial depth;
    # the carry out of limb 9 then ripples into 10..12 and the top carry wraps into
    # 0..2. Output limbs in [0, 8191] except limb 2 in [-3, 8194], limb 12 in [-1, 8192].
    s = fold_upper()
    for k in range(9):
        s.append(f'    c{k+1} += c{k} >> 13; c{k} &= 8191;  c{k+11} += c{k+10} >> 13; c{k+10} &= 8191;')
    s.append('    c10 += c9 >> 13; c9 &= 8191;')
    s.append('    { int t = c19 >> 13; c19 &= 8191; c0 = MAD(c0, t, 608); }')
    s.append('    c11 += c10 >> 13; c10 &= 8191;  c1 += c0 >> 13; c0 &= 8191;')
    s.append('    c12 += c11 >> 13; c11 &= 8191;  c2 += c1 >> 13; c1 &= 8191;')
    s.append('    fe r;')
    s.append('    ' + ' '.join(f'r.v[{k}] = c{k};' for k in range(20)))
    s.append('    return r;')
    return s

def chain(init, terms):
    """MAD chain over (32-bit operand, operand whose low 16 bits are used).
    Without `init` the first product is a plain MUL."""
    if init is None:
        (a0, b0), terms = terms[0], terms[1:]
        e = f'MUL({a0}, {b0})'
    else:
        e = init
    for a, b in terms:
        e = f'MAD({e}, {a}, {b})'
    return e

def column(k, terms):
    return f'    int c{k} = {chain(None, terms)};'

def mul_body():
    # One-level subtractive Karatsuba on 10-limb halves (X = 2^130):
    #   a·b = P + X·(P + Q + (A0 - A1)(B1 - B0)) + X²·Q,  P = A0·B0, Q = A1·B1
    # 300 products instead of 400 (~10% faster kernel). Differences reach 2·8197,
    # still a valid 16-bit operand; the middle sums may wrap past 2^31 on the way
    # but are exact mod 2^32 and each final column is a true schoolbook column
    # (< 2^31), so the wrap is harmless.
    s = []
    s.append('    int ' + ', '.join(f'ad{i} = a.v[{i}] - a.v[{i+10}]' for i in range(10)) + ';')
    s.append('    int ' + ', '.join(f'bd{i} = b.v[{i+10}] - b.v[{i}]' for i in range(10)) + ';')
    for k in range(19):
        s.append(f'    int p{k} = ' + chain(None, [(f'a.v[{i}]', f'b.v[{k-i}]') for i in range(10) if 0 <= k - i < 10]) + ';')
        s.append(f'    int q{k} = ' + chain(None, [(f'a.v[{i+10}]', f'b.v[{k-i+10}]') for i in range(10) if 0 <= k - i < 10]) + ';')
    for k in range(39):
        if k < 10:
            s.append(f'    int c{k} = p{k};')
        elif k > 28:
            s.append(f'    int c{k} = q{k-20};')
        else:
            m = k - 10
            parts = [f'p{m}', f'q{m}'] + ([f'p{k}'] if k < 19 else []) + ([f'q{k-20}'] if k >= 20 else [])
            s.append(f'    int c{k} = ' + chain('(' + ' + '.join(parts) + ')',
                                             [(f'ad{i}', f'bd{m-i}') for i in range(10) if 0 <= m - i < 10]) + ';')
    return s + carry_tail()

def sq_cols(cols=range(39)):
    # doubled limbs are the 32-bit operand, so the 16-bit operand is always the low
    # half of an existing 32-bit limb (a packed 16-bit temp would split each mad in two)
    s = ['    int ' + ', '.join(f'd{j} = a.v[{j}] << 1' for j in range(20)) + ';']
    for k in cols:
        t = [(f'd{i}', f'a.v[{k-i}]') for i in range(20) if i < k - i < 20]
        if k % 2 == 0:
            t.append((f'a.v[{k//2}]', f'a.v[{k//2}]'))
        s.append(column(k, t))
    return s

def sq_body():
    return sq_cols() + carry_tail()

def sq_low48_body():
    # low48(a² - w mod p) from a subset of the squaring's columns. With V the value
    # after folding 2^260 = 608 (limbs c'_k = c_k + 608·c_(k+20) - w_k, k < 20):
    #   * V mod 2^48 depends only on c'_0..c'_3   (columns 0..3, 20..23)
    #   * q = floor(V / 2^255) is read from c'_14..c'_19 (columns 14..19, 34..38);
    #     the dropped limbs move V by < 2^212, so q is wrong only if V lies within
    #     ~2^-43 of a multiple of 2^255 (a missed candidate, never a false report)
    #   * canonical low48 = (V - q·2^255 + 19·q) mod 2^48 = (c'_0.. + 19·q) mod 2^48
    # Columns 4..13 and 24..33 are never computed (~half the squaring's products).
    s = sq_cols([0, 1, 2, 3] + list(range(14, 24)) + list(range(34, 39)))
    for k in [0, 1, 2, 3] + list(range(14, 20)):
        s.append(f'    c{k} -= w.v[{k}];')
    for k in range(34, 39):
        s.append(f'    {{ int h = c{k} >> 13, l = c{k} & 8191; c{k-20} = MAD(c{k-20}, l, 608); c{k-19} = MAD(c{k-19}, h, 608); }}')
    for k in range(20, 24):
        if k < 23:
            s.append(f'    {{ int h = c{k} >> 13, l = c{k} & 8191; c{k-20} = MAD(c{k-20}, l, 608); c{k-19} = MAD(c{k-19}, h, 608); }}')
        else:   # 608·hi lands at limb 4 (bit 52+): irrelevant
            s.append(f'    c3 = MAD(c3, c23 & 8191, 608);')
    for k in range(14, 19):
        s.append(f'    c{k+1} += c{k} >> 13;')
    s.append('    { int t = c19 >> 13, h = (c19 & 8191) >> 8; c0 += 608 * t + 19 * h; }')
    s.append('    c1 += c0 >> 13; c2 += c1 >> 13; c3 += c2 >> 13;')
    s.append('    u32 lo = (u32)(c0 & 8191) | ((u32)(c1 & 8191) << 13) | ((u32)c2 << 26);')
    s.append('    u32 hi = (((u32)c2 >> 6) & 127u) | (((u32)c3 & 511u) << 7);')
    s.append('    return (u64)lo | ((u64)hi << 32);')
    return s

def sq_sub_norm_body():
    # a² - w fully normalised to [0, 2^255) (canonical unless the value is one of the
    # 19 in [p, 2^255) or lands within ~2^11 of a multiple of 2^255; the host
    # re-verifies every reported key).
    s = sq_cols() + fold_upper(sub_w=True)
    for k in range(19):
        s.append(f'    c{k+1} += c{k} >> 13; c{k} &= 8191;')
    for _ in range(2):
        # everything at bit >= 255 (signed) folds back as 2^255 = 19
        s.append('    { int h = c19 >> 8; c19 &= 255; c0 = MAD(c0, h, 19); }')
        for k in range(19):
            s.append(f'    c{k+1} += c{k} >> 13; c{k} &= 8191;')
    s.append('    fe r;')
    s.append('    ' + ' '.join(f'r.v[{k}] = c{k};' for k in range(20)))
    s.append('    return r;')
    return s

src = open(sys.argv[1]).read()
src = src.replace('//@@MUL@@', '\n'.join(mul_body()))
src = src.replace('//@@SQ@@', '\n'.join(sq_body()))
src = src.replace('//@@SQLOW48@@', '\n'.join(sq_low48_body()))
src = src.replace('//@@SQSUBNORM@@', '\n'.join(sq_sub_norm_body()))
print(src, end='')
