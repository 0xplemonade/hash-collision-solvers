// Blazing-fast 14-core OpenMP C++20 Concrete Collision Finder for Official 255-bit Pallas
// Poseidon-Orchard (poseidon-orchard-r{0,1,2,...}-prefix-v1).
//
// Pipeline:
//   1. Exact 255-bit Pallas Montgomery arithmetic (verified against halo2_poseidon 0.2.0).
//   2. Exact 2-round algebraic bypass L^(j_fix)(T) -> degree D = 5^{R+6}.
//   3. Native Pallas radix-2 NTT interpolation of f(T) = H_R(L(T)) at N = nextpow2(D+1) <= 2^32,
//      with built-in self-check that coefficients D+1..N-1 are identically zero!
//   4. Preconditioned cyclic-wraparound Barrett modular squaring for T^p mod g(T),
//      skipping the initial floor(log2(D-1)) squarings and using O(D) shift-by-T for delta bits.
//   5. Subquadratic Half-GCD for gcd(g(T), T^p - T) + Cantor-Zassenhaus root extraction.
//   6. Exact operation counter & wall-time instrumentation + JSON witness output.
//
// Build: g++ -O3 -march=native -fopenmp -std=c++20 pallas_collide.cpp -o pallas_collide

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

#include "pallas_constants.hpp"

using u64 = uint64_t;
using u128 = __uint128_t;

// ---------------------------------------------------------------------------
// 1. Exact 255-bit Pallas Field Arithmetic in Montgomery Representation
// ---------------------------------------------------------------------------

struct Fp {
    u64 v[4]; // Montgomery form: x * R mod P, where R = 2^256 mod P

    static inline Fp zero() { return {{0, 0, 0, 0}}; }
    static inline Fp one()  { return {{pallas_consts::R_LIMBS[0], pallas_consts::R_LIMBS[1],
                                       pallas_consts::R_LIMBS[2], pallas_consts::R_LIMBS[3]}}; }

    inline bool is_zero() const { return (v[0] | v[1] | v[2] | v[3]) == 0; }
    inline bool operator==(const Fp& o) const {
        return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2] && v[3] == o.v[3];
    }
    inline bool operator!=(const Fp& o) const { return !(*this == o); }

    static inline bool gte_p(const u64 a[4]) {
        for (int i = 3; i >= 0; --i) {
            if (a[i] != pallas_consts::P_LIMBS[i]) return a[i] > pallas_consts::P_LIMBS[i];
        }
        return true;
    }

    static inline void sub_p(u64 a[4]) {
        u128 borrow = 0;
        for (int i = 0; i < 4; ++i) {
            u128 ai = a[i];
            u128 pi = pallas_consts::P_LIMBS[i];
            u128 diff = ai - pi - borrow;
            a[i] = (u64)diff;
            borrow = (diff >> 127) & 1;
        }
    }

    static inline Fp add(const Fp& a, const Fp& b) {
        Fp r;
        u128 s0 = (u128)a.v[0] + b.v[0]; r.v[0] = (u64)s0;
        u128 s1 = (u128)a.v[1] + b.v[1] + (s0 >> 64); r.v[1] = (u64)s1;
        u128 s2 = (u128)a.v[2] + b.v[2] + (s1 >> 64); r.v[2] = (u64)s2;
        u128 s3 = (u128)a.v[3] + b.v[3] + (s2 >> 64); r.v[3] = (u64)s3;
        if (gte_p(r.v)) sub_p(r.v);
        return r;
    }

    static inline Fp sub(const Fp& a, const Fp& b) {
        Fp r;
        u128 d0 = (u128)a.v[0] - b.v[0]; r.v[0] = (u64)d0; u64 br = (u64)(d0 >> 127);
        u128 d1 = (u128)a.v[1] - b.v[1] - br; r.v[1] = (u64)d1; br = (u64)(d1 >> 127);
        u128 d2 = (u128)a.v[2] - b.v[2] - br; r.v[2] = (u64)d2; br = (u64)(d2 >> 127);
        u128 d3 = (u128)a.v[3] - b.v[3] - br; r.v[3] = (u64)d3; br = (u64)(d3 >> 127);
        if (br) {
            u128 s0 = (u128)r.v[0] + pallas_consts::P_LIMBS[0]; r.v[0] = (u64)s0;
            u128 s1 = (u128)r.v[1] + pallas_consts::P_LIMBS[1] + (s0 >> 64); r.v[1] = (u64)s1;
            u128 s2 = (u128)r.v[2] + pallas_consts::P_LIMBS[2] + (s1 >> 64); r.v[2] = (u64)s2;
            u128 s3 = (u128)r.v[3] + pallas_consts::P_LIMBS[3] + (s2 >> 64); r.v[3] = (u64)s3;
        }
        return r;
    }

    static inline Fp neg(const Fp& a) {
        if (a.is_zero()) return a;
        Fp p_fp = {{pallas_consts::P_LIMBS[0], pallas_consts::P_LIMBS[1],
                    pallas_consts::P_LIMBS[2], pallas_consts::P_LIMBS[3]}};
        return sub(p_fp, a);
    }

    // Fully unrolled CIOS Montgomery multiplication: since P[3] < 2^63, t[4] never overflows.
    static inline Fp mul(const Fp& a, const Fp& b) {
        u64 t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
        const u64 b0 = b.v[0], b1 = b.v[1], b2 = b.v[2], b3 = b.v[3];
        constexpr u64 p0 = pallas_consts::P_LIMBS[0];
        constexpr u64 p1 = pallas_consts::P_LIMBS[1];
        constexpr u64 p2 = pallas_consts::P_LIMBS[2];
        constexpr u64 p3 = pallas_consts::P_LIMBS[3];
        constexpr u64 inv = pallas_consts::INV_P64;
        #pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            u128 ai = a.v[i];
            u128 c = ai * b0 + t0; t0 = (u64)c; c >>= 64;
            c += ai * b1 + t1;     t1 = (u64)c; c >>= 64;
            c += ai * b2 + t2;     t2 = (u64)c; c >>= 64;
            c += ai * b3 + t3;     t3 = (u64)c; c >>= 64;
            t4 = (u64)(t4 + c);

            u64 m = t0 * inv;
            u128 r = ((u128)m * p0 + t0) >> 64;
            r += (u128)m * p1 + t1; t0 = (u64)r; r >>= 64;
            r += (u128)m * p2 + t2; t1 = (u64)r; r >>= 64;
            r += (u128)m * p3 + t3; t2 = (u64)r; r >>= 64;
            r += t4;                t3 = (u64)r; t4 = (u64)(r >> 64);
        }
        u64 out[4] = {t0, t1, t2, t3};
        if (gte_p(out)) sub_p(out);
        return {{out[0], out[1], out[2], out[3]}};
    }

    static inline Fp sqr(const Fp& a) { return mul(a, a); }

    static inline Fp pow5(const Fp& a) {
        Fp a2 = sqr(a);
        Fp a4 = sqr(a2);
        return mul(a4, a);
    }

    static Fp from_raw(const u64 raw[4]) {
        Fp r = {{raw[0], raw[1], raw[2], raw[3]}};
        Fp r2 = {{pallas_consts::R2_LIMBS[0], pallas_consts::R2_LIMBS[1],
                  pallas_consts::R2_LIMBS[2], pallas_consts::R2_LIMBS[3]}};
        return mul(r, r2);
    }

    static Fp from_u64(u64 x) {
        u64 raw[4] = {x, 0, 0, 0};
        return from_raw(raw);
    }

    void to_raw(u64 out[4]) const {
        Fp one_raw = {{1, 0, 0, 0}};
        Fp res = mul(*this, one_raw);
        for (int i = 0; i < 4; ++i) out[i] = res.v[i];
    }

    static Fp pow_u256(Fp base, const u64 exp[4]) {
        Fp res = one();
        for (int i = 3; i >= 0; --i) {
            for (int bit = 63; bit >= 0; --bit) {
                res = sqr(res);
                if ((exp[i] >> bit) & 1ULL) res = mul(res, base);
            }
        }
        return res;
    }

    static Fp pow_u64(Fp base, u64 exp) {
        Fp res = one();
        while (exp > 0) {
            if (exp & 1ULL) res = mul(res, base);
            base = sqr(base);
            exp >>= 1;
        }
        return res;
    }

    static Fp inv(const Fp& a) {
        // p - 2
        u64 pm2[4] = {pallas_consts::P_LIMBS[0] - 2, pallas_consts::P_LIMBS[1],
                      pallas_consts::P_LIMBS[2], pallas_consts::P_LIMBS[3]};
        return pow_u256(a, pm2);
    }

    std::string to_hex_be() const {
        u64 raw[4];
        to_raw(raw);
        char buf[70];
        std::snprintf(buf, sizeof(buf), "0x%016lx%016lx%016lx%016lx",
                      raw[3], raw[2], raw[1], raw[0]);
        return std::string(buf);
    }
};

// ---------------------------------------------------------------------------
// 2. Orchard Poseidon P128Pow5T3 Reference & 2-Round Bypass Evaluator
// ---------------------------------------------------------------------------

static Fp G_MDS[3][3];
static Fp G_RC[64][3];
static Fp G_LINE_C[3][3];
static Fp G_LINE_L[3][3];
static Fp G_CAP_IV;
static Fp G_W32;

static void init_globals() {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            G_MDS[i][j] = Fp::from_raw(pallas_consts::MDS_LIMBS[i][j]);
    for (int r = 0; r < 64; ++r)
        for (int j = 0; j < 3; ++j)
            G_RC[r][j] = Fp::from_raw(pallas_consts::RC_LIMBS[r][j]);
    for (int j = 0; j < 3; ++j) {
        for (int c = 0; c < 3; ++c) {
            G_LINE_C[j][c] = Fp::from_raw(pallas_consts::LINE_S2_CONST[j][c]);
            G_LINE_L[j][c] = Fp::from_raw(pallas_consts::LINE_S2_LIN[j][c]);
        }
    }
    G_CAP_IV = Fp::from_raw(pallas_consts::CAP_IV_LIMBS);
    G_W32 = Fp::from_raw(pallas_consts::W32_LIMBS);
}

static inline void apply_round(Fp st[3], int idx, bool is_full) {
    st[0] = Fp::add(st[0], G_RC[idx][0]);
    st[1] = Fp::add(st[1], G_RC[idx][1]);
    st[2] = Fp::add(st[2], G_RC[idx][2]);
    st[0] = Fp::pow5(st[0]);
    if (is_full) {
        st[1] = Fp::pow5(st[1]);
        st[2] = Fp::pow5(st[2]);
    }
    Fp n0 = Fp::add(Fp::add(Fp::mul(G_MDS[0][0], st[0]), Fp::mul(G_MDS[0][1], st[1])), Fp::mul(G_MDS[0][2], st[2]));
    Fp n1 = Fp::add(Fp::add(Fp::mul(G_MDS[1][0], st[0]), Fp::mul(G_MDS[1][1], st[1])), Fp::mul(G_MDS[1][2], st[2]));
    Fp n2 = Fp::add(Fp::add(Fp::mul(G_MDS[2][0], st[0]), Fp::mul(G_MDS[2][1], st[1])), Fp::mul(G_MDS[2][2], st[2]));
    st[0] = n0; st[1] = n1; st[2] = n2;
}

static Fp orchard_hash(const Fp& nk, const Fp& rho, int R) {
    Fp st[3] = {nk, rho, G_CAP_IV};
    for (int i = 0; i < 4; ++i) apply_round(st, i, true);
    for (int i = 4; i < 4 + R; ++i) apply_round(st, i, false);
    for (int i = 60; i < 64; ++i) apply_round(st, i, true);
    return st[0];
}

// Evaluate H_R(L^(j_fix)(T)) skipping Rounds 0 and 1!
static inline Fp eval_bypass2(const Fp& T, int R, int j_fix) {
    Fp st[3];
    for (int c = 0; c < 3; ++c) {
        st[c] = Fp::add(G_LINE_C[j_fix][c], Fp::mul(G_LINE_L[j_fix][c], T));
    }
    apply_round(st, 2, true);
    apply_round(st, 3, true);
    for (int i = 4; i < 4 + R; ++i) apply_round(st, i, false);
    apply_round(st, 60, true);
    apply_round(st, 61, true);
    apply_round(st, 62, true);
    // Round 63: only need row 0 of MDS!
    st[0] = Fp::pow5(Fp::add(st[0], G_RC[63][0]));
    st[1] = Fp::pow5(Fp::add(st[1], G_RC[63][1]));
    st[2] = Fp::pow5(Fp::add(st[2], G_RC[63][2]));
    return Fp::add(Fp::add(Fp::mul(G_MDS[0][0], st[0]), Fp::mul(G_MDS[0][1], st[1])), Fp::mul(G_MDS[0][2], st[2]));
}

// ---------------------------------------------------------------------------
// 3. Parallel Radix-2 Native Pallas NTT (up to N = 2^32)
// ---------------------------------------------------------------------------

struct NTTStats {
    u64 ntt_calls = 0;
    u64 ntt_butterflies = 0; // 1 mul + 2 adds per butterfly
    u64 pointwise_muls = 0;
};
static NTTStats G_STATS;

struct NTTCache {
    std::vector<Fp> fwd_roots[26]; // fwd_roots[s] has length 2^s: w_{2^{s+1}}^k
    std::vector<Fp> inv_roots[26];
    std::vector<uint32_t> bitrev[26];
    Fp inv_n[26];
    bool ready[26] = {};

    void ensure(int log_n) {
        if (ready[log_n]) return;
        const size_t n = 1ULL << log_n;
        // Bit-reversal table
        bitrev[log_n].resize(n);
        bitrev[log_n][0] = 0;
        for (size_t i = 1; i < n; ++i) {
            bitrev[log_n][i] = (bitrev[log_n][i >> 1] >> 1) | ((uint32_t)(i & 1) << (log_n - 1));
        }
        inv_n[log_n] = Fp::inv(Fp::from_u64(n));
        // Stage roots up to log_n - 1
        for (int s = 0; s < log_n; ++s) {
            if (!fwd_roots[s].empty()) continue;
            size_t half = 1ULL << s;
            Fp wf = Fp::pow_u64(G_W32, 1ULL << (32 - (s + 1)));
            Fp wi = Fp::inv(wf);
            fwd_roots[s].resize(half);
            inv_roots[s].resize(half);
            fwd_roots[s][0] = Fp::one();
            inv_roots[s][0] = Fp::one();
            if (half < 4096) {
                for (size_t k = 1; k < half; ++k) {
                    fwd_roots[s][k] = Fp::mul(fwd_roots[s][k - 1], wf);
                    inv_roots[s][k] = Fp::mul(inv_roots[s][k - 1], wi);
                }
            } else {
                const int nt = omp_get_max_threads();
                const size_t chunk = (half + nt - 1) / nt;
                #pragma omp parallel for schedule(static)
                for (int t = 0; t < nt; ++t) {
                    size_t st = (size_t)t * chunk;
                    size_t en = std::min(half, st + chunk);
                    if (st >= en) continue;
                    fwd_roots[s][st] = Fp::pow_u64(wf, st);
                    inv_roots[s][st] = Fp::pow_u64(wi, st);
                    for (size_t k = st + 1; k < en; ++k) {
                        fwd_roots[s][k] = Fp::mul(fwd_roots[s][k - 1], wf);
                        inv_roots[s][k] = Fp::mul(inv_roots[s][k - 1], wi);
                    }
                }
            }
        }
        ready[log_n] = true;
    }
};
static NTTCache G_NTT;

static void ntt(std::vector<Fp>& a, bool invert) {
    const size_t n = a.size();
    if (n <= 1) return;
    G_STATS.ntt_calls++;
    const int log_n = __builtin_ctzll(n);
    G_STATS.ntt_butterflies += (n >> 1) * (u64)log_n;
    G_NTT.ensure(log_n);

    const uint32_t* br = G_NTT.bitrev[log_n].data();
    for (size_t i = 0; i < n; ++i) {
        size_t j = br[i];
        if (i < j) std::swap(a[i], a[j]);
    }

    const auto& roots_arr = invert ? G_NTT.inv_roots : G_NTT.fwd_roots;
    Fp* __restrict data = a.data();

    if (n < 65536) {
        for (int s = 0; s < log_n; ++s) {
            const size_t half = 1ULL << s;
            const size_t len = half << 1;
            const Fp* __restrict tw = roots_arr[s].data();
            for (size_t i = 0; i < n; i += len) {
                Fp* __restrict p0 = data + i;
                Fp* __restrict p1 = data + i + half;
                for (size_t j = 0; j < half; ++j) {
                    Fp u = p0[j];
                    Fp v = Fp::mul(p1[j], tw[j]);
                    p0[j] = Fp::add(u, v);
                    p1[j] = Fp::sub(u, v);
                }
            }
        }
        if (invert) {
            const Fp in = G_NTT.inv_n[log_n];
            for (size_t i = 0; i < n; ++i) data[i] = Fp::mul(data[i], in);
            G_STATS.pointwise_muls += n;
        }
    } else {
        // Cache-blocked zero-false-sharing 14-core OpenMP NTT:
        // Split into 2^split_hi independent sub-NTTs of size sub_n = 2^split_lo (e.g. 32 or 64 sub-NTTs).
        // Each thread executes ALL stages 0..split_lo-1 locally inside L1/L2 cache with ZERO barriers!
        const int split_hi = 5; // 32 independent chunks (>= 2x 14 cores, zero false sharing!)
        const int split_lo = log_n - split_hi;
        const size_t sub_n = 1ULL << split_lo;
        const size_t num_chunks = 1ULL << split_hi;
        #pragma omp parallel
        {
            // Phase A: all bottom `split_lo` stages completely local per chunk (ZERO barriers!)
            #pragma omp for schedule(static)
            for (size_t c = 0; c < num_chunks; ++c) {
                Fp* __restrict base = data + c * sub_n;
                for (int s = 0; s < split_lo; ++s) {
                    const size_t half = 1ULL << s;
                    const size_t len = half << 1;
                    const Fp* __restrict tw = roots_arr[s].data();
                    for (size_t i = 0; i < sub_n; i += len) {
                        Fp* __restrict p0 = base + i;
                        Fp* __restrict p1 = base + i + half;
                        for (size_t j = 0; j < half; ++j) {
                            Fp u = p0[j];
                            Fp v = Fp::mul(p1[j], tw[j]);
                            p0[j] = Fp::add(u, v);
                            p1[j] = Fp::sub(u, v);
                        }
                    }
                }
            }
            // Phase B: only the top 5 stages across chunks (only 5 barriers total!)
            for (int s = split_lo; s < log_n; ++s) {
                const size_t half = 1ULL << s;
                const size_t len = half << 1;
                const Fp* __restrict tw = roots_arr[s].data();
                const size_t nblocks = n >> (s + 1);
                if (nblocks >= 14) {
                    #pragma omp for schedule(static)
                    for (size_t b = 0; b < nblocks; ++b) {
                        Fp* __restrict p0 = data + b * len;
                        Fp* __restrict p1 = p0 + half;
                        for (size_t j = 0; j < half; ++j) {
                            Fp u = p0[j];
                            Fp v = Fp::mul(p1[j], tw[j]);
                            p0[j] = Fp::add(u, v);
                            p1[j] = Fp::sub(u, v);
                        }
                    }
                } else {
                    for (size_t b = 0; b < nblocks; ++b) {
                        Fp* __restrict p0 = data + b * len;
                        Fp* __restrict p1 = p0 + half;
                        #pragma omp for schedule(static)
                        for (size_t j = 0; j < half; ++j) {
                            Fp u = p0[j];
                            Fp v = Fp::mul(p1[j], tw[j]);
                            p0[j] = Fp::add(u, v);
                            p1[j] = Fp::sub(u, v);
                        }
                    }
                }
            }
            if (invert) {
                const Fp in = G_NTT.inv_n[log_n];
                #pragma omp for schedule(static)
                for (size_t i = 0; i < n; ++i) data[i] = Fp::mul(data[i], in);
            }
        }
        if (invert) G_STATS.pointwise_muls += n;
    }
}

// ---------------------------------------------------------------------------
// 4. Polynomial Arithmetic, Newton Inversion, Barrett Squaring & Half-GCD
// ---------------------------------------------------------------------------

using Poly = std::vector<Fp>;

static inline void trim(Poly& a) {
    while (!a.empty() && a.back().is_zero()) a.pop_back();
}

static inline size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

static Poly poly_add(const Poly& a, const Poly& b) {
    Poly r(std::max(a.size(), b.size()), Fp::zero());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i];
    for (size_t i = 0; i < b.size(); ++i) r[i] = Fp::add(r[i], b[i]);
    trim(r);
    return r;
}

static Poly poly_sub(const Poly& a, const Poly& b) {
    Poly r(std::max(a.size(), b.size()), Fp::zero());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i];
    for (size_t i = 0; i < b.size(); ++i) r[i] = Fp::sub(r[i], b[i]);
    trim(r);
    return r;
}

static Poly poly_mul(const Poly& a, const Poly& b) {
    if (a.empty() || b.empty()) return {};
    const size_t res_sz = a.size() + b.size() - 1;
    if (std::min(a.size(), b.size()) <= 32) {
        Poly r(res_sz, Fp::zero());
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].is_zero()) continue;
            for (size_t j = 0; j < b.size(); ++j) {
                r[i + j] = Fp::add(r[i + j], Fp::mul(a[i], b[j]));
            }
        }
        trim(r);
        return r;
    }
    size_t n = next_pow2(res_sz);
    Poly fa(n, Fp::zero()), fb(n, Fp::zero());
    std::copy(a.begin(), a.end(), fa.begin());
    std::copy(b.begin(), b.end(), fb.begin());
    ntt(fa, false);
    ntt(fb, false);
    if (n >= 4096) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) fa[i] = Fp::mul(fa[i], fb[i]);
    } else {
        for (size_t i = 0; i < n; ++i) fa[i] = Fp::mul(fa[i], fb[i]);
    }
    G_STATS.pointwise_muls += n;
    ntt(fa, true);
    fa.resize(res_sz);
    trim(fa);
    return fa;
}

static Poly poly_inv_mod_xk(const Poly& f, size_t k) {
    if (k == 0) return {};
    Poly g = {Fp::inv(f[0])};
    for (size_t m = 1; m < k; m <<= 1) {
        size_t m2 = std::min(2 * m, k);
        Poly f_trunc(std::min(f.size(), m2));
        for (size_t i = 0; i < f_trunc.size(); ++i) f_trunc[i] = f[i];
        size_t n = next_pow2(2 * m2);
        Poly fg = f_trunc; fg.resize(n, Fp::zero());
        Poly gg = g;       gg.resize(n, Fp::zero());
        ntt(fg, false);
        ntt(gg, false);
        Fp two = Fp::from_u64(2);
        if (n >= 4096) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                Fp prod = Fp::mul(fg[i], gg[i]);
                gg[i] = Fp::mul(gg[i], Fp::sub(two, prod));
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                Fp prod = Fp::mul(fg[i], gg[i]);
                gg[i] = Fp::mul(gg[i], Fp::sub(two, prod));
            }
        }
        G_STATS.pointwise_muls += 2 * n;
        ntt(gg, true);
        gg.resize(m2);
        g = std::move(gg);
    }
    return g;
}

static std::pair<Poly, Poly> poly_divmod(const Poly& a, const Poly& b) {
    if (a.size() < b.size()) return {{}, a};
    size_t deg_a = a.size() - 1;
    size_t deg_b = b.size() - 1;
    size_t k = deg_a - deg_b + 1;
    if (k <= 32 || deg_b <= 32) {
        Poly r = a;
        Poly q(k, Fp::zero());
        Fp inv_lc = Fp::inv(b.back());
        for (size_t i = k; i-- > 0; ) {
            Fp coeff = Fp::mul(r[i + deg_b], inv_lc);
            q[i] = coeff;
            if (!coeff.is_zero()) {
                for (size_t j = 0; j <= deg_b; ++j) {
                    r[i + j] = Fp::sub(r[i + j], Fp::mul(coeff, b[j]));
                }
            }
        }
        trim(q);
        trim(r);
        return {q, r};
    }
    Poly ra(k), rb(std::min(b.size(), k));
    for (size_t i = 0; i < k; ++i) ra[i] = a[deg_a - i];
    for (size_t i = 0; i < rb.size(); ++i) rb[i] = b[deg_b - i];
    Poly rbi = poly_inv_mod_xk(rb, k);
    Poly rq = poly_mul(ra, rbi);
    Poly q(k, Fp::zero());
    for (size_t i = 0; i < k; ++i) q[k - 1 - i] = (i < rq.size() ? rq[i] : Fp::zero());
    trim(q);
    Poly qb = poly_mul(q, b);
    Poly r = poly_sub(a, qb);
    return {q, r};
}

static Poly poly_mod(const Poly& a, const Poly& b) {
    return poly_divmod(a, b).second;
}

// Preconditioned cyclic-wraparound Barrett modular squaring for fixed monic g of degree D!
struct BarrettMod {
    size_t D;
    size_t N1; // next_pow2(D + 1) -> cyclic wraparound for (S - Q*g) mod (x^N1 - 1)
    size_t N2; // next_pow2(2 * D) -> squaring & quotient
    Poly g;    // monic degree D (size D + 1)
    Poly g_ntt_N1;
    Poly g_inv_ntt_N2; // NTT_{N2}(rev_D(g)^{-1} mod x^{D-1})

    void init(const Poly& g_monic) {
        g = g_monic;
        D = g.size() - 1;
        N1 = next_pow2(D + 1);
        N2 = next_pow2(2 * D);

        g_ntt_N1.assign(N1, Fp::zero());
        for (size_t i = 0; i <= D; ++i) g_ntt_N1[i] = g[i];
        ntt(g_ntt_N1, false);

        Poly rg(D);
        for (size_t i = 0; i < D; ++i) rg[i] = g[D - i];
        Poly g_inv = poly_inv_mod_xk(rg, D - 1);
        g_inv_ntt_N2.assign(N2, Fp::zero());
        for (size_t i = 0; i < g_inv.size(); ++i) g_inv_ntt_N2[i] = g_inv[i];
        ntt(g_inv_ntt_N2, false);
    }

    // Compute A^2 mod g (deg A < D) using ONLY:
    //   2 NTTs of size N2 (squaring) + 2 NTTs of size N2 (quotient) + 2 NTTs of size N1 (cyclic wraparound)!
    //   = equivalent of 10 size-N1 NTTs (or 5 size-N2 NTTs)!
    Poly sqr_mod(const Poly& A) const {
        // 1. S = A^2 of degree <= 2*D - 2
        Poly S(N2, Fp::zero());
        for (size_t i = 0; i < A.size(); ++i) S[i] = A[i];
        ntt(S, false);
        #pragma omp parallel for schedule(static) if(N2 >= 4096)
        for (size_t i = 0; i < N2; ++i) S[i] = Fp::sqr(S[i]);
        G_STATS.pointwise_muls += N2;
        ntt(S, true);

        // 2. rev(Q) = rev_{2D-2}(S) * g_inv mod x^{D-1}
        Poly buf(N2, Fp::zero());
        #pragma omp parallel for schedule(static) if(D >= 4096)
        for (size_t j = 0; j < D - 1; ++j) buf[j] = S[2 * D - 2 - j];
        ntt(buf, false);
        #pragma omp parallel for schedule(static) if(N2 >= 4096)
        for (size_t i = 0; i < N2; ++i) buf[i] = Fp::mul(buf[i], g_inv_ntt_N2[i]);
        G_STATS.pointwise_muls += N2;
        ntt(buf, true);

        // 3. Q has degree <= D - 2; compute (Q * g) mod (x^N1 - 1) via size-N1 NTT!
        Poly Q_ntt(N1, Fp::zero());
        for (size_t i = 0; i < D - 1; ++i) Q_ntt[i] = buf[D - 2 - i];
        ntt(Q_ntt, false);
        #pragma omp parallel for schedule(static) if(N1 >= 4096)
        for (size_t i = 0; i < N1; ++i) Q_ntt[i] = Fp::mul(Q_ntt[i], g_ntt_N1[i]);
        G_STATS.pointwise_muls += N1;
        ntt(Q_ntt, true);

        // 4. R = (S - Q*g) mod (x^N1 - 1); fold S mod (x^N1 - 1) and subtract!
        Poly R(D, Fp::zero());
        #pragma omp parallel for schedule(static) if(D >= 4096)
        for (size_t i = 0; i < D; ++i) {
            Fp s_fold = S[i];
            if (i + N1 <= 2 * D - 2) s_fold = Fp::add(s_fold, S[i + N1]);
            R[i] = Fp::sub(s_fold, Q_ntt[i]);
        }
        trim(R);
        return R;
    }

    // O(D) multiplication by x mod g: shift up by 1 and subtract top * g!
    Poly mul_x_mod(const Poly& A) const {
        if (A.empty()) return {};
        Poly R(D, Fp::zero());
        Fp top = (A.size() == D) ? A[D - 1] : Fp::zero();
        for (size_t i = std::min(A.size(), D - 1); i-- > 0; ) {
            R[i + 1] = A[i];
        }
        if (!top.is_zero()) {
            #pragma omp parallel for schedule(static) if(D >= 4096)
            for (size_t i = 0; i < D; ++i) {
                R[i] = Fp::sub(R[i], Fp::mul(top, g[i]));
            }
        }
        trim(R);
        return R;
    }
};

// Subquadratic Half-GCD (von zur Gathen & Gerhard, Algorithm 11.4)
struct Mat2 {
    Poly m00, m01, m10, m11;
    static Mat2 identity() { return {{Fp::one()}, {}, {}, {Fp::one()}}; }
};

static Mat2 mat_mul(const Mat2& A, const Mat2& B) {
    return {
        poly_add(poly_mul(A.m00, B.m00), poly_mul(A.m01, B.m10)),
        poly_add(poly_mul(A.m00, B.m01), poly_mul(A.m01, B.m11)),
        poly_add(poly_mul(A.m10, B.m00), poly_mul(A.m11, B.m10)),
        poly_add(poly_mul(A.m10, B.m01), poly_mul(A.m11, B.m11)),
    };
}

static std::pair<Poly, Poly> mat_apply(const Mat2& M, const Poly& a, const Poly& b) {
    return {
        poly_add(poly_mul(M.m00, a), poly_mul(M.m01, b)),
        poly_add(poly_mul(M.m10, a), poly_mul(M.m11, b)),
    };
}

static Poly poly_shift_down(const Poly& a, size_t k) {
    if (a.size() <= k) return {};
    return Poly(a.begin() + k, a.end());
}

// Compute 2x2 matrix M with det = +-1 reducing (a, b) (deg a > deg b) until
// first entry has deg >= m and second has deg < m, where m = ceil(deg(a)/2).
static Mat2 half_gcd(const Poly& a, const Poly& b) {
    int deg_a = (int)a.size() - 1;
    int m = (deg_a + 1) / 2;
    if ((int)b.size() - 1 < m) return Mat2::identity();

    if (deg_a <= 64) {
        Poly r0 = a, r1 = b;
        Mat2 M = Mat2::identity();
        while ((int)r1.size() - 1 >= m) {
            auto [q, r2] = poly_divmod(r0, r1);
            // [0, 1; 1, -q] * M
            Poly nm00 = M.m10, nm01 = M.m11;
            Poly nm10 = poly_sub(M.m00, poly_mul(q, M.m10));
            Poly nm11 = poly_sub(M.m01, poly_mul(q, M.m11));
            M = {std::move(nm00), std::move(nm01), std::move(nm10), std::move(nm11)};
            r0 = std::move(r1);
            r1 = std::move(r2);
        }
        return M;
    }

    Poly a_hi = poly_shift_down(a, m);
    Poly b_hi = poly_shift_down(b, m);
    Mat2 R = half_gcd(a_hi, b_hi);
    auto [c, d] = mat_apply(R, a, b);
    if ((int)d.size() - 1 < m) return R;

    auto [q, e] = poly_divmod(c, d);
    // Q = [0, 1; 1, -q] * R
    Mat2 QR = {
        R.m10, R.m11,
        poly_sub(R.m00, poly_mul(q, R.m10)),
        poly_sub(R.m01, poly_mul(q, R.m11)),
    };
    if ((int)e.size() - 1 < m) return QR;

    int deg_d = (int)d.size() - 1;
    int l = 2 * m - deg_d;
    Poly d_hi = poly_shift_down(d, l);
    Poly e_hi = poly_shift_down(e, l);
    Mat2 S = half_gcd(d_hi, e_hi);
    return mat_mul(S, QR);
}

static Poly poly_gcd(Poly a, Poly b) {
    trim(a); trim(b);
    if (a.size() < b.size()) std::swap(a, b);
    while (!b.empty()) {
        if (a.size() == b.size()) {
            a = poly_mod(a, b);
            std::swap(a, b);
            continue;
        }
        if (a.size() <= 128) {
            Poly r = poly_mod(a, b);
            a = std::move(b);
            b = std::move(r);
        } else {
            Mat2 M = half_gcd(a, b);
            auto [na, nb] = mat_apply(M, a, b);
            a = std::move(na);
            b = std::move(nb);
            if (!b.empty()) {
                Poly r = poly_mod(a, b);
                a = std::move(b);
                b = std::move(r);
            }
        }
    }
    if (!a.empty()) {
        Fp inv_lc = Fp::inv(a.back());
        for (auto& c : a) c = Fp::mul(c, inv_lc);
    }
    return a;
}

// Compute poly_pow_mod for small degree polynomials (Cantor-Zassenhaus root splitting)
static Poly poly_pow_mod_small(Poly base, const u64 exp[4], const Poly& mod) {
    Poly res = {Fp::one()};
    bool started = false;
    for (int i = 3; i >= 0; --i) {
        for (int bit = 63; bit >= 0; --bit) {
            if (started) res = poly_mod(poly_mul(res, res), mod);
            if ((exp[i] >> bit) & 1ULL) {
                started = true;
                res = poly_mod(poly_mul(res, base), mod);
            }
        }
    }
    return res;
}

static void find_roots_split(const Poly& f, std::vector<Fp>& roots, std::mt19937_64& rng) {
    if (f.size() <= 1) return;
    if (f.size() == 2) {
        // f = f[0] + f[1]*x = 0 => x = -f[0]/f[1]
        roots.push_back(Fp::neg(Fp::mul(f[0], Fp::inv(f[1]))));
        return;
    }
    // (p - 1) / 2
    u64 half_pm1[4];
    u64 borrow = 0;
    u64 pm1[4] = {pallas_consts::P_LIMBS[0] - 1, pallas_consts::P_LIMBS[1],
                  pallas_consts::P_LIMBS[2], pallas_consts::P_LIMBS[3]};
    for (int i = 3; i >= 0; --i) {
        half_pm1[i] = (pm1[i] >> 1) | (borrow << 63);
        borrow = pm1[i] & 1ULL;
    }
    while (true) {
        u64 raw[4] = {rng(), rng(), rng(), rng() & 0x3fffffffffffffffULL};
        Fp c = Fp::from_raw(raw);
        Poly xc = {c, Fp::one()};
        Poly h = poly_pow_mod_small(xc, half_pm1, f);
        h = poly_sub(h, {Fp::one()});
        Poly g = poly_gcd(f, h);
        if (g.size() > 1 && g.size() < f.size()) {
            Poly q = poly_divmod(f, g).first;
            find_roots_split(g, roots, rng);
            find_roots_split(q, roots, rng);
            return;
        }
    }
}

static Fp poly_eval(const Poly& f, const Fp& x) {
    Fp acc = Fp::zero();
    for (size_t i = f.size(); i-- > 0; ) {
        acc = Fp::add(Fp::mul(acc, x), f[i]);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// 5. Built-In Self-Test & Concrete Collision Finder
// ---------------------------------------------------------------------------

static void self_test() {
    // 1. Official halo2_poseidon R=56 test vector
    Fp nk = Fp::from_raw(pallas_consts::TEST_NK);
    Fp rho = Fp::from_raw(pallas_consts::TEST_RHO);
    Fp exp_dig = Fp::from_raw(pallas_consts::TEST_DIG_R56);
    Fp got_dig = orchard_hash(nk, rho, 56);
    if (got_dig != exp_dig) {
        std::fprintf(stderr, "FATAL: R=56 official vector mismatch!\n  got=%s\n  exp=%s\n",
                     got_dig.to_hex_be().c_str(), exp_dig.to_hex_be().c_str());
        std::exit(1);
    }
    // 2. Test NTT + BarrettMod + Half-GCD on degree-137 polynomial with known roots!
    std::mt19937_64 rng(12345);
    Poly g = {Fp::one()};
    std::vector<Fp> planted = {Fp::from_u64(7), Fp::from_u64(42), Fp::from_u64(999999)};
    for (auto r : planted) g = poly_mul(g, {Fp::neg(r), Fp::one()});
    // Multiply by random degree-134 polynomial
    Poly rnd(135);
    for (int i = 0; i < 134; ++i) rnd[i] = Fp::from_u64(rng() + 1);
    rnd[134] = Fp::one();
    g = poly_mul(g, rnd);
    BarrettMod bm;
    bm.init(g);
    // Compute T^p mod g using BarrettMod
    int k_skip = 63 - __builtin_clzll(bm.D - 1);
    Poly A((1ULL << k_skip) + 1, Fp::zero());
    A[1ULL << k_skip] = Fp::one();
    for (int bit = 254 - k_skip - 1; bit >= 0; --bit) {
        A = bm.sqr_mod(A);
        if ((pallas_consts::P_LIMBS[bit / 64] >> (bit % 64)) & 1ULL) {
            A = bm.mul_x_mod(A);
        }
    }
    Poly h = poly_sub(A, {Fp::zero(), Fp::one()});
    Poly u = poly_gcd(g, h);
    std::vector<Fp> roots;
    find_roots_split(u, roots, rng);
    for (auto r : planted) {
        if (std::find(roots.begin(), roots.end(), r) == roots.end()) {
            std::fprintf(stderr, "FATAL: self-test missed planted root!\n");
            std::exit(1);
        }
    }
    std::printf("[SELF-TEST PASS] Official R=56 Pallas vector + BarrettMod + Half-GCD + Cantor-Zassenhaus (deg=137, found %zu roots)\n",
                roots.size());
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    init_globals();
    self_test();

    int R = (argc > 1) ? std::atoi(argv[1]) : 0;
    int j_fix = (argc > 2) ? std::atoi(argv[2]) : 0;
    u64 seed_start = (argc > 3) ? std::strtoull(argv[3], nullptr, 10) : 1;
    int max_trials = (argc > 4) ? std::atoi(argv[4]) : 5;
    bool use_qr_half = (argc > 5) ? (std::atoi(argv[5]) != 0) : false; // false: T^p - T (p=0.632), true: T^{(p-1)/2}-1 (p=0.393)

    size_t D = 1;
    for (int i = 0; i < R + 6; ++i) D *= 5;
    size_t N_interp = next_pow2(D + 1);
    std::printf("\n=== Poseidon-Orchard Concrete Collision Search: R=%d (D = 5^%d = %zu, N_interp=%zu, threads=%d) ===\n",
                R, R + 6, D, N_interp, omp_get_max_threads());
    std::fflush(stdout);

    auto t_start = std::chrono::steady_clock::now();
    G_STATS = {};

    // Phase 1: Interpolate f(T) = H_R(L^(j_fix)(T)) ONCE (reusable across trials! Only constant term c_0 changes!)
    std::printf("[Phase 1] Evaluating H_%d(L^(%d)(w^k)) at N=%zu points...\n", R, j_fix, N_interp);
    std::fflush(stdout);
    auto t1 = std::chrono::steady_clock::now();
    const int log_n = __builtin_ctzll(N_interp);
    Fp w_n = Fp::pow_u64(G_W32, 1ULL << (32 - log_n));
    Poly f(N_interp);
    {
        const int nt = omp_get_max_threads();
        const size_t chunk = (N_interp + nt - 1) / nt;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < nt; ++t) {
            size_t st = (size_t)t * chunk;
            size_t en = std::min(N_interp, st + chunk);
            if (st >= en) continue;
            Fp x = Fp::pow_u64(w_n, st);
            for (size_t k = st; k < en; ++k) {
                f[k] = eval_bypass2(x, R, j_fix);
                x = Fp::mul(x, w_n);
            }
        }
    }
    auto t1_eval = std::chrono::steady_clock::now();
    ntt(f, true);
    auto t1_end = std::chrono::steady_clock::now();

    // BUILT-IN 100% SOUNDNESS CHECK: coefficients D+1 .. N_interp-1 MUST ALL BE ZERO!
    for (size_t i = D + 1; i < N_interp; ++i) {
        if (!f[i].is_zero()) {
            std::fprintf(stderr, "FATAL: Nonzero coeff above degree D at index %zu!\n", i);
            return 2;
        }
    }
    if (f[D].is_zero()) {
        std::fprintf(stderr, "FATAL: Leading coeff f[D] is zero!\n");
        return 2;
    }
    f.resize(D + 1);
    // Spot-check interpolated f(T) against direct eval_bypass2 at T = 1234567
    Fp t_chk = Fp::from_u64(1234567);
    if (poly_eval(f, t_chk) != eval_bypass2(t_chk, R, j_fix)) {
        std::fprintf(stderr, "FATAL: Interpolated polynomial spot-check failed!\n");
        return 2;
    }
    double eval_s = std::chrono::duration<double>(t1_eval - t1).count();
    double intt_s = std::chrono::duration<double>(t1_end - t1_eval).count();
    std::printf("[Phase 1 DONE] eval=%.3fs, INTT=%.3fs | Verified exact deg=%zu (all %zu top coeffs == 0, spot-check OK)\n",
                eval_s, intt_s, D, N_interp - D - 1);
    std::fflush(stdout);

    // Normalize f to monic: f_monic(T) = lc^{-1} * f(T), so f(T) = y* <=> f_monic(T) - lc^{-1}*y* = 0!
    Fp inv_lc = Fp::inv(f[D]);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i <= D; ++i) f[i] = Fp::mul(f[i], inv_lc);

    std::mt19937_64 rng(20261205ULL + (u64)R * 1000 + seed_start);

    for (int trial = 0; trial < max_trials; ++trial) {
        // Pick deterministic target input (nk1, rho1) off L^(j_fix)
        u64 nk1_u = seed_start + (u64)trial * 2 + 1000;
        u64 rho1_u = seed_start + (u64)trial * 2 + 2001;
        Fp nk1 = Fp::from_u64(nk1_u);
        Fp rho1 = Fp::from_u64(rho1_u);
        Fp y_star = orchard_hash(nk1, rho1, R);

        Poly g = f;
        g[0] = Fp::sub(g[0], Fp::mul(y_star, inv_lc));

        NTTStats st_before = G_STATS;
        auto t2 = std::chrono::steady_clock::now();
        BarrettMod bm;
        bm.init(g);
        auto t2_pre = std::chrono::steady_clock::now();

        // Phase 2: Compute T^E mod g(T) where E = p (or (p-1)/2)
        u64 exp_limbs[4];
        int top_bit = 254;
        if (use_qr_half) {
            u64 borrow = 0;
            u64 pm1[4] = {pallas_consts::P_LIMBS[0] - 1, pallas_consts::P_LIMBS[1],
                          pallas_consts::P_LIMBS[2], pallas_consts::P_LIMBS[3]};
            for (int i = 3; i >= 0; --i) {
                exp_limbs[i] = (pm1[i] >> 1) | (borrow << 63);
                borrow = pm1[i] & 1ULL;
            }
            top_bit = 253;
        } else {
            for (int i = 0; i < 4; ++i) exp_limbs[i] = pallas_consts::P_LIMBS[i];
            top_bit = 254;
        }

        int k_skip = 63 - __builtin_clzll(D - 1);
        int n_sqrs = top_bit - k_skip;
        std::printf("[Trial %d] Phase 2: Barrett precomp=%.3fs | Computing T^%s mod g (%d squarings, skipped first %d)...\n",
                    trial, std::chrono::duration<double>(t2_pre - t2).count(),
                    use_qr_half ? "((p-1)/2)" : "p", n_sqrs, k_skip);
        std::fflush(stdout);

        Poly A((1ULL << k_skip) + 1, Fp::zero());
        A[1ULL << k_skip] = Fp::one();
        int delta_muls = 0;
        for (int bit = top_bit - k_skip - 1; bit >= 0; --bit) {
            A = bm.sqr_mod(A);
            if ((exp_limbs[bit / 64] >> (bit % 64)) & 1ULL) {
                A = bm.mul_x_mod(A);
                delta_muls++;
            }
            int step_idx = top_bit - k_skip - bit;
            if (step_idx == 1 || step_idx % 40 == 0 || bit == 0) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2_pre).count();
                std::printf("  ... step=%3d/%d elapsed=%.2fs\n", step_idx, n_sqrs, el);
                std::fflush(stdout);
            }
        }
        auto t2_end = std::chrono::steady_clock::now();

        // Phase 3: Half-GCD
        Poly h = use_qr_half ? poly_sub(A, {Fp::one()}) : poly_sub(A, {Fp::zero(), Fp::one()});
        Poly u = poly_gcd(g, h);
        auto t3_end = std::chrono::steady_clock::now();

        size_t n_roots = (u.size() > 0) ? (u.size() - 1) : 0;
        double frob_s = std::chrono::duration<double>(t2_end - t2_pre).count();
        double gcd_s = std::chrono::duration<double>(t3_end - t2_end).count();
        u64 trial_bfly = G_STATS.ntt_butterflies - st_before.ntt_butterflies;
        u64 trial_ntts = G_STATS.ntt_calls - st_before.ntt_calls;
        std::printf("[Trial %d] Phase 2 frob=%.3fs (%d sqrs + %d shift-x) | Phase 3 Half-GCD=%.3fs | roots=%zu | NTTs=%lu bflies=%lu\n",
                    trial, frob_s, n_sqrs, delta_muls, gcd_s, n_roots, trial_ntts, trial_bfly);
        std::fflush(stdout);

        if (n_roots > 0) {
            std::vector<Fp> roots;
            find_roots_split(u, roots, rng);
            for (auto& r : roots) {
                Fp check_y = eval_bypass2(r, R, j_fix);
                if (check_y != y_star) {
                    std::fprintf(stderr, "FATAL: Root verification failed!\n");
                    return 3;
                }
                std::printf("COLLISION_WITNESS R=%d j_fix=%d nk1=%s rho1=%s T2=%s digest=%s total_s=%.3f frob_s=%.3f gcd_s=%.3f ntt_bfly=%lu\n",
                            R, j_fix,
                            nk1.to_hex_be().c_str(),
                            rho1.to_hex_be().c_str(),
                            r.to_hex_be().c_str(),
                            y_star.to_hex_be().c_str(),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(),
                            frob_s, gcd_s, trial_bfly);
                std::fflush(stdout);
            }
            return 0;
        }
    }
    std::printf("No root found in %d trials (increase max_trials)\n", max_trials);
    return 1;
}
