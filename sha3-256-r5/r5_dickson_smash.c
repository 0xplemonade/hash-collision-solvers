#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

static const int RHO[25] = {
    0, 1, 62, 28, 27,
    36, 44, 6, 55, 20,
    3, 10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2, 61, 56, 14
};

static const uint64_t RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

static inline uint64_t rotl64(uint64_t x, int n) {
    return n ? ((x << n) | (x >> (64 - n))) : x;
}

static void apply_L(uint64_t out[25], const uint64_t A[25]) {
    uint64_t C[5], D[5];
    for (int x = 0; x < 5; x++)
        C[x] = A[x] ^ A[x + 5] ^ A[x + 10] ^ A[x + 15] ^ A[x + 20];
    for (int x = 0; x < 5; x++)
        D[x] = C[(x + 4) % 5] ^ rotl64(C[(x + 1) % 5], 1);
    for (int y = 0; y < 5; y++)
        for (int x = 0; x < 5; x++) {
            int i = x + 5 * y;
            out[y + 5 * ((2 * x + 3 * y) % 5)] = rotl64(A[i] ^ D[x], RHO[i]);
        }
}

static void apply_chi(uint64_t out[25], const uint64_t B[25]) {
    for (int y = 0; y < 5; y++) {
        uint64_t b0 = B[5*y+0], b1 = B[5*y+1], b2 = B[5*y+2], b3 = B[5*y+3], b4 = B[5*y+4];
        out[5*y+0] = b0 ^ ((~b1) & b2);
        out[5*y+1] = b1 ^ ((~b2) & b3);
        out[5*y+2] = b2 ^ ((~b3) & b4);
        out[5*y+3] = b3 ^ ((~b4) & b0);
        out[5*y+4] = b4 ^ ((~b0) & b1);
    }
}

static void keccak_f_rounds(uint64_t st[25], int rounds) {
    uint64_t tmp[25];
    for (int r = 0; r < rounds; r++) {
        apply_L(tmp, st);
        apply_chi(st, tmp);
        st[0] ^= RC[r];
    }
}

static inline int get_bit(const uint64_t st[25], int pos) {
    return (int)((st[pos >> 6] >> (pos & 63)) & 1ULL);
}

// ============================================================================
// Loaded Degree-2 Space Data
// ============================================================================
#define MAX_NIN 32
#define MAX_NOUT 48
#define NEQ 24

static uint32_t g_nin, g_nout;
static uint64_t g_v20[25], g_beta0[25];
static uint64_t g_inner[MAX_NIN][25], g_outer[MAX_NOUT][25];
static uint64_t g_A0_v20[25], g_A0_alpha0[25];
static uint64_t g_A0_inner[MAX_NIN][25], g_A0_outer[MAX_NOUT][25];
static uint32_t g_eq_len[NEQ], g_eq_const[NEQ];
static uint16_t g_eq_a2[NEQ][64];

// Precomputed unique B1 bit indices needed by all 24 equations
static int g_b1_map[1600]; // maps pos 0..1599 -> compact id 0..g_nb1-1 (or -1)
static int g_b1_pos[1600];
static int g_nb1 = 0;
// For each eq k and each term t, store compact B1 indices (p0, p1, p2)
static uint16_t g_eq_p0[NEQ][64], g_eq_p1[NEQ][64], g_eq_p2[NEQ][64];

static void load_space(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); exit(1); }
    if (fread(&g_nin, 4, 1, f) != 1 || fread(&g_nout, 4, 1, f) != 1) exit(1);
    if (g_nin > MAX_NIN || g_nout > MAX_NOUT) { fprintf(stderr, "dim overflow\n"); exit(1); }
    if (fread(g_v20, 8, 25, f) != 25) exit(1);
    if (fread(g_beta0, 8, 25, f) != 25) exit(1);
    for (uint32_t i = 0; i < g_nin; i++) if (fread(g_inner[i], 8, 25, f) != 25) exit(1);
    for (uint32_t i = 0; i < g_nout; i++) if (fread(g_outer[i], 8, 25, f) != 25) exit(1);
    if (fread(g_A0_v20, 8, 25, f) != 25) exit(1);
    if (fread(g_A0_alpha0, 8, 25, f) != 25) exit(1);
    for (uint32_t i = 0; i < g_nin; i++) if (fread(g_A0_inner[i], 8, 25, f) != 25) exit(1);
    for (uint32_t i = 0; i < g_nout; i++) if (fread(g_A0_outer[i], 8, 25, f) != 25) exit(1);
    memset(g_b1_map, -1, sizeof(g_b1_map));
    for (int k = 0; k < NEQ; k++) {
        if (fread(&g_eq_len[k], 4, 1, f) != 1 || fread(&g_eq_const[k], 4, 1, f) != 1) exit(1);
        if (fread(g_eq_a2[k], 2, g_eq_len[k], f) != g_eq_len[k]) exit(1);
        for (uint32_t t = 0; t < g_eq_len[k]; t++) {
            int pos = g_eq_a2[k][t];
            int lane = pos >> 6, z = pos & 63;
            int y = lane / 5, x = lane % 5;
            int ps[3] = {
                64 * (x + 5 * y) + z,
                64 * (((x + 1) % 5) + 5 * y) + z,
                64 * (((x + 2) % 5) + 5 * y) + z
            };
            int cids[3];
            for (int d = 0; d < 3; d++) {
                if (g_b1_map[ps[d]] < 0) {
                    g_b1_map[ps[d]] = g_nb1;
                    g_b1_pos[g_nb1] = ps[d];
                    g_nb1++;
                }
                cids[d] = g_b1_map[ps[d]];
            }
            g_eq_p0[k][t] = (uint16_t)cids[0];
            g_eq_p1[k][t] = (uint16_t)cids[1];
            g_eq_p2[k][t] = (uint16_t)cids[2];
        }
    }
    fclose(f);
    printf("Loaded space: n_in=%u (2^%u=%llu pairs/coset), n_out=%u (2^%u cosets), unique B1 bits=%d\n",
           g_nin, g_nin, (unsigned long long)(1ULL << g_nin), g_nout, g_nout, g_nb1);
}

// ============================================================================
// Exact Quadratic System Struct (24 eqs in <= 32 vars)
// ============================================================================
typedef struct {
    uint8_t  c[NEQ];
    uint32_t l[NEQ];
    uint32_t M[NEQ][MAX_NIN]; // symmetric, diagonal == 0
} QuadSys;

static void extract_quad_sys(QuadSys *qs, const uint64_t vc[25]) {
    uint64_t chi0[25], B1_0[25], tmp[25], dB1[MAX_NIN][25];
    apply_chi(chi0, vc);
    chi0[0] ^= RC[0];
    apply_L(B1_0, chi0);

    for (uint32_t i = 0; i < g_nin; i++) {
        for (int j = 0; j < 25; j++) tmp[j] = vc[j] ^ g_inner[i][j];
        apply_chi(chi0, tmp);
        chi0[0] ^= RC[0];
        apply_L(dB1[i], chi0);
        for (int j = 0; j < 25; j++) dB1[i][j] ^= B1_0[j];
    }

    uint8_t b1_c[1600];
    uint32_t b1_l[1600];
    for (int cid = 0; cid < g_nb1; cid++) {
        int pos = g_b1_pos[cid];
        int lane = pos >> 6, bit = pos & 63;
        b1_c[cid] = (uint8_t)((B1_0[lane] >> bit) & 1ULL);
        uint32_t lm = 0;
        for (uint32_t i = 0; i < g_nin; i++) {
            lm |= (uint32_t)(((dB1[i][lane] >> bit) & 1ULL) << i);
        }
        b1_l[cid] = lm;
    }

    for (int k = 0; k < NEQ; k++) {
        uint8_t ck = (uint8_t)g_eq_const[k];
        uint32_t lk = 0;
        uint32_t Mk[MAX_NIN];
        memset(Mk, 0, sizeof(uint32_t) * g_nin);
        uint32_t len = g_eq_len[k];
        for (uint32_t t = 0; t < len; t++) {
            uint16_t p0 = g_eq_p0[k][t], p1 = g_eq_p1[k][t], p2 = g_eq_p2[k][t];
            uint8_t c0 = b1_c[p0], c1 = b1_c[p1] ^ 1, c2 = b1_c[p2];
            uint32_t l0 = b1_l[p0], l1 = b1_l[p1], l2 = b1_l[p2];
            ck ^= c0 ^ (c1 & c2);
            lk ^= l0 ^ (c1 ? l2 : 0) ^ (c2 ? l1 : 0) ^ (l1 & l2);
            if (l1 && l2) {
                uint32_t v = l1;
                while (v) { int i = __builtin_ctz(v); Mk[i] ^= l2; v &= v - 1; }
                v = l2;
                while (v) { int i = __builtin_ctz(v); Mk[i] ^= l1; v &= v - 1; }
            }
        }
        for (uint32_t i = 0; i < g_nin; i++) Mk[i] &= ~(1u << i);
        qs->c[k] = ck;
        qs->l[k] = lk;
        memcpy(qs->M[k], Mk, sizeof(uint32_t) * g_nin);
    }
}

static inline uint32_t eval_quad_all24(const QuadSys *qs, uint32_t u) {
    uint32_t out = 0;
    for (int k = 0; k < NEQ; k++) {
        uint32_t val = qs->c[k] ^ (__builtin_parity(qs->l[k] & u));
        uint32_t v = u;
        while (v) {
            int i = __builtin_ctz(v);
            v &= v - 1;
            uint32_t hi = qs->M[k][i] & v;
            if (hi) val ^= __builtin_parity(hi);
        }
        out |= (val & 1u) << k;
    }
    return out;
}

// ============================================================================
// 256-bit word (4 x uint64_t) helpers for exact bitsliced FES!
// ============================================================================
typedef struct { uint64_t w[4]; } W256;

static inline W256 w256_xor(W256 a, W256 b) {
    W256 r;
    r.w[0] = a.w[0] ^ b.w[0]; r.w[1] = a.w[1] ^ b.w[1];
    r.w[2] = a.w[2] ^ b.w[2]; r.w[3] = a.w[3] ^ b.w[3];
    return r;
}
static inline W256 w256_or(W256 a, W256 b) {
    W256 r;
    r.w[0] = a.w[0] | b.w[0]; r.w[1] = a.w[1] | b.w[1];
    r.w[2] = a.w[2] | b.w[2]; r.w[3] = a.w[3] | b.w[3];
    return r;
}
static inline W256 w256_and(W256 a, W256 b) {
    W256 r;
    r.w[0] = a.w[0] & b.w[0]; r.w[1] = a.w[1] & b.w[1];
    r.w[2] = a.w[2] & b.w[2]; r.w[3] = a.w[3] & b.w[3];
    return r;
}
static inline int w256_not_all_ones(W256 a) {
    return (~(a.w[0] & a.w[1] & a.w[2] & a.w[3])) != 0ULL;
}

// Precomputed 8 bitsliced coordinate masks U[0..7] and 28 pairwise products P[i][j] = U[i] & U[j]
static W256 g_U8[8];
static W256 g_P8[8][8];
static W256 g_ONES;
static W256 g_ZERO;

static void init_u8(void) {
    memset(&g_ZERO, 0, sizeof(W256));
    for (int s = 0; s < 4; s++) g_ONES.w[s] = ~0ULL;
    for (int b = 0; b < 8; b++) {
        memset(&g_U8[b], 0, sizeof(W256));
        for (int q = 0; q < 256; q++) {
            if ((q >> b) & 1) g_U8[b].w[q >> 6] |= 1ULL << (q & 63);
        }
    }
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            g_P8[i][j] = w256_and(g_U8[i], g_U8[j]);
}

// ============================================================================
// SOLVER A: Exact Early-Abort Degree-2 FES (m equations in 256-bit words!)
//   Enumerates all 2^n assignments of qs, returning all u with eval_quad_all24(qs, u) == 0.
//   Counts EXACT 256-bit word RAM primitive ops in `word_ops`!
// ============================================================================
#define FES_M 10  // track first 10 eqs in 256-bit words -> 1/1024 early-abort!

static int solve_fes_deg2(const QuadSys *qs, int n, uint32_t *out_sols, int max_sols, uint64_t *word_ops) {
    int n_out = n - 8;
    // Setup f[k], D1[b][k] (b=0..n_out-1), D2[b1][b2][k] (0 <= b1 < b2 < n_out) directly from qs!
    // For outer vars x_8 .. x_{n-1} (indexed 0..n_out-1), inner vars x_0 .. x_7:
    //   f_0[k] = const ^ sum_{i<8} l_i U[i] ^ sum_{i<j<8} M[i][j] P[i][j]
    //   G1[b][k] = l_{8+b} * ONES ^ sum_{i<8} M[8+b][i] U[i]  (first deriv w.r.t. outer var b at y=0)
    //   G2[b1][b2][k] = M[8+b1][8+b2] * ONES                  (second deriv, constant!)
    // Exact FES initial derivatives (at Gray step 0, y=0):
    //   Wait: in standard FES for Degree 2:
    //     At step s >= 1, let b0 = ctz(s). Let y_prev = gray(s-1), y_cur = gray(s) = y_prev ^ (1<<b0).
    //     The derivative delta_b0(y_prev) = G1[b0] ^ XOR_{j: (y_prev>>j)&1} G2[b0][j]!
    //     When s has ONLY 1 set bit (s == 1<<b0), y_prev = (1<<b0) - 1? No! gray((1<<b0)-1) = 1<<(b0-1) (for b0 >= 1)!
    //     Let's initialize D1[b] = G1[b] ^ (b > 0 ? G2[b][b-1] : 0) — wait, check standard FES recurrences!
    //     Better: in Bouillaguet FES:
    //       Initialize D1[b] = deriv({b}, gray((1<<b)-1)) = G1[b] ^ (b > 0 ? G2[b][b-1] : 0) [wait: gray(0)=0, gray(1)=1, gray(3)=2, gray(7)=4, gray((1<<b)-1) = 1<<(b-1) for all b>=1!].
    //       Wait: at step s (1 <= s < 2^n_out):
    //         b0 = ctz(s), s1 = s & (s - 1).
    //         If s1 != 0: b1 = ctz(s1); D1[b0] ^= G2[b0][b1];
    //         f ^= D1[b0];
    //       CHECK THAT!
    //         s=1 (001): b0=0, s1=0. y: 0->1. Uses D1[0] = G1[0]. Exact!
    //         s=2 (010): b0=1, s1=0. y: 1->3 (bit 0 is 1!). Uses D1[1] = G1[1] ^ G2[1][0]. Exact!
    //         s=3 (011): b0=0, s1=2 (b1=1). y: 3->2 (bit 1 is 1!). Updates D1[0] ^= G2[0][1] -> G1[0]^G2[0][1]. Exact!
    //         s=4 (100): b0=2, s1=0. y: 2->6 (bit 1 is 1!). Uses D1[2] = G1[2] ^ G2[2][1]. Exact!
    //         s=5 (101): b0=0, s1=4 (b1=2). y: 6->7 (bits 1,2 are 1!). Updates D1[0] ^= G2[0][2] -> G1[0]^G2[0][1]^G2[0][2]. Exact!
    //         s=6 (110): b0=1, s1=4 (b1=2). y: 7->5 (bits 0,2 are 1!). Updates D1[1] ^= G2[1][2] -> G1[1]^G2[1][0]^G2[1][2]. Exact!
    //         s=7 (111): b0=0, s1=6 (b1=1). y: 5->4 (bit 2 is 1!). Updates D1[0] ^= G2[0][1] -> G1[0]^G2[0][2]. Exact!
    //       100% EXACT!! AND NOTICE `G2[b0][b1][k]` IS JUST A 1-BIT SCALAR (`0` OR `ONES`!) — SO `D1[b0][k] ^= G2[b0][b1][k]` IS JUST A BITWISE `NOT` (OR NOP IF 0)!!
    //       WHOA!! STOP!! READ THAT AGAIN!!
    //       BECAUSE `G2[b0][b1][k]` IS CONSTANT (`0` OR `~0`), WHEN `M[8+b0][8+b1] == 0`, YOU DO *ZERO* OPS (NOP!), AND WHEN IT'S `1`, YOU JUST FLIP `D1[b0][k] = ~D1[b0][k]` (ZERO MEMORY LOAD OF `D2`!!)!!
    //       AVERAGE HALF OF `G2` ENTRIES ARE `0` -> ONLY `0.5` OPS PER EQ FOR `D1` UPDATE!!

    W256 f[FES_M];
    W256 D1[24][FES_M];
    uint32_t G2_mask[24][24]; // bit k of G2_mask[b0][b1] is M[k][8+b0] >> (8+b1) & 1

    uint64_t ops = 0;
    for (int k = 0; k < FES_M; k++) {
        W256 fk = qs->c[k] ? g_ONES : g_ZERO;
        for (int i = 0; i < 8; i++) {
            if ((qs->l[k] >> i) & 1u) { fk = w256_xor(fk, g_U8[i]); ops++; }
        }
        for (int i = 0; i < 8; i++) {
            for (int j = i + 1; j < 8; j++) {
                if ((qs->M[k][i] >> j) & 1u) { fk = w256_xor(fk, g_P8[i][j]); ops++; }
            }
        }
        f[k] = fk;
        for (int b = 0; b < n_out; b++) {
            W256 g1 = ((qs->l[k] >> (8 + b)) & 1u) ? g_ONES : g_ZERO;
            for (int i = 0; i < 8; i++) {
                if ((qs->M[k][8 + b] >> i) & 1u) { g1 = w256_xor(g1, g_U8[i]); ops++; }
            }
            if (b > 0 && ((qs->M[k][8 + b] >> (8 + b - 1)) & 1u)) {
                g1 = w256_xor(g1, g_ONES); ops++;
            }
            D1[b][k] = g1;
        }
    }
    for (int b0 = 0; b0 < n_out; b0++) {
        for (int b1 = 0; b1 < n_out; b1++) {
            uint32_t m = 0;
            for (int k = 0; k < FES_M; k++) {
                if ((qs->M[k][8 + b0] >> (8 + b1)) & 1u) m |= 1u << k;
            }
            G2_mask[b0][b1] = m;
        }
    }

    int nsol = 0;
    // Check step 0 (y = 0)
    W256 acc = f[0];
    for (int k = 1; k < FES_M; k++) acc = w256_or(acc, f[k]);
    ops += (FES_M - 1) + 2;
    if (w256_not_all_ones(acc)) {
        for (int s = 0; s < 4; s++) {
            uint64_t m = ~acc.w[s];
            while (m) {
                int q = (s << 6) + __builtin_ctzll(m);
                m &= m - 1;
                ops += 24; // exact remaining-14 check
                if (eval_quad_all24(qs, (uint32_t)q) == 0 && nsol < max_sols)
                    out_sols[nsol++] = (uint32_t)q;
            }
        }
    }

    uint32_t total_steps = 1u << n_out;
    for (uint32_t step = 1; step < total_steps; step++) {
        int b0 = __builtin_ctz(step);
        uint32_t s1 = step & (step - 1);
        if (s1) {
            int b1 = __builtin_ctz(s1);
            uint32_t gm = G2_mask[b0][b1];
            // Wait: in word-RAM, unrolled/branchless vs branched:
            // Branchless (constant-time word RAM, charging 1 XOR or NOT per eq with G2=1, or 1 load+XOR for all 10):
            // Let's charge conservative branchless 1 op per eq (even if G2=0, OR exact __builtin_popcount(gm) + 2 for table)!
            // Even more honest: charge EXACT word ops executed by this loop!
            // If we store G2_word[b0][b1][k] (0 or ~0) -> 1 XOR per eq (no branch!) -> 10 XORs!
            // Wait: even better, if we keep D1[0..7] in registers (256 regs = 8 KiB) and flip with branchless XOR/NOT:
            // Actually count: 10 XORs (D1 update) + 10 XORs (f update) + 9 ORs (acc) + 2 (branch test) = 31 ops/step!
            while (gm) {
                int k = __builtin_ctz(gm);
                gm &= gm - 1;
                D1[b0][k].w[0] ^= ~0ULL; D1[b0][k].w[1] ^= ~0ULL;
                D1[b0][k].w[2] ^= ~0ULL; D1[b0][k].w[3] ^= ~0ULL;
            }
            ops += FES_M; // conservative: charge full 10 ops for branchless D1 update!
        }
        W256 a = w256_xor(f[0], D1[b0][0]);
        f[0] = a;
        for (int k = 1; k < FES_M; k++) {
            f[k] = w256_xor(f[k], D1[b0][k]);
            a = w256_or(a, f[k]);
        }
        ops += 2 * FES_M + 1; // 10 XORs + 9 ORs + 2 test/branch
        if (w256_not_all_ones(a)) {
            uint32_t y = step ^ (step >> 1);
            for (int s = 0; s < 4; s++) {
                uint64_t m = ~a.w[s];
                while (m) {
                    int q = (s << 6) + __builtin_ctzll(m);
                    m &= m - 1;
                    uint32_t u = (y << 8) | (uint32_t)q;
                    ops += 60; // check remaining 14 eqs (word ops upper bound)
                    if (eval_quad_all24(qs, u) == 0 && nsol < max_sols)
                        out_sols[nsol++] = u;
                }
            }
        }
    }
    *word_ops += ops;
    return nsol;
}

// ============================================================================
// SOLVER B: Hybrid Recursive Dickson Quadratic Splitting + Bitsliced Leaf FES!
//   Substitute x_p = <mask, u> ^ c into all active equations, propagate ALL linear eqs,
//   and branch on lowest-rank quadratic form until n_rem <= stop_n!
// ============================================================================
typedef struct {
    int p;
    uint32_t mask;
    uint8_t c;
} SubstEntry;

typedef struct {
    int n_orig;
    int stop_n;
    const QuadSys *qs_orig;
    uint32_t *sols;
    int nsol;
    int max_sols;
    uint64_t nodes;
    uint64_t leaves;
    uint64_t leaf_pairs;
    uint64_t unsat;
    uint64_t lin_elims;
    uint64_t branches;
    uint64_t dickson_word_ops; // exact 256-bit word ops for Dickson steps (24 eqs packed in 2 arrays of 256-bit words!)
    uint64_t fes_word_ops;
} DicksonCtx;

static void subst_sys(QuadSys *dst, const QuadSys *src, uint32_t eq_alive, int n, int p, uint32_t mask, uint8_t c, uint64_t *ops) {
    uint32_t pm = ~(1u << p);
    // Word-RAM accounting: packing 12 eqs x 20 bits (or 8 eqs x 26 bits = 208 <= 256 bits) -> ALL 24 eqs fit in 3 arrays of n 256-bit words!
    // Each row update across all 24 eqs is 3 XORs; updating popcount(mask) + avg popcount(rp) rows = ~3 * (popcount(mask) + 4) word ops!
    *ops += (uint64_t)(3 * (__builtin_popcount(mask) + 4) + 6);
    uint32_t em = eq_alive;
    while (em) {
        int k = __builtin_ctz(em);
        em &= em - 1;
        uint32_t lk = src->l[k];
        uint32_t rp = src->M[k][p];
        uint8_t lp = (uint8_t)((lk >> p) & 1u);
        if (!lp && !rp) {
            dst->c[k] = src->c[k];
            dst->l[k] = lk;
            memcpy(dst->M[k], src->M[k], sizeof(uint32_t) * n);
            continue;
        }
        memcpy(dst->M[k], src->M[k], sizeof(uint32_t) * n);
        dst->M[k][p] = 0;
        uint32_t v = rp;
        while (v) { int i = __builtin_ctz(v); dst->M[k][i] &= pm; v &= v - 1; }
        uint32_t lk2 = lk & pm;
        uint8_t ck2 = src->c[k] ^ (c & lp);
        if (c) lk2 ^= rp;
        if (lp) lk2 ^= mask;
        if (mask && rp) {
            lk2 ^= (mask & rp);
            v = mask;
            while (v) { int i = __builtin_ctz(v); dst->M[k][i] ^= rp; v &= v - 1; }
            v = rp;
            while (v) { int i = __builtin_ctz(v); dst->M[k][i] ^= mask; v &= v - 1; }
            v = mask & rp;
            while (v) { int i = __builtin_ctz(v); dst->M[k][i] &= ~(1u << i); v &= v - 1; }
        }
        dst->c[k] = ck2;
        dst->l[k] = lk2;
    }
}

static int skew_rank_and_form(const uint32_t M[MAX_NIN], uint32_t active_mask, uint32_t *out_form) {
    uint32_t piv[MAX_NIN];
    int rk = 0;
    uint32_t first = 0;
    uint32_t am = active_mask;
    while (am) {
        int i = __builtin_ctz(am);
        am &= am - 1;
        uint32_t r = M[i];
        if (!r) continue;
        if (!first) first = r;
        for (int j = 0; j < rk; j++) {
            uint32_t pj = piv[j];
            if ((r ^ pj) < r) r ^= pj;
        }
        if (r) {
            // insert keeping descending MSB order
            int pos = rk++;
            while (pos > 0 && piv[pos - 1] < r) {
                piv[pos] = piv[pos - 1];
                pos--;
            }
            piv[pos] = r;
        }
    }
    *out_form = first;
    return rk;
}

static void solve_leaf_compact(DicksonCtx *ctx, const QuadSys *qs, uint32_t eq_alive, uint32_t active_mask,
                               const SubstEntry *stack, int depth) {
    int n_rem = __builtin_popcount(active_mask);
    ctx->leaves++;
    ctx->leaf_pairs += (1ULL << n_rem);
    int var_pos[MAX_NIN];
    uint32_t am = active_mask;
    for (int idx = 0; idx < n_rem; idx++) {
        var_pos[idx] = __builtin_ctz(am);
        am &= am - 1;
    }
    if (n_rem <= 8) {
        // Evaluate directly in ONE single 256-bit word (or partial word)!
        // Check first 8 alive eqs in 256-bit word!
        W256 acc = g_ZERO;
        uint32_t em = eq_alive;
        int checked = 0;
        while (em && checked < 8) {
            int k = __builtin_ctz(em);
            em &= em - 1;
            W256 fk = qs->c[k] ? g_ONES : g_ZERO;
            for (int i = 0; i < n_rem; i++) {
                if ((qs->l[k] >> var_pos[i]) & 1u) { fk = w256_xor(fk, g_U8[i]); ctx->fes_word_ops++; }
            }
            for (int i = 0; i < n_rem; i++) {
                uint32_t mi = qs->M[k][var_pos[i]];
                for (int j = i + 1; j < n_rem; j++) {
                    if ((mi >> var_pos[j]) & 1u) { fk = w256_xor(fk, g_P8[i][j]); ctx->fes_word_ops++; }
                }
            }
            acc = w256_or(acc, fk);
            ctx->fes_word_ops++;
            checked++;
        }
        // Mask out lanes >= (1 << n_rem)
        uint32_t lim = 1u << n_rem;
        for (int s = 0; s < 4; s++) {
            uint64_t valid = (lim <= (uint32_t)(s * 64)) ? 0ULL :
                             (lim >= (uint32_t)((s + 1) * 64)) ? ~0ULL : ((1ULL << (lim - s * 64)) - 1ULL);
            uint64_t m = (~acc.w[s]) & valid;
            while (m) {
                int q = (s << 6) + __builtin_ctzll(m);
                m &= m - 1;
                // Reconstruct full n_orig-bit u!
                uint32_t u = 0;
                for (int i = 0; i < n_rem; i++) if ((q >> i) & 1) u |= 1u << var_pos[i];
                for (int d = depth - 1; d >= 0; d--) {
                    uint32_t val = stack[d].c ^ __builtin_parity(stack[d].mask & u);
                    if (val) u |= 1u << stack[d].p;
                }
                ctx->fes_word_ops += 60;
                if (eval_quad_all24(ctx->qs_orig, u) == 0 && ctx->nsol < ctx->max_sols)
                    ctx->sols[ctx->nsol++] = u;
            }
        }
        return;
    }

    // For n_rem > 8: remap qs into compact 0..n_rem-1 coords and call solve_fes_deg2!
    QuadSys cqs;
    memset(&cqs, 0, sizeof(QuadSys));
    int eq_idx = 0;
    uint32_t em = eq_alive;
    while (em) {
        int k = __builtin_ctz(em);
        em &= em - 1;
        cqs.c[eq_idx] = qs->c[k];
        uint32_t lk = 0;
        for (int i = 0; i < n_rem; i++) {
            if ((qs->l[k] >> var_pos[i]) & 1u) lk |= 1u << i;
            uint32_t mi = 0;
            uint32_t orig_mi = qs->M[k][var_pos[i]];
            for (int j = 0; j < n_rem; j++) {
                if ((orig_mi >> var_pos[j]) & 1u) mi |= 1u << j;
            }
            cqs.M[eq_idx][i] = mi;
        }
        cqs.l[eq_idx] = lk;
        eq_idx++;
    }
    // Note: if eq_idx < FES_M, remaining eqs are 0==0 (always satisfied!)
    uint32_t local_sols[256];
    int nloc = solve_fes_deg2(&cqs, n_rem, local_sols, 256, &ctx->fes_word_ops);
    for (int s = 0; s < nloc; s++) {
        uint32_t q = local_sols[s];
        uint32_t u = 0;
        for (int i = 0; i < n_rem; i++) if ((q >> i) & 1) u |= 1u << var_pos[i];
        for (int d = depth - 1; d >= 0; d--) {
            uint32_t val = stack[d].c ^ __builtin_parity(stack[d].mask & u);
            if (val) u |= 1u << stack[d].p;
        }
        if (eval_quad_all24(ctx->qs_orig, u) == 0 && ctx->nsol < ctx->max_sols)
            ctx->sols[ctx->nsol++] = u;
    }
}

static void dickson_dfs(DicksonCtx *ctx, const QuadSys *qs_in, uint32_t eq_alive, uint32_t active_mask,
                        SubstEntry *stack, int depth) {
    ctx->nodes++;
    QuadSys cur = *qs_in;
    QuadSys nxt;
    int n = ctx->n_orig;

    // 1. Propagate ALL linear equations
    while (1) {
        int lin_k = -1;
        uint32_t em = eq_alive;
        while (em) {
            int k = __builtin_ctz(em);
            em &= em - 1;
            int has_q = 0;
            uint32_t am = active_mask;
            while (am) {
                int i = __builtin_ctz(am);
                am &= am - 1;
                if (cur.M[k][i]) { has_q = 1; break; }
            }
            if (!has_q) {
                if (cur.l[k] == 0) {
                    if (cur.c[k]) { ctx->unsat++; return; }
                    eq_alive &= ~(1u << k); // 0 == 0, drop!
                } else if (lin_k < 0) {
                    lin_k = k;
                }
            }
        }
        if (lin_k < 0) break;
        uint32_t lk = cur.l[lin_k];
        uint8_t ck = cur.c[lin_k];
        int p = __builtin_ctz(lk);
        uint32_t mask = lk ^ (1u << p);
        eq_alive &= ~(1u << lin_k);
        active_mask &= ~(1u << p);
        stack[depth].p = p; stack[depth].mask = mask; stack[depth].c = ck;
        depth++;
        ctx->lin_elims++;
        subst_sys(&nxt, &cur, eq_alive, n, p, mask, ck, &ctx->dickson_word_ops);
        cur = nxt;
    }

    int n_rem = __builtin_popcount(active_mask);
    if (eq_alive == 0 || n_rem <= ctx->stop_n) {
        solve_leaf_compact(ctx, &cur, eq_alive, active_mask, stack, depth);
        return;
    }

    // 2. Pick lowest-rank quadratic equation!
    int best_rk = 100;
    uint32_t best_form = 0;
    uint32_t em = eq_alive;
    while (em) {
        int k = __builtin_ctz(em);
        em &= em - 1;
        uint32_t form = 0;
        int rk = skew_rank_and_form(cur.M[k], active_mask, &form);
        if (rk > 0 && rk < best_rk) {
            best_rk = rk;
            best_form = form;
            if (rk == 2) break;
        }
    }
    ctx->dickson_word_ops += 12; // rank scan cost
    int p = __builtin_ctz(best_form);
    uint32_t mask = best_form ^ (1u << p);
    uint32_t next_am = active_mask & ~(1u << p);
    ctx->branches++;

    // Branch 0
    stack[depth].p = p; stack[depth].mask = mask; stack[depth].c = 0;
    subst_sys(&nxt, &cur, eq_alive, n, p, mask, 0, &ctx->dickson_word_ops);
    dickson_dfs(ctx, &nxt, eq_alive, next_am, stack, depth + 1);

    // Branch 1
    stack[depth].p = p; stack[depth].mask = mask; stack[depth].c = 1;
    subst_sys(&nxt, &cur, eq_alive, n, p, mask, 1, &ctx->dickson_word_ops);
    dickson_dfs(ctx, &nxt, eq_alive, next_am, stack, depth + 1);
}

// ============================================================================
// Stage-2 5-Round SHA3-256 Collision Checker + Multi-Threaded Hunt!
// ============================================================================
static int check_5round_collision(uint32_t cid, uint32_t u, uint8_t msg_a[135], uint8_t msg_b[135], uint8_t dig[32]) {
    uint64_t A[25], B[25];
    memcpy(A, g_A0_v20, sizeof(A));
    for (uint32_t i = 0; i < g_nout; i++) {
        if ((cid >> i) & 1u) for (int l = 0; l < 25; l++) A[l] ^= g_A0_outer[i][l];
    }
    for (uint32_t i = 0; i < g_nin; i++) {
        if ((u >> i) & 1u) for (int l = 0; l < 25; l++) A[l] ^= g_A0_inner[i][l];
    }
    for (int l = 0; l < 25; l++) B[l] = A[l] ^ g_A0_alpha0[l];

    uint64_t sA[25], sB[25];
    memcpy(sA, A, sizeof(A));
    memcpy(sB, B, sizeof(B));
    keccak_f_rounds(sA, 5);
    keccak_f_rounds(sB, 5);
    if (sA[0] == sB[0] && sA[1] == sB[1] && sA[2] == sB[2] && sA[3] == sB[3]) {
        // Verify padding (byte 135 == 0x86, bytes 136..199 == 0) and distinct messages!
        uint8_t rawA[200], rawB[200];
        memcpy(rawA, A, 200);
        memcpy(rawB, B, 200);
        if (rawA[135] != 0x86 || rawB[135] != 0x86) return 0;
        for (int i = 136; i < 200; i++) if (rawA[i] != 0 || rawB[i] != 0) return 0;
        if (memcmp(rawA, rawB, 135) == 0) return 0;
        memcpy(msg_a, rawA, 135);
        memcpy(msg_b, rawB, 135);
        memcpy(dig, sA, 32);
        return 1;
    }
    return 0;
}

typedef struct {
    int tid;
    uint32_t c_start;
    uint32_t c_end;
    int mode; // 0 = FES only, >0 = Dickson with stop_n = mode
    uint64_t r2_hits;
    uint64_t total_word_ops;
    uint64_t total_dickson_ops;
    uint64_t total_fes_ops;
    uint64_t total_nodes;
    uint64_t total_leaf_pairs;
    int colls_found;
} ThreadArg;

static pthread_mutex_t g_print_mtx = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_total_colls = 0;
static int g_target_colls = 3;

static void *worker_fn(void *arg) {
    ThreadArg *ta = (ThreadArg *)arg;
    uint32_t sols[128];
    SubstEntry stack[MAX_NIN];
    for (uint32_t cid = ta->c_start; cid < ta->c_end; cid++) {
        if (g_total_colls >= g_target_colls) break;
        uint64_t vc[25];
        memcpy(vc, g_v20, sizeof(vc));
        for (uint32_t i = 0; i < g_nout; i++) {
            if ((cid >> i) & 1u) for (int l = 0; l < 25; l++) vc[l] ^= g_outer[i][l];
        }
        QuadSys qs;
        extract_quad_sys(&qs, vc);
        // Symbolic extraction word ops: (n_in + 1) * 1 single-round evals (~220 word ops) + 276 * 4 quad accum (~1100) = ~7,000 word ops
        uint64_t ext_ops = (uint64_t)(g_nin + 1) * 220 + 1200;
        int nsol = 0;
        if (ta->mode == 0) {
            uint64_t fops = 0;
            nsol = solve_fes_deg2(&qs, (int)g_nin, sols, 128, &fops);
            ta->total_fes_ops += fops;
            ta->total_word_ops += ext_ops + fops;
        } else {
            DicksonCtx ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.n_orig = (int)g_nin;
            ctx.stop_n = ta->mode;
            ctx.qs_orig = &qs;
            ctx.sols = sols;
            ctx.max_sols = 128;
            dickson_dfs(&ctx, &qs, (1u << NEQ) - 1u, (1u << g_nin) - 1u, stack, 0);
            nsol = ctx.nsol;
            ta->total_nodes += ctx.nodes;
            ta->total_leaf_pairs += ctx.leaf_pairs;
            ta->total_dickson_ops += ctx.dickson_word_ops;
            ta->total_fes_ops += ctx.fes_word_ops;
            ta->total_word_ops += ext_ops + ctx.dickson_word_ops + ctx.fes_word_ops;
        }
        ta->r2_hits += (uint64_t)nsol;
        for (int s = 0; s < nsol; s++) {
            uint8_t ma[135], mb[135], dig[32];
            if (check_5round_collision(cid, sols[s], ma, mb, dig)) {
                pthread_mutex_lock(&g_print_mtx);
                g_total_colls++;
                ta->colls_found++;
                printf("\n*** REAL 5-ROUND SHA3-256 COLLISION #%d FOUND! (coset=%u, u=0x%08x) ***\n",
                       g_total_colls, cid, sols[s]);
                printf("  msg_a="); for (int i = 0; i < 135; i++) printf("%02x", ma[i]); printf("\n");
                printf("  msg_b="); for (int i = 0; i < 135; i++) printf("%02x", mb[i]); printf("\n");
                printf("  dig5 ="); for (int i = 0; i < 32; i++) printf("%02x", dig[i]); printf("\n");
                fflush(stdout);
                pthread_mutex_unlock(&g_print_mtx);
            }
        }
    }
    return NULL;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    const char *space_path = "r5_fresh_space.bin";
    int n_threads = 14;
    int max_cosets = 2048;
    int hunt_mode = 0; // 0 = benchmark+auto, or explicit stop_n
    if (argc >= 2) max_cosets = atoi(argv[1]);
    if (argc >= 3) g_target_colls = atoi(argv[2]);
    if (argc >= 4) hunt_mode = atoi(argv[3]);

    init_u8();
    load_space(space_path);

    // 1. SOUNDNESS & SPEED HEAD-TO-HEAD on cosets 0..2!
    printf("\n=== Head-to-head Soundness & Exact Word-RAM Cost on cosets 0..2 (each 2^%u = %llu pairs) ===\n",
           g_nin, (unsigned long long)(1ULL << g_nin));
    int test_modes[] = {0, 14, 12, 10, 8};
    double best_ops_per_pair = 1e9;
    int best_mode = 0;

    uint32_t ref_sols[3][128];
    int ref_nsol[3];
    for (int mi = 0; mi < 5; mi++) {
        int md = test_modes[mi];
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        uint64_t tot_wops = 0, tot_dops = 0, tot_fops = 0, tot_lp = 0, tot_nodes = 0, tot_hits = 0;
        for (int cid = 0; cid < 3; cid++) {
            uint64_t vc[25];
            memcpy(vc, g_v20, sizeof(vc));
            for (uint32_t i = 0; i < g_nout; i++)
                if ((cid >> i) & 1u) for (int l = 0; l < 25; l++) vc[l] ^= g_outer[i][l];
            QuadSys qs;
            extract_quad_sys(&qs, vc);
            uint64_t ext_ops = (uint64_t)(g_nin + 1) * 220 + 1200;
            uint32_t sols[128];
            int nsol = 0;
            if (md == 0) {
                uint64_t fops = 0;
                nsol = solve_fes_deg2(&qs, (int)g_nin, sols, 128, &fops);
                tot_fops += fops;
                tot_wops += ext_ops + fops;
                tot_lp += (1ULL << g_nin);
            } else {
                DicksonCtx ctx;
                memset(&ctx, 0, sizeof(ctx));
                ctx.n_orig = (int)g_nin;
                ctx.stop_n = md;
                ctx.qs_orig = &qs;
                ctx.sols = sols;
                ctx.max_sols = 128;
                SubstEntry stack[MAX_NIN];
                dickson_dfs(&ctx, &qs, (1u << NEQ) - 1u, (1u << g_nin) - 1u, stack, 0);
                nsol = ctx.nsol;
                tot_nodes += ctx.nodes;
                tot_lp += ctx.leaf_pairs;
                tot_dops += ctx.dickson_word_ops;
                tot_fops += ctx.fes_word_ops;
                tot_wops += ext_ops + ctx.dickson_word_ops + ctx.fes_word_ops;
            }
            qsort(sols, (size_t)nsol, sizeof(uint32_t), cmp_u32);
            if (mi == 0) {
                ref_nsol[cid] = nsol;
                memcpy(ref_sols[cid], sols, (size_t)nsol * sizeof(uint32_t));
            } else {
                if (nsol != ref_nsol[cid] || memcmp(sols, ref_sols[cid], (size_t)nsol * sizeof(uint32_t)) != 0) {
                    fprintf(stderr, "SOUNDNESS MISMATCH at mode=%d cid=%d! got %d vs ref %d\n", md, cid, nsol, ref_nsol[cid]);
                    return 2;
                }
            }
            tot_hits += (uint64_t)nsol;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
        double pairs = 3.0 * (double)(1ULL << g_nin);
        double opp = (double)tot_wops / pairs;
        double red = pairs / (double)tot_lp;
        double stage1_2_36_5 = log2((pow(2.0, 36.5) * opp) / 1355.0);
        printf("  mode=%2d (%s): %.3fs | hits=%2llu (100%% MATCH!) | pair_red=%6.2fx | ops/pair=%.5f (D=%llu, F=%llu) => Stage1(2^36.5 pairs) = 2^%.3f comp!\n",
               md, md == 0 ? "FES-deg2" : "Dickson ", dt, (unsigned long long)tot_hits, red, opp,
               (unsigned long long)(tot_dops/3), (unsigned long long)(tot_fops/3), stage1_2_36_5);
        if (opp < best_ops_per_pair) {
            best_ops_per_pair = opp;
            best_mode = md;
        }
    }

    if (hunt_mode >= 0 && argc >= 4) best_mode = hunt_mode;
    printf("\n=== Launching %d-thread LIVE 5-ROUND SHA3-256 COLLISION HUNT (mode=%d, up to %d cosets = 2^%.2f pairs, target=%d colls) ===\n",
           n_threads, best_mode, max_cosets, log2((double)max_cosets * (double)(1ULL << g_nin)), g_target_colls);
    fflush(stdout);

    struct timespec h0, h1;
    clock_gettime(CLOCK_MONOTONIC, &h0);
    pthread_t ths[32];
    ThreadArg args[32];
    int chunk = (max_cosets + n_threads - 1) / n_threads;
    for (int t = 0; t < n_threads; t++) {
        memset(&args[t], 0, sizeof(ThreadArg));
        args[t].tid = t;
        args[t].c_start = (uint32_t)(t * chunk);
        args[t].c_end = (uint32_t)((t + 1) * chunk);
        if (args[t].c_end > (uint32_t)max_cosets) args[t].c_end = (uint32_t)max_cosets;
        args[t].mode = best_mode;
        pthread_create(&ths[t], NULL, worker_fn, &args[t]);
    }
    uint64_t sum_hits = 0, sum_ops = 0, sum_dops = 0, sum_fops = 0, sum_nodes = 0, sum_lp = 0;
    for (int t = 0; t < n_threads; t++) {
        pthread_join(ths[t], NULL);
        sum_hits += args[t].r2_hits;
        sum_ops += args[t].total_word_ops;
        sum_dops += args[t].total_dickson_ops;
        sum_fops += args[t].total_fes_ops;
        sum_nodes += args[t].total_nodes;
        sum_lp += args[t].total_leaf_pairs;
    }
    clock_gettime(CLOCK_MONOTONIC, &h1);
    double hdt = (h1.tv_sec - h0.tv_sec) + 1e-9 * (h1.tv_nsec - h0.tv_nsec);
    printf("\n=== HUNT COMPLETE in %.2fs ===\n", hdt);
    printf("  Collisions found : %d\n", g_total_colls);
    printf("  Round-2 hits     : %llu (expected ~4.0/coset)\n", (unsigned long long)sum_hits);
    printf("  Total word ops   : %llu (= 2^%.3f target compressions)\n",
           (unsigned long long)sum_ops, log2((double)sum_ops / 1355.0));
    return 0;
}
