# hash-collision-solvers

Standalone, zero-bloat C99 / C++20 algebraic and differential collision solvers for **SHA3-256 (5-round & 6-round FIPS-202)** and **Poseidon-Orchard (255-bit Pallas)** — kept separate from [`0xplemonade/shaman`](https://github.com/0xplemonade/shaman) (our SAT/IPASIR-UP & GPU differential cryptanalysis toolkit) and [`0xplemonade/hash-collision-frontier`](https://github.com/0xplemonade/hash-collision-frontier) (our merged Lean 4 proof fork).

---

## Components

| Directory | Target | Technique & Key Highlights |
|---|---|---|
| [`sha3-256-r5/`](sha3-256-r5/) | **5-Round FIPS-202 SHA3-256** | Multi-threaded C11 **Dickson canonicalization** solver (`r5_dickson_smash.c`) + bundled subspace table (`r5_fresh_space.bin`) + 2 verified full 256-bit concrete collisions (`r5_collisions_verified.json`, found in `5.58 s` across `137.4B` pairs on 14 cores) + independent verifier (`verify_r5_witnesses.py`). |
| [`sha3-256-r6/`](sha3-256-r6/) | **6-Round FIPS-202 SHA3-256** | Single-file **freestanding C99 engine** (`sha3_r6_v16_final.c`): `GOD8_pas40 + EQ18B -> 4cp_A4` differential trail (`w1 = 141`, `pas = 40`, exact polar-rank-0 `eq#8` + `eq#18B` linear folding into R1), zero `mul`/`div`/`FP`/`SIMD` across 100% of freestanding `.text`, `< 1 MiB` static Linux ELF (`-nostdlib -static -mgeneral-regs-only`), full L=1 VOW controller (`U = 77,824` zero-eviction linear-probe DP table, `J = 64` checkpoints), built-in `--full-check` and `--demo-prefix 8` live end-to-end demo collision. |
| [`poseidon-orchard/`](poseidon-orchard/) | **255-Bit Pallas Poseidon-Orchard** | 14-core OpenMP C++20 concrete collision finder (`pallas_collide.cpp`, `pallas_constants.hpp`): exact 255-bit Pallas Montgomery arithmetic (verified 11/11 against `halo2_poseidon 0.2.0`), 2-round algebraic bypass $L^{(j_{\text{fix}})}(T)$ (degree $5^{R_P+6}$), native radix-2 Pallas NTT interpolation, preconditioned cyclic-wraparound Barrett modular squaring for $T^p \bmod g(T)$, subquadratic Half-GCD, and Cantor–Zassenhaus root extraction + verified full 255-bit collisions (`R_P = 0` / 8 total rounds and `R_P = 1` / 9 total rounds) + Python SAT/algebraic encoders (`sat/`). |

---

## Quick Start & Live Verification

```bash
# 1. Verify 5-round SHA3-256 reference & concrete full 256-bit collisions:
make -C sha3-256-r5 verify

# 2. Build & run 6-round SHA3-256 self-check + live 8-bit prefix VOW demo collision:
make -C sha3-256-r6 test
# Optional: compile <= 1 MiB freestanding zero-libc static Linux ELF:
make -C sha3-256-r6 freestanding

# 3. Build Poseidon-Orchard C++20 OpenMP solver & verify 11/11 official vectors + R_P=0 & R_P=1 concrete collisions:
make -C poseidon-orchard verify
```

---

## Related Repositories

- **[`0xplemonade/shaman`](https://github.com/0xplemonade/shaman)** — Exact 4-bit pair-domain ARX SAT toolkit (`shaman`, `blake3_shaman`, `blake3_diff_opt`, `keccak_shaman`, `keccak_intdiff_shaman`, `shamagic`, `shamagic-rs`, `trail-rs`, and CUDA `gpu/` propagator & schedule blaster).
- **[`0xplemonade/hash-trail-atlas`](https://github.com/0xplemonade/hash-trail-atlas)** — Verified atlas of 158 SHA-256 differential schedule champions (`R=16..39`, `R=41..64`), R=28/29/38/39 signed characteristics, and BLAKE3 R=1..3 trails & witnesses.
- **[`0xplemonade/sha2-double-claw`](https://github.com/0xplemonade/sha2-double-claw)** — Machine-checked Lean 4 formalization (`0 sorry`) & FIPS-180-4 verifier of the SHA-2 Double-Claw lift.
- **[`0xplemonade/hash-collision-frontier`](https://github.com/0xplemonade/hash-collision-frontier)** — Our merged Lean 4 proof fork (`17` zero-`sorry` modules including `Chi5DerivativeLinearization.lean` and `PoseidonOrchardBarriers.lean`).
- **[`0xplemonade/poseidon-orchard-claw-barriers`](https://github.com/0xplemonade/poseidon-orchard-claw-barriers)** — Lean 4 claw impossibility proofs and empirical X-ray on Zcash Orchard Poseidon.

---

## Authorship & AI Collaboration

I am a software engineer, not a mathematician — most of the mathematical derivations, algebraic reductions, encodings, and solver code in this repository were developed in collaboration with AI models (**Gemini Neon**, **ChatGPT Sol / Astra**, and **Claude Opus / Fable**). Every concrete collision and reference vector here is independently verified by code, and companion theoretical claims are machine-checked in Lean 4 (`0 sorry`).

---

## Citing & Giving Credit

If you find these solvers useful or enjoy this work, **please consider starring this repo and [`0xplemonade/shaman`](https://github.com/0xplemonade/shaman)** ⭐!

If any solver, trail, or witness from this repository helps your research, **please mention `0xplemonade/hash-collision-solvers` and `0xplemonade/shaman` in your report, write-up, or paper** (see [`CITATION.cff`](CITATION.cff)).

Released under the [MIT License](LICENSE).
