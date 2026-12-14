# Contributing to `hash-collision-solvers`

Contributions (faster algebraic/NTT/Dickson/VOW collision kernels, new reduced-round targets, independent verifiers, and bug fixes) are very welcome!

## Guidelines

1. **Every solver PR must compile cleanly and pass live self-verification:**
   - `make -C sha3-256-r5 verify`
   - `make -C sha3-256-r6 test`
   - `make -C poseidon-orchard verify`
2. **Every concrete collision witness must be independently replayed** against an official reference implementation (FIPS-202 / `halo2_poseidon`).
3. **Keep SAT/IPASIR-UP & GPU trail tools in [`0xplemonade/shaman`](https://github.com/0xplemonade/shaman)** and **Lean 4 proofs (`0 sorry`) in [`0xplemonade/hash-collision-frontier`](https://github.com/0xplemonade/hash-collision-frontier)**.
4. Contributions are released under the [MIT License](LICENSE). Please cite `0xplemonade/hash-collision-solvers` and `0xplemonade/shaman` if any component helps produce a published result.
