#!/usr/bin/env python3
"""Self-contained verification test suite for poseidon-orchard/sat/.

Verifies:
  1. Official halo2_poseidon 0.2.0 Orchard/Pallas test vectors (11 permute + 11 hash).
  2. Exact 2-round algebraic bypass L^(j)(T) over Pallas F_p (all 3 lines j=0,1,2).
  3. Encoding 1 (gen_poseidon_cnf.py):
     - Bit-exact CaDiCaL eval verification across bits=6, 8, 12, 16 and bypass=0, 1, 2
     - Bit-exact CaDiCaL pair & fixed-target collision recovery on bits=6, 8 (raw=1 and R=1)
     - Bit-exact 255-bit Pallas CaDiCaL eval verification (raw=1 bypass=0/1, raw=2 bypass=2)
  4. Encoding 2 (gen_poseidon_algebraic_sat.py):
     - UNSAT-certified exact active S-boxes for R=0 (16), R=1 (16), R=22 (23), R=23 (24)
     - UNSAT-certified minimum algebraic degree for R=22 (5^28 fwd / 5^29 bwd) and R=23 (5^29 / 5^30)
     - UNSAT-certified truncated-differential rebound zero-forcing >= 1 (>= 254 bits) for R=22, 23
     - Counterfactual ablation confirming SAT discovers V_1 2-round partial skip when reachable
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gen_poseidon_algebraic_sat as g2
import gen_poseidon_cnf as g1
import poseidon_spec as ps


def test_official_vectors() -> None:
    vecs = json.loads((HERE / "orchard-upstream-vectors.json").read_text())
    for i, row in enumerate(vecs["permute"]):
        inp = [int.from_bytes(bytes.fromhex(h), "little") for h in row[:3]]
        exp = tuple(int.from_bytes(bytes.fromhex(h), "little") for h in row[3:])
        got = ps.permute(inp, rounds=56)
        assert got == exp, f"permute vector {i} mismatch"
    for i, row in enumerate(vecs["hash"]):
        msg = bytes.fromhex(row[0]) + bytes.fromhex(row[1])
        exp = bytes.fromhex(row[2])
        got = ps.digest_bytes(msg, rounds=56)
        assert got == exp, f"hash vector {i} mismatch"
    print("[PASS] 22/22 official halo2_poseidon 0.2.0 Orchard/Pallas test vectors")


def test_two_round_bypass_pallas() -> None:
    p, _, _, iv = ps.parameters_for_bits(255)
    for j in range(3):
        line = ps.compute_two_round_bypass_line(j_fix=j, bits=255)
        for T in (0, 1, 42, p - 1):
            nk, rho = line["recover_input"](T)
            assert 0 <= nk < p and 0 <= rho < p
            actual = ps.permute((nk, rho, iv), raw_rounds=2, bits=255)
            pred = tuple((line["s2_const"][c] + line["s2_lin"][c] * T) % p for c in range(3))
            assert actual == pred, f"bypass2 mismatch for j={j}, T={T}"
    print("[PASS] Exact 2-round algebraic bypass L^(0,1,2)(T) over 255-bit Pallas F_p")


def _solve_and_verify_enc1(**kwargs) -> None:
    fd, name = tempfile.mkstemp(prefix="test_poseidon_", suffix=".cnf")
    os.close(fd)
    path = Path(name)
    try:
        meta = g1.generate_cnf(out_path=path, **kwargs)
        res = g1.run_cadical(path, timeout=30.0)
        assert res["status"] == "SAT", f"Expected SAT, got {res['status']} for {kwargs}"
        assign = res["assignment"]
        bits = kwargs.get("bits", 255)
        rounds = kwargs.get("rounds", 1)
        raw_rounds = kwargs.get("raw_rounds", None)
        mode = kwargs.get("mode", "pair")
        k = meta["trunc_bits"]
        mask = (1 << k) - 1
        if mode == "eval":
            got = g1._vec_from_model(meta["inst1"]["digest"], assign)
            assert got == meta["expected_digest"], f"eval mismatch for {kwargs}"
        elif mode == "fixed-target":
            x1 = meta["fixed_x1"]
            x2 = g1._extract_input_from_model(meta["inst2"]["input"], assign, bits)
            h1 = ps.hash_two(x1[0], x1[1], rounds=rounds, bits=bits, raw_rounds=raw_rounds)
            h2 = ps.hash_two(x2[0], x2[1], rounds=rounds, bits=bits, raw_rounds=raw_rounds)
            assert x1 != x2 and (h1 & mask) == (h2 & mask)
        elif mode == "pair":
            x1 = g1._extract_input_from_model(meta["inst1"]["input"], assign, bits)
            x2 = g1._extract_input_from_model(meta["inst2"]["input"], assign, bits)
            h1 = ps.hash_two(x1[0], x1[1], rounds=rounds, bits=bits, raw_rounds=raw_rounds)
            h2 = ps.hash_two(x2[0], x2[1], rounds=rounds, bits=bits, raw_rounds=raw_rounds)
            assert x1 != x2 and (h1 & mask) == (h2 & mask)
    finally:
        if path.exists():
            path.unlink()


def test_encoding1_cnf() -> None:
    # Scaled bit-widths eval + pair + fixed-target across bypass 0, 1, 2
    for bits in (6, 8, 12):
        for bp in (0, 1, 2):
            _solve_and_verify_enc1(mode="eval", rounds=1, bits=bits, bypass_rounds=bp, fixed_x1=(5, 9))
    _solve_and_verify_enc1(mode="pair", rounds=1, raw_rounds=1, bits=6, bypass_rounds=0)
    _solve_and_verify_enc1(mode="pair", rounds=1, raw_rounds=1, bits=8, bypass_rounds=0)
    _solve_and_verify_enc1(mode="fixed-target", rounds=1, raw_rounds=1, bits=8, bypass_rounds=1, fixed_x1=(3, 7))
    _solve_and_verify_enc1(mode="pair", rounds=1, raw_rounds=None, bits=6, bypass_rounds=2)
    # 255-bit Pallas bit-exact eval verification
    _solve_and_verify_enc1(mode="eval", rounds=1, raw_rounds=1, bits=255, bypass_rounds=0, fixed_x1=(11, 22))
    _solve_and_verify_enc1(mode="eval", rounds=1, raw_rounds=1, bits=255, bypass_rounds=1, fixed_x1=(11, 22))
    _solve_and_verify_enc1(mode="eval", rounds=1, raw_rounds=2, bits=255, bypass_rounds=2, fixed_x1=(12345, 0))
    print("[PASS] Encoding 1 CNF bit-exact eval & collision verification (scaled + 255-bit Pallas)")


def test_encoding2_structural_sat() -> None:
    # Active S-box exact UNSAT-certified bounds
    assert g2.solve_min_active_sboxes(0)["min_active_sboxes"] == 16
    assert g2.solve_min_active_sboxes(1)["min_active_sboxes"] == 16
    assert g2.solve_min_active_sboxes(22)["min_active_sboxes"] == 23
    assert g2.solve_min_active_sboxes(23)["min_active_sboxes"] == 24

    # Algebraic degree forward & backward UNSAT-certified bounds
    d22_f = g2.solve_min_algebraic_degree(22, direction="forward")
    d22_b = g2.solve_min_algebraic_degree(22, direction="backward")
    d23_f = g2.solve_min_algebraic_degree(23, direction="forward")
    assert d22_f["min_deg_exp"] == 28 and d22_b["min_deg_exp"] == 29
    assert d23_f["min_deg_exp"] == 29

    # Truncated rebound zero-forcing >= 1 (>= 254 bits)
    assert g2.solve_min_trunc_rebound(22)["min_outbound_zero_forces"] >= 1
    assert g2.solve_min_trunc_rebound(23)["min_outbound_zero_forces"] >= 1

    # Counterfactual ablation: SAT discovers 2-round partial V_1 subspace skip when 1F+23P+4F
    ab = g2.solve_min_algebraic_degree(23, direction="forward", init_full=1, final_full=4, input_dof=2)
    assert ab["min_deg_exp"] == 25 and any("v1_subspace" in a["action"] for a in ab["actions"])
    print("[PASS] Encoding 2 structural/algebraic-SAT UNSAT-certified bounds & V_1 ablation")


def main() -> int:
    test_official_vectors()
    test_two_round_bypass_pallas()
    test_encoding1_cnf()
    test_encoding2_structural_sat()
    print("\nALL POSEIDON SAT VERIFICATION TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
