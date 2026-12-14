#!/usr/bin/env python3
"""Independent verifier for concrete 255-bit Pallas Poseidon-Orchard collision witnesses."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAT_DIR = HERE / "sat"
if str(SAT_DIR) not in sys.path:
    sys.path.insert(0, str(SAT_DIR))

import poseidon_spec as ps

P = ps.PALLAS_P


def main() -> int:
    # 1. Verify official Orchard Pallas test vectors (11/11)
    vecs = json.loads((SAT_DIR / "orchard-upstream-vectors.json").read_text())
    for idx, row in enumerate(vecs["hash"]):
        a = int.from_bytes(bytes.fromhex(row[0]), "little")
        b = int.from_bytes(bytes.fromhex(row[1]), "little")
        exp = int.from_bytes(bytes.fromhex(row[2]), "little")
        got = ps.hash_two(a, b, rounds=56, bits=255)
        assert got == exp, f"Official Orchard vector #{idx} mismatch"
    print(f"[PASS] Official Orchard Pallas Poseidon test vectors ({len(vecs['hash'])}/{len(vecs['hash'])}) matched bit-for-bit!")

    # 2. Independently verify concrete collisions in verified_collisions.json
    data = json.loads((HERE / "verified_collisions.json").read_text())
    cols = data["verified_collisions"]
    assert cols, "No collisions in verified_collisions.json"
    for c in cols:
        R = int(c["partial_rounds"])
        nk1 = int(c["input_1"]["nk_hex"], 16)
        rho1 = int(c["input_1"]["rho_hex"], 16)
        nk2 = int(c["input_2"]["nk_hex"], 16)
        rho2 = int(c["input_2"]["rho_hex"], 16)
        exp = int(c["digest_int_hex"], 16)
        assert 0 <= nk1 < P and 0 <= rho1 < P and 0 <= nk2 < P and 0 <= rho2 < P
        assert (nk1, rho1) != (nk2, rho2), "Trivial self-collision!"
        h1 = ps.hash_two(nk1, rho1, rounds=R, bits=255)
        h2 = ps.hash_two(nk2, rho2, rounds=R, bits=255)
        assert h1 == h2 == exp, f"Digest mismatch at R_P={R}!"
        print(f"[PASS] Poseidon-Orchard R_P={R} ({R+8} total rounds, deg={c['degree']}) full 255-bit collision verified: {hex(h1)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
