#!/usr/bin/env python3
"""Independently verify concrete 5-round SHA3-256 collisions in r5_collisions_verified.json."""
import json
from pathlib import Path
import keccak_ref as k

data = json.loads((Path(__file__).resolve().parent / "r5_collisions_verified.json").read_text())
cols = data["collisions"]
assert len(cols) >= 2
for i, c in enumerate(cols):
    m1 = bytes.fromhex(c["msg1_hex"])
    m2 = bytes.fromhex(c["msg2_hex"])
    assert m1 != m2, f"Identical messages in collision {i}"
    h1 = k.sha3_256_prefix(m1, 5).hex()
    h2 = k.sha3_256_prefix(m2, 5).hex()
    assert h1 == h2 == c["sha3_256_r5_digest_hex"], f"Digest mismatch in collision {i}"
    print(f"[PASS] SHA3-256 R=5 concrete full 256-bit collision #{i+1} verified: {h1}")
