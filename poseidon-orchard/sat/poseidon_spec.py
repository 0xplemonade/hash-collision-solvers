"""Official Orchard P128Pow5T3 (Pallas) specification, reference permutation,
and HashSmash orchard-field-ram-v2 / hashsmash-orchard-tm-v1 cost accounting.

Constants are loaded from the pinned copy of `orchard-pallas-constants.json`
(halo2_poseidon 0.2.0 ConstantLength<2>, SHA-256 ab79bd05...).
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent

# Exact Pallas base field prime: p = 2^254 + delta, bit_length = 255
PALLAS_P = 0x40000000000000000000000000000000224698FC094CF91B992D30ED00000001
PALLAS_DELTA = PALLAS_P - (1 << 254)
PALLAS_INV5 = (4 * (PALLAS_P - 1) + 1) // 5  # 5^{-1} mod (p - 1)
ORCHARD_CAPACITY_IV = 1 << 65  # ConstantLength<2> domain tag

# Scaled pseudo-Mersenne primes p = 2^(w-1) + delta with gcd(5, p-1) = 1
# for bit-width scaling experiments. w=255 is exact Pallas.
SCALED_PRIMES: Dict[int, int] = {
    6: (1 << 5) + 5,       # 37,  36 % 5 = 1
    8: (1 << 7) + 9,       # 137, 136 % 5 = 1
    10: (1 << 9) + 9,      # 521, 520 % 5 = 0 -> replaced below
    12: (1 << 11) + 5,     # 2053, 2052 % 5 = 2
    16: (1 << 15) + 3,     # 32771, 32770 % 5 = 0 -> replaced below
    24: (1 << 23) + 9,     # checked dynamically below
    32: (1 << 31) + 11,    # checked dynamically below
    64: (1 << 63) + 29,    # checked dynamically below
    128: (1 << 127) + 45,  # checked dynamically below
    255: PALLAS_P,
}


def _is_probable_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for sp in small:
        if n == sp:
            return True
        if n % sp == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


@lru_cache(maxsize=32)
def prime_for_bits(bits: int) -> int:
    """Return exact Pallas prime for bits==255, or smallest prime 2^(bits-1)+d
    with odd d >= 3 and gcd(5, p-1) == 1 so x -> x^5 is a bijection."""
    if bits == 255:
        return PALLAS_P
    if bits < 5:
        raise ValueError("bits must be >= 5")
    base = 1 << (bits - 1)
    d = 3
    while True:
        cand = base + d
        if (cand - 1) % 5 != 0 and _is_probable_prime(cand):
            return cand
        d += 2


@lru_cache(maxsize=1)
def load_orchard_constants() -> Tuple[Tuple[Tuple[int, int, int], ...], Tuple[Tuple[int, int, int], ...]]:
    path = HERE / "orchard-pallas-constants.json"
    data = json.loads(path.read_text())
    rc = tuple(tuple(int(x, 16) for x in row) for row in data["round_constants"])
    mds = tuple(tuple(int(x, 16) for x in row) for row in data["mds"])
    return rc, mds


def det3_mod(mat: Sequence[Sequence[int]], p: int) -> int:
    return (
        mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1])
        - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0])
        + mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0])
    ) % p


def inv3_mod(mat: Sequence[Sequence[int]], p: int) -> Tuple[Tuple[int, int, int], ...]:
    d = det3_mod(mat, p)
    if d == 0:
        raise ValueError("Matrix is singular mod p")
    invd = pow(d, p - 2, p)
    cof = [[0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            r = [k for k in range(3) if k != i]
            c = [k for k in range(3) if k != j]
            minor = (mat[r[0]][c[0]] * mat[r[1]][c[1]] - mat[r[0]][c[1]] * mat[r[1]][c[0]]) % p
            if (i + j) % 2:
                minor = (-minor) % p
            cof[j][i] = (minor * invd) % p
    return tuple(tuple(row) for row in cof)


def is_mds3_mod(mat: Sequence[Sequence[int]], p: int) -> bool:
    if det3_mod(mat, p) == 0:
        return False
    for i in range(3):
        for j in range(3):
            if mat[i][j] % p == 0:
                return False
            r = [k for k in range(3) if k != i]
            c = [k for k in range(3) if k != j]
            if (mat[r[0]][c[0]] * mat[r[1]][c[1]] - mat[r[0]][c[1]] * mat[r[1]][c[0]]) % p == 0:
                return False
    return True


@lru_cache(maxsize=32)
def parameters_for_bits(
    bits: int = 255,
) -> Tuple[int, Tuple[Tuple[int, int, int], ...], Tuple[Tuple[int, int, int], ...], int]:
    """Return (p, round_constants, mds, capacity_iv) for the given bit width.
    For bits == 255, returns exact official Orchard Pallas parameters."""
    rc_full, mds_full = load_orchard_constants()
    if bits == 255:
        return PALLAS_P, rc_full, mds_full, ORCHARD_CAPACITY_IV

    p = prime_for_bits(bits)
    rc = tuple(tuple(x % p for x in row) for row in rc_full)
    mds = tuple(tuple(x % p for x in row) for row in mds_full)
    if not is_mds3_mod(mds, p):
        # Deterministically fall back to Cauchy matrix 1/(i+j+1) mod p (always MDS for p >= 7)
        mds = tuple(
            tuple(pow((i + j + 1) % p, p - 2, p) for j in range(3))
            for i in range(3)
        )
        assert is_mds3_mod(mds, p)
    cap_iv = ORCHARD_CAPACITY_IV % p
    return p, rc, mds, cap_iv


def round_schedule(rounds: int, raw_rounds: int | None = None) -> List[Tuple[int, bool]]:
    """Return list of (constant_index, is_full_round).

    If raw_rounds is None (official poseidon-orchard-r<rounds>-prefix-v1):
      full rounds 0..3, partial rounds 4..4+rounds-1, full rounds 60..63.
    If raw_rounds is set (scaling / micro-benchmark):
      first `raw_rounds` full rounds 0..raw_rounds-1.
    """
    if raw_rounds is not None:
        if not 1 <= raw_rounds <= 64:
            raise ValueError("raw_rounds must be in 1..64")
        return [(idx, True) for idx in range(raw_rounds)]
    if not 0 <= rounds <= 56:
        raise ValueError("rounds (partial rounds) must be in 0..56")
    sched: List[Tuple[int, bool]] = []
    for idx in range(4):
        sched.append((idx, True))
    for idx in range(4, 4 + rounds):
        sched.append((idx, False))
    for idx in range(60, 64):
        sched.append((idx, True))
    return sched


def permute(
    state: Sequence[int],
    rounds: int = 56,
    bits: int = 255,
    raw_rounds: int | None = None,
) -> Tuple[int, int, int]:
    p, rc, mds, _ = parameters_for_bits(bits)
    st = [x % p for x in state]
    for idx, is_full in round_schedule(rounds, raw_rounds):
        st = [(x + c) % p for x, c in zip(st, rc[idx])]
        cols = range(3) if is_full else range(1)
        for col in cols:
            st[col] = pow(st[col], 5, p)
        st = [sum(c * x for c, x in zip(row, st)) % p for row in mds]
    return (st[0], st[1], st[2])


def hash_two(
    nk: int,
    rho: int,
    rounds: int = 56,
    bits: int = 255,
    raw_rounds: int | None = None,
) -> int:
    p, _, _, cap_iv = parameters_for_bits(bits)
    if not (0 <= nk < p and 0 <= rho < p):
        raise ValueError("noncanonical field element")
    return permute((nk, rho, cap_iv), rounds=rounds, bits=bits, raw_rounds=raw_rounds)[0]


def digest_bytes(message: bytes, rounds: int = 56) -> bytes:
    if len(message) != 64:
        raise ValueError("message must be 64 bytes")
    nk = int.from_bytes(message[:32], "little")
    rho = int.from_bytes(message[32:], "little")
    return hash_two(nk, rho, rounds=rounds, bits=255).to_bytes(32, "little")


def compute_two_round_bypass_line(
    j_fix: int = 0,
    bits: int = 255,
) -> Dict[str, object]:
    """Compute exact 1D line L^(j_fix)(T) bypassing Full Rounds 0 and 1.

    Returns parameters (p2, q2) such that state after Round 1 MDS + RC[2]
    equals (p2[c] + q2[c] * T) mod p, and a converter T -> (nk, rho).
    """
    p, rc, mds, cap_iv = parameters_for_bits(bits)
    minv = inv3_mod(mds, p)
    inv5 = pow(5, -1, p - 1)
    u2 = pow((cap_iv + rc[0][2]) % p, 5, p)
    A = minv[2]
    B = (u2 + sum(minv[2][j] * rc[1][j] for j in range(3))) % p
    k_val = (B * pow(A[j_fix], p - 2, p)) % p
    k1, k2 = [k for k in range(3) if k != j_fix]
    lam = ((-A[k1]) * pow(A[k2], p - 2, p)) % p

    w_const = [0, 0, 0]
    w_lin = [0, 0, 0]
    w_const[j_fix] = pow(k_val, 5, p)
    w_lin[k1] = 1
    w_lin[k2] = pow(lam, 5, p)

    # State after Round 1 MDS (before RC[2])
    s2_const = [sum(mds[r][c] * w_const[c] for c in range(3)) % p for r in range(3)]
    s2_lin = [sum(mds[r][c] * w_lin[c] for c in range(3)) % p for r in range(3)]

    def recover_input(T: int) -> Tuple[int, int]:
        t = pow(T % p, inv5, p)
        v1 = [0, 0, 0]
        v1[j_fix] = k_val
        v1[k1] = t
        v1[k2] = (lam * t) % p
        s1 = [(v1[r] - rc[1][r]) % p for r in range(3)]
        u = [sum(minv[r][c] * s1[c] for c in range(3)) % p for r in range(3)]
        assert u[2] == u2
        nk = (pow(u[0], inv5, p) - rc[0][0]) % p
        rho = (pow(u[1], inv5, p) - rc[0][1]) % p
        return nk, rho

    return {
        "p": p,
        "j_fix": j_fix,
        "s2_const": tuple(s2_const),
        "s2_lin": tuple(s2_lin),
        "recover_input": recover_input,
    }


# ---------------------------------------------------------------------------
# Official orchard-field-ram-v2 / hashsmash-orchard-tm-v1 cost model
# ---------------------------------------------------------------------------

def reference_cost_C(partial_rounds: int) -> int:
    """Reference primitive field operation count C(r) = 216 + 21 * r."""
    return 216 + 21 * partial_rounds


def normalized_tm_score(time_log2: float, memory_log2_bytes: float) -> float:
    """Official hashsmash-orchard-tm-v1 score: timeLog2 + max(0, memLog2Bytes - 20)."""
    return time_log2 + max(0.0, memory_log2_bytes - 20.0)


# Pinned live Yukon HashSmash Poseidon Pareto frontier (from yukon_live.txt)
YUKON_LIVE_PARETO: Dict[int, Tuple[float, float, float]] = {
    # r: (normalized_score, time_log2, memory_log2_bytes)
    1: (28.112, 24.95, 23.16),
    2: (32.733, 27.53, 25.21),
    3: (34.345, 27.43, 26.91),
    4: (39.279, 30.05, 29.23),
    5: (43.791, 32.25, 31.55),
    10: (67.180, 44.00, 43.18),
    15: (90.911, 56.15, 54.76),
    20: (114.387, 68.02, 66.37),
    21: (119.145, 70.45, 68.69),
    22: (123.808, 72.79, 71.02),
    23: (126.233, 126.23, 20.00),
    24: (126.232, 126.23, 20.00),
    25: (126.230, 126.23, 20.00),
    26: (126.229, 126.23, 20.00),
    56: (126.208, 126.21, 20.00),
}
