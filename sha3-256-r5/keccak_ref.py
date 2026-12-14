#!/usr/bin/env python3
"""Bit-exact reference implementation of prefix-reduced SHA3-256 (Keccak-f[1600])
plus linear-layer (L = pi o rho o theta, L^-1) and 5-bit chi DDT algebra utilities.
"""

from __future__ import annotations

import hashlib
import os
import sys
from typing import List, Tuple

ROUND_CONSTANTS = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A,
    0x8000000080008000, 0x000000000000808B, 0x0000000080000001,
    0x8000000080008081, 0x8000000000008009, 0x000000000000008A,
    0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089,
    0x8000000000008003, 0x8000000000008002, 0x8000000000000080,
    0x000000000000800A, 0x800000008000000A, 0x8000000080008081,
    0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)

RHO_OFFSETS = (
    0, 1, 62, 28, 27,
    36, 44, 6, 55, 20,
    3, 10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2, 61, 56, 14,
)

MASK64 = (1 << 64) - 1


def rot64(v: int, r: int) -> int:
    r &= 63
    return ((v << r) | (v >> ((64 - r) & 63))) & MASK64


def bit_idx(x: int, y: int, z: int) -> int:
    return 64 * (x + 5 * y) + z


def idx_to_xyz(idx: int) -> Tuple[int, int, int]:
    lane, z = divmod(idx, 64)
    y, x = divmod(lane, 5)
    return x, y, z


def row_idx(y: int, z: int) -> int:
    return 64 * y + z


def lanes_to_int(lanes: List[int]) -> int:
    val = 0
    for i, w in enumerate(lanes):
        val |= (w & MASK64) << (64 * i)
    return val


def int_to_lanes(val: int) -> List[int]:
    return [(val >> (64 * i)) & MASK64 for i in range(25)]


def apply_theta(lanes: List[int]) -> List[int]:
    c = [lanes[x] ^ lanes[x + 5] ^ lanes[x + 10] ^ lanes[x + 15] ^ lanes[x + 20] for x in range(5)]
    d = [c[(x - 1) % 5] ^ rot64(c[(x + 1) % 5], 1) for x in range(5)]
    return [lanes[x + 5 * y] ^ d[x] for y in range(5) for x in range(5)]


def apply_rho_pi(lanes: List[int]) -> List[int]:
    out = [0] * 25
    for y in range(5):
        for x in range(5):
            idx = x + 5 * y
            out[y + 5 * ((2 * x + 3 * y) % 5)] = rot64(lanes[idx], RHO_OFFSETS[idx])
    return out


def apply_inv_rho_pi(lanes: List[int]) -> List[int]:
    out = [0] * 25
    for y in range(5):
        for x in range(5):
            idx = x + 5 * y
            dst = y + 5 * ((2 * x + 3 * y) % 5)
            out[idx] = rot64(lanes[dst], (64 - RHO_OFFSETS[idx]) & 63)
    return out


def apply_L(lanes: List[int]) -> List[int]:
    return apply_rho_pi(apply_theta(lanes))


def apply_chi(lanes: List[int]) -> List[int]:
    out = [0] * 25
    for y in range(5):
        base = 5 * y
        for x in range(5):
            out[base + x] = (
                lanes[base + x] ^ ((~lanes[base + ((x + 1) % 5)]) & lanes[base + ((x + 2) % 5)])
            ) & MASK64
    return out


def permute_lanes(lanes: List[int], rounds: int = 24) -> List[int]:
    st = [w & MASK64 for w in lanes]
    for rc in ROUND_CONSTANTS[:rounds]:
        st = apply_chi(apply_L(st))
        st[0] ^= rc
    return st


def sha3_256_prefix(data: bytes, rounds: int = 24) -> bytes:
    rate_bytes = 136
    padded = bytearray(data)
    padded.append(0x06)
    padded.extend(bytes((-len(padded)) % rate_bytes))
    padded[-1] |= 0x80
    lanes = [0] * 25
    for off in range(0, len(padded), rate_bytes):
        blk = padded[off:off + rate_bytes]
        for i in range(17):
            lanes[i] ^= int.from_bytes(blk[8 * i:8 * i + 8], "little")
        lanes = permute_lanes(lanes, rounds)
    return b"".join(w.to_bytes(8, "little") for w in lanes[:4])


def build_inv_theta_matrix() -> List[List[int]]:
    """Precompute inverse of theta parity map on 5*64=320 bits (or directly inverse theta on 1600 bits)."""
    # Actually theta(A)[x,y,z] = A[x,y,z] ^ C[x-1,z] ^ C[x+1,z-1], where C[x,z] = xor_y A[x,y,z].
    # Since xor_y (C[x-1,z] ^ C[x+1,z-1]) = C[x-1,z] ^ C[x+1,z-1] (5 is odd!),
    # the parity vector C' of theta(A) satisfies C'[x,z] = C[x,z] ^ C[x-1,z] ^ C[x+1,z-1].
    # Invert that 320x320 matrix over GF(2) to get C from C', then A = theta(A) ^ D(C)!
    n = 320
    # M * C = C', where index is 64*x + z
    mat = [0] * n
    inv = [1 << i for i in range(n)]
    for x in range(5):
        for z in range(64):
            r = 64 * x + z
            c0 = 64 * x + z
            c1 = 64 * ((x - 1) % 5) + z
            c2 = 64 * ((x + 1) % 5) + ((z - 1) % 64)
            mat[r] = (1 << c0) ^ (1 << c1) ^ (1 << c2)
    # Gauss-Jordan
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if (mat[r] >> col) & 1:
                piv = r
                break
        assert piv != -1
        mat[col], mat[piv] = mat[piv], mat[col]
        inv[col], inv[piv] = inv[piv], inv[col]
        for r in range(n):
            if r != col and ((mat[r] >> col) & 1):
                mat[r] ^= mat[col]
                inv[r] ^= inv[col]
    # Convert inv rows into 5-lane bitmasks per (x,z)
    # Better: compute inv_D_rows[x][z] -> mask of C' bits that XOR into D[x,z]
    # Wait: store the 320-bit vector for C[x,z] in terms of C', or just keep inv (320 ints of 320 bits)
    return inv


_INV_THETA_PARITY = build_inv_theta_matrix()


def apply_inv_theta(lanes: List[int]) -> List[int]:
    c_prime = [lanes[x] ^ lanes[x + 5] ^ lanes[x + 10] ^ lanes[x + 15] ^ lanes[x + 20] for x in range(5)]
    cp_bits = 0
    for x in range(5):
        cp_bits |= c_prime[x] << (64 * x)
    # Recover original parities C
    c = [0] * 5
    for x in range(5):
        val = 0
        base = 64 * x
        for z in range(64):
            if (_INV_THETA_PARITY[base + z] & cp_bits).bit_count() & 1:
                val |= 1 << z
        c[x] = val
    d = [c[(x - 1) % 5] ^ rot64(c[(x + 1) % 5], 1) for x in range(5)]
    return [lanes[x + 5 * y] ^ d[x] for y in range(5) for x in range(5)]


def apply_inv_L(lanes: List[int]) -> List[int]:
    return apply_inv_theta(apply_inv_rho_pi(lanes))


def chi5(v: int) -> int:
    out = 0
    for i in range(5):
        b0 = (v >> i) & 1
        b1 = (v >> ((i + 1) % 5)) & 1
        b2 = (v >> ((i + 2) % 5)) & 1
        out |= (b0 ^ ((1 ^ b1) & b2)) << i
    return out


def build_chi5_ddt():
    ddt = [[0] * 32 for _ in range(32)]
    compat_out = [[] for _ in range(32)]
    compat_in = [[] for _ in range(32)]
    for d in range(32):
        for x in range(32):
            o = chi5(x) ^ chi5(x ^ d)
            ddt[d][o] += 1
    for d in range(32):
        for o in range(32):
            if ddt[d][o] > 0:
                w = 5 - (ddt[d][o].bit_length() - 1)
                compat_out[d].append((o, w))
                compat_in[o].append((d, w))
    return ddt, compat_out, compat_in


DDT, COMPAT_OUT, COMPAT_IN = build_chi5_ddt()


def row_val(lanes: List[int], y: int, z: int) -> int:
    v = 0
    base = 5 * y
    for x in range(5):
        if (lanes[base + x] >> z) & 1:
            v |= 1 << x
    return v


def state_chi_weight(beta: List[int], alpha_next: List[int]) -> int | None:
    total = 0
    for y in range(5):
        for z in range(64):
            d = row_val(beta, y, z)
            o = row_val(alpha_next, y, z)
            cnt = DDT[d][o]
            if cnt == 0:
                return None
            total += 5 - (cnt.bit_length() - 1)
    return total


def self_test() -> None:
    # 1. Verify against Python hashlib.sha3_256 (NIST FIPS 202 24-round vectors)
    vectors = [
        b"",
        b"abc",
        b"a" * 135,
        b"a" * 136,
        b"a" * 200,
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
    ]
    for msg in vectors:
        h_ref = sha3_256_prefix(msg, 24)
        h_std = hashlib.sha3_256(msg).digest()
        assert h_ref == h_std, f"24-round mismatch on len={len(msg)}"


    # 3. Verify L and L^-1 are exact inverses
    rng = [0x0123456789ABCDEF * (i + 1) & MASK64 for i in range(25)]
    assert apply_inv_L(apply_L(rng)) == rng
    assert apply_L(apply_inv_L(rng)) == rng

    # 4. Verify DDT properties
    assert sum(DDT[d][o] for d in range(32) for o in range(32)) == 1024
    # Check digest-plane allowable outputs {0, 16} (bit 4 only -> x=4, y=0)
    allow_last = [d for d in range(32) if DDT[d][0] + DDT[d][16] > 0]
    print(f"All reference self-tests PASSED! (24-round NIST FIPS-202 + L^-1 + DDT)")
    print(f"Allowable last-round y=0 row inputs to digest=0: {len(allow_last)} patterns: {allow_last}")
    for d in allow_last:
        p = (DDT[d][0] + DDT[d][16]) / 32.0
        w = 5 - ((DDT[d][0] + DDT[d][16]).bit_length() - 1)
        print(f"  d={d:05b} ({d:2d}): DDT[d][0]={DDT[d][0]}, DDT[d][16]={DDT[d][16]}, w={w}")


if __name__ == "__main__":
    self_test()
