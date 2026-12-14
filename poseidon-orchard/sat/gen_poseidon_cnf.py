#!/usr/bin/env python3
"""Encoding 1: Direct bit-blasted DIMACS CNF generator & CaDiCaL runner for
Poseidon-Orchard (poseidon-orchard-r*-prefix-v1 over Pallas F_p).

Features:
  - Exact official Pallas prime p = 2^254 + delta (255 bits), pinned halo2_poseidon 0.2.0
    round constants, dense 3x3 MDS matrix, capacity IV = 2^65, and round schedule
    (4 full rounds 0..3 + R partial rounds 4..3+R + 4 full rounds 60..63).
  - Also supports scaled pseudo-Mersenne prime bit-widths (--bits 6..255),
    raw full-round micro-benchmarks (--raw-rounds N), truncated output collision
    (--trunc-bits K), and exact algebraic Round-0 / Round-0+1 bypass (--bypass-rounds 0|1|2).
  - Tight circuit optimizations (all 100% functionally deterministic, zero auxiliary
    nondeterministic quotients, constant-folded throughout):
      * Recursive Karatsuba multiplication & squaring (with diagonal-only squaring base)
      * Exact 2-fold pseudo-Mersenne Pallas reduction mod (2^m + delta) via
        W = U_lo + T + (~S_lo) + (delta + 1) + conditional subtractions
      * Sliding-window shared odd-multiple MDS matrix multiplication (fused per row,
        single reduction mod p per MDS output coordinate, skipping unused lanes 1..2
        in the final round)
      * Layer-by-layer Wallace-tree 3->2 Full-Adder compression
  - Streaming DIMACS writer (low RAM even for multi-million-clause CNFs) and
    --count-only mode for fast exact (vars, clauses) accounting.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import poseidon_spec as ps

# Sentinel constants for constant-folded literals (never valid DIMACS var IDs)
CONST_FALSE = 0
CONST_TRUE = 1 << 60


def neg(lit: int) -> int:
    if lit == CONST_FALSE:
        return CONST_TRUE
    if lit == CONST_TRUE:
        return CONST_FALSE
    return -lit


class CNFBuilder:
    """Streaming constant-folded Tseitin CNF builder."""

    HEADER_WIDTH = 64

    def __init__(self, out_path: Optional[Path] = None, count_only: bool = False):
        self.count_only = count_only
        self.out_path = out_path
        self.num_vars = 0
        self.num_clauses = 0
        self._buf: List[str] = []
        self._buf_limit = 65536
        self._fh: Optional[io.TextIOBase] = None
        if not count_only and out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(out_path, "w", encoding="ascii", buffering=1 << 20)
            # Reserve fixed-width header line to patch on close()
            self._fh.write(" " * (self.HEADER_WIDTH - 1) + "\n")

    def new_var(self) -> int:
        self.num_vars += 1
        return self.num_vars

    def new_vec(self, width: int) -> List[int]:
        start = self.num_vars + 1
        self.num_vars += width
        return list(range(start, start + width))

    def _flush(self) -> None:
        if self._fh is not None and self._buf:
            self._fh.write("".join(self._buf))
            self._buf.clear()

    def add_clause(self, *lits: int) -> None:
        # Constant-fold clause
        filtered: List[int] = []
        for lit in lits:
            if lit == CONST_TRUE:
                return  # tautology
            if lit == CONST_FALSE:
                continue
            filtered.append(lit)
        self.num_clauses += 1
        if self.count_only or self._fh is None:
            return
        if not filtered:
            self._buf.append("0\n")
        else:
            self._buf.append(" ".join(str(x) for x in filtered) + " 0\n")
        if len(self._buf) >= self._buf_limit:
            self._flush()

    def add_comment(self, text: str) -> None:
        if self.count_only or self._fh is None:
            return
        self._flush()
        for line in text.splitlines():
            self._fh.write(f"c {line}\n")

    def close(self) -> Tuple[int, int]:
        if self._fh is not None:
            self._flush()
            header = f"p cnf {self.num_vars} {self.num_clauses}"
            assert len(header) < self.HEADER_WIDTH, "DIMACS header overflow"
            self._fh.seek(0)
            self._fh.write(header + " " * (self.HEADER_WIDTH - 1 - len(header)) + "\n")
            self._fh.close()
            self._fh = None
        return self.num_vars, self.num_clauses

    # --- Primitive gates (all constant-folded) ---

    def gate_and(self, a: int, b: int) -> int:
        if a == CONST_FALSE or b == CONST_FALSE:
            return CONST_FALSE
        if a == CONST_TRUE:
            return b
        if b == CONST_TRUE:
            return a
        if a == b:
            return a
        if a == -b:
            return CONST_FALSE
        z = self.new_var()
        self.add_clause(-z, a)
        self.add_clause(-z, b)
        self.add_clause(z, -a, -b)
        return z

    def gate_or(self, a: int, b: int) -> int:
        if a == CONST_TRUE or b == CONST_TRUE:
            return CONST_TRUE
        if a == CONST_FALSE:
            return b
        if b == CONST_FALSE:
            return a
        if a == b:
            return a
        if a == -b:
            return CONST_TRUE
        z = self.new_var()
        self.add_clause(z, -a)
        self.add_clause(z, -b)
        self.add_clause(-z, a, b)
        return z

    def gate_xor(self, a: int, b: int) -> int:
        if a == CONST_FALSE:
            return b
        if b == CONST_FALSE:
            return a
        if a == CONST_TRUE:
            return neg(b)
        if b == CONST_TRUE:
            return neg(a)
        if a == b:
            return CONST_FALSE
        if a == -b:
            return CONST_TRUE
        z = self.new_var()
        self.add_clause(-a, -b, -z)
        self.add_clause(a, b, -z)
        self.add_clause(a, -b, z)
        self.add_clause(-a, b, z)
        return z

    def gate_mux(self, sel: int, if_true: int, if_false: int) -> int:
        if if_true == if_false:
            return if_true
        if sel == CONST_TRUE:
            return if_true
        if sel == CONST_FALSE:
            return if_false
        if if_true == CONST_TRUE and if_false == CONST_FALSE:
            return sel
        if if_true == CONST_FALSE and if_false == CONST_TRUE:
            return neg(sel)
        if if_true == CONST_TRUE:
            return self.gate_or(sel, if_false)
        if if_true == CONST_FALSE:
            return self.gate_and(neg(sel), if_false)
        if if_false == CONST_TRUE:
            return self.gate_or(neg(sel), if_true)
        if if_false == CONST_FALSE:
            return self.gate_and(sel, if_true)
        z = self.new_var()
        self.add_clause(-sel, -if_true, z)
        self.add_clause(-sel, if_true, -z)
        self.add_clause(sel, -if_false, z)
        self.add_clause(sel, if_false, -z)
        return z

    def half_adder(self, a: int, b: int) -> Tuple[int, int]:
        return self.gate_xor(a, b), self.gate_and(a, b)

    def full_adder(self, a: int, b: int, c: int) -> Tuple[int, int]:
        # Constant-fold any constant input into a half adder or trivial gate
        if a == CONST_FALSE:
            return self.half_adder(b, c)
        if b == CONST_FALSE:
            return self.half_adder(a, c)
        if c == CONST_FALSE:
            return self.half_adder(a, b)
        if a == CONST_TRUE:
            # 1 + b + c: sum = ~(b ^ c), cout = b | c
            return neg(self.gate_xor(b, c)), self.gate_or(b, c)
        if b == CONST_TRUE:
            return neg(self.gate_xor(a, c)), self.gate_or(a, c)
        if c == CONST_TRUE:
            return neg(self.gate_xor(a, b)), self.gate_or(a, b)
        if a == b:
            # 2a + c: sum = c, cout = a
            return c, a
        if a == -b:
            # 1 + c: sum = ~c, cout = c
            return neg(c), c
        if b == c:
            return a, b
        if b == -c:
            return neg(a), a
        if a == c:
            return b, a
        if a == -c:
            return neg(b), b

        # General 3-input full adder: 2 vars, 14 clauses (direct 3-XOR + 6-clause MAJ)
        s = self.new_var()
        self.add_clause(a, b, c, -s)
        self.add_clause(a, -b, -c, -s)
        self.add_clause(-a, b, -c, -s)
        self.add_clause(-a, -b, c, -s)
        self.add_clause(-a, -b, -c, s)
        self.add_clause(-a, b, c, s)
        self.add_clause(a, -b, c, s)
        self.add_clause(a, b, -c, s)

        co = self.new_var()
        self.add_clause(-a, -b, co)
        self.add_clause(-a, -c, co)
        self.add_clause(-b, -c, co)
        self.add_clause(a, b, -co)
        self.add_clause(a, c, -co)
        self.add_clause(b, c, -co)
        return s, co

    def assert_eq_lit(self, a: int, b: int) -> None:
        if a == b:
            return
        if a == CONST_TRUE:
            self.add_clause(b)
        elif a == CONST_FALSE:
            self.add_clause(neg(b))
        elif b == CONST_TRUE:
            self.add_clause(a)
        elif b == CONST_FALSE:
            self.add_clause(neg(a))
        else:
            self.add_clause(-a, b)
            self.add_clause(a, -b)

    def assert_const_vec(self, vec: Sequence[int], val: int) -> None:
        for i, lit in enumerate(vec):
            bit = (val >> i) & 1
            self.add_clause(lit if bit else neg(lit))

    def assert_eq_vec(self, a: Sequence[int], b: Sequence[int]) -> None:
        assert len(a) == len(b)
        for la, lb in zip(a, b):
            self.assert_eq_lit(la, lb)

    def assert_neq_vecs(self, pairs: Sequence[Tuple[Sequence[int], Sequence[int]]]) -> None:
        """Assert at least one bit differs across the given vector pairs."""
        diffs: List[int] = []
        for a, b in pairs:
            assert len(a) == len(b)
            for la, lb in zip(a, b):
                d = self.gate_xor(la, lb)
                if d == CONST_TRUE:
                    return  # already guaranteed distinct
                if d != CONST_FALSE:
                    diffs.append(d)
        self.add_clause(*diffs)


def int_to_const_vec(val: int, width: int) -> List[int]:
    return [CONST_TRUE if ((val >> i) & 1) else CONST_FALSE for i in range(width)]


def _is_const_vec(v: Sequence[int]) -> bool:
    return all(x == CONST_FALSE or x == CONST_TRUE for x in v)


def _const_vec_to_int(v: Sequence[int]) -> int:
    out = 0
    for i, x in enumerate(v):
        if x == CONST_TRUE:
            out |= 1 << i
    return out


class FieldCircuit:
    """Bit-blasted arithmetic circuit over prime field F_p."""

    def __init__(
        self,
        cnf: CNFBuilder,
        p: int,
        karatsuba_thresh: int = 48,
        mds_window: Optional[int] = None,
    ):
        self.cnf = cnf
        self.p = p
        self.bits = p.bit_length()
        self.m = self.bits - 1
        self.delta = p - (1 << self.m)
        self.karatsuba_thresh = karatsuba_thresh

        # Check whether 2-fold pseudo-Mersenne reduction applies cleanly
        # Condition: p = 2^m + delta with delta > 0 and delta < 2^(m - 1)
        self.use_pseudo_mersenne = (
            self.delta > 0
            and (self.delta < (1 << (self.m - 1)))
            and ((((3 * (p - 1) ** 2) >> self.m) * self.delta) >> self.m) * self.delta < 8 * p
        )
        if mds_window is None:
            if self.bits >= 128:
                self.mds_window = 5
            elif self.bits >= 48:
                self.mds_window = 4
            elif self.bits >= 20:
                self.mds_window = 3
            else:
                self.mds_window = 1
        else:
            self.mds_window = mds_window

        self.delta_window = 4 if self.delta.bit_length() >= 48 else 1

    # --- Unsigned integer helpers ---

    def add_uint(self, a: Sequence[int], b: Sequence[int], max_bits: Optional[int] = None) -> List[int]:
        if _is_const_vec(a) and _is_const_vec(b):
            s = _const_vec_to_int(a) + _const_vec_to_int(b)
            w = max_bits if max_bits is not None else max(len(a), len(b)) + 1
            return int_to_const_vec(s & ((1 << w) - 1), w)
        n = max(len(a), len(b))
        out_len = max_bits if max_bits is not None else n + 1
        res: List[int] = []
        carry = CONST_FALSE
        for i in range(out_len):
            ai = a[i] if i < len(a) else CONST_FALSE
            bi = b[i] if i < len(b) else CONST_FALSE
            if i == out_len - 1 and max_bits is not None:
                # Don't need carry out on truncated sum
                t = self.cnf.gate_xor(ai, bi)
                s = self.cnf.gate_xor(t, carry)
                res.append(s)
            else:
                s, carry = self.cnf.full_adder(ai, bi, carry)
                res.append(s)
        return res

    def add_uint_const(self, a: Sequence[int], c: int, max_bits: Optional[int] = None) -> List[int]:
        if c == 0:
            if max_bits is None:
                return list(a)
            return list(a[:max_bits]) + [CONST_FALSE] * max(0, max_bits - len(a))
        cw = max(len(a), c.bit_length())
        return self.add_uint(a, int_to_const_vec(c, cw), max_bits=max_bits)

    def compress_buckets(
        self,
        buckets: List[List[int]],
        max_bits: Optional[int] = None,
    ) -> List[int]:
        """Wallace-tree 3->2 reduction + ripple CPA. Strips trailing CONST_FALSE if max_bits is None."""
        # Remove CONST_FALSE entries and fold pairs of CONST_TRUE up to next column
        if max_bits is not None:
            while len(buckets) < max_bits:
                buckets.append([])
            if len(buckets) > max_bits:
                buckets = buckets[:max_bits]

        def _normalize(bks: List[List[int]]) -> None:
            i = 0
            while i < len(bks):
                ones = 0
                cleaned: List[int] = []
                for lit in bks[i]:
                    if lit == CONST_FALSE:
                        continue
                    if lit == CONST_TRUE:
                        ones += 1
                    else:
                        cleaned.append(lit)
                if ones & 1:
                    cleaned.append(CONST_TRUE)
                carry_ones = ones >> 1
                bks[i] = cleaned
                if carry_ones > 0:
                    j = i + 1
                    while carry_ones > 0:
                        if max_bits is None or j < max_bits:
                            while len(bks) <= j:
                                bks.append([])
                            if carry_ones & 1:
                                bks[j].append(CONST_TRUE)
                        carry_ones >>= 1
                        j += 1
                i += 1

        _normalize(buckets)

        # Layer-by-layer Wallace tree reduction until every column has <= 2 bits
        while True:
            max_h = max((len(col) for col in buckets), default=0)
            if max_h <= 2:
                break
            next_bks: List[List[int]] = [[] for _ in range(len(buckets) + 1)]
            for i, col in enumerate(buckets):
                idx = 0
                n_col = len(col)
                while idx + 2 < n_col:
                    s, co = self.cnf.full_adder(col[idx], col[idx + 1], col[idx + 2])
                    if s != CONST_FALSE:
                        next_bks[i].append(s)
                    if co != CONST_FALSE and (max_bits is None or i + 1 < max_bits):
                        next_bks[i + 1].append(co)
                    idx += 3
                while idx < n_col:
                    next_bks[i].append(col[idx])
                    idx += 1
            if max_bits is not None and len(next_bks) > max_bits:
                next_bks = next_bks[:max_bits]
            elif max_bits is None:
                while next_bks and not next_bks[-1]:
                    next_bks.pop()
            buckets = next_bks
            _normalize(buckets)

        # Final ripple CPA across 2-row buckets
        out_len = max_bits if max_bits is not None else len(buckets)
        res: List[int] = []
        carry = CONST_FALSE
        i = 0
        while i < out_len or (max_bits is None and carry != CONST_FALSE):
            col = buckets[i] if i < len(buckets) else []
            a = col[0] if len(col) > 0 else CONST_FALSE
            b = col[1] if len(col) > 1 else CONST_FALSE
            if max_bits is not None and i == max_bits - 1:
                t = self.cnf.gate_xor(a, b)
                res.append(self.cnf.gate_xor(t, carry))
                carry = CONST_FALSE
            else:
                s, carry = self.cnf.full_adder(a, b, carry)
                res.append(s)
            i += 1
        if max_bits is not None:
            while len(res) < max_bits:
                res.append(CONST_FALSE)
            res = res[:max_bits]
        return res

    def _push_vec(self, buckets: List[List[int]], vec: Sequence[int], shift: int, max_bits: Optional[int] = None) -> None:
        need = shift + len(vec)
        if max_bits is not None:
            need = min(need, max_bits)
        while len(buckets) < need:
            buckets.append([])
        for i, lit in enumerate(vec):
            pos = shift + i
            if max_bits is not None and pos >= max_bits:
                break
            if lit != CONST_FALSE:
                buckets[pos].append(lit)

    def _push_const(self, buckets: List[List[int]], val: int, shift: int = 0, max_bits: Optional[int] = None) -> None:
        if val == 0:
            return
        pos = shift
        v = val
        while v > 0:
            if max_bits is not None and pos >= max_bits:
                break
            if v & 1:
                while len(buckets) <= pos:
                    buckets.append([])
                buckets[pos].append(CONST_TRUE)
            v >>= 1
            pos += 1

    # --- Comparisons & canonical field checks ---

    def sub_const_with_ge(self, x: Sequence[int], c: int) -> Tuple[List[int], int]:
        """Compute (x - c mod 2^L, ge_bit) where ge_bit = 1 iff x >= c, L = max(len(x), c.bit_length())."""
        L = max(len(x), c.bit_length())
        mask = (1 << L) - 1
        inv_c = mask ^ c  # (2^L - 1) - c
        # Compute x + inv_c + 1 of width L+1: carry out at bit L is 1 iff x >= c!
        diff: List[int] = []
        carry = CONST_TRUE  # +1
        for i in range(L):
            xi = x[i] if i < len(x) else CONST_FALSE
            ci = CONST_TRUE if ((inv_c >> i) & 1) else CONST_FALSE
            s, carry = self.cnf.full_adder(xi, ci, carry)
            diff.append(s)
        return diff, carry

    def cond_sub_p(self, x: Sequence[int]) -> List[int]:
        """If x >= p return x - p else return x (result has width max(len(x), self.bits))."""
        if _is_const_vec(x):
            v = _const_vec_to_int(x)
            if v >= self.p:
                v -= self.p
            return int_to_const_vec(v, max(len(x), self.bits))
        diff, ge = self.sub_const_with_ge(x, self.p)
        L = len(diff)
        out: List[int] = []
        for i in range(L):
            xi = x[i] if i < len(x) else CONST_FALSE
            out.append(self.cnf.gate_mux(ge, diff[i], xi))
        return out

    def assert_lt_p(self, x: Sequence[int]) -> None:
        """Assert canonical 0 <= x < p."""
        assert len(x) == self.bits
        _, ge = self.sub_const_with_ge(x, self.p)
        self.cnf.add_clause(neg(ge))

    # --- Field addition ---

    def add_mod_p(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if _is_const_vec(a) and _is_const_vec(b):
            return int_to_const_vec((_const_vec_to_int(a) + _const_vec_to_int(b)) % self.p, self.bits)
        s = self.add_uint(a, b, max_bits=self.bits + 1)
        return self.cond_sub_p(s)[: self.bits]

    def add_const_mod_p(self, a: Sequence[int], c: int) -> List[int]:
        c %= self.p
        if c == 0:
            return list(a[: self.bits])
        if _is_const_vec(a):
            return int_to_const_vec((_const_vec_to_int(a) + c) % self.p, self.bits)
        s = self.add_uint_const(a, c, max_bits=self.bits + 1)
        return self.cond_sub_p(s)[: self.bits]

    # --- Sliding-window constant multiplication ---

    @staticmethod
    def _sliding_window_terms(c: int, w: int) -> List[Tuple[int, int]]:
        """Decompose c >= 0 into [(shift, odd_digit)] with odd_digit in {1, 3, ..., 2^w - 1}."""
        terms: List[Tuple[int, int]] = []
        pos = 0
        v = c
        mask = (1 << w) - 1
        while v > 0:
            if (v & 1) == 0:
                v >>= 1
                pos += 1
            else:
                d = v & mask
                terms.append((pos, d))
                v >>= w
                pos += w
        return terms

    def precompute_odd_multiples(self, x: Sequence[int], w: int) -> Dict[int, List[int]]:
        """Precompute {1: x, 3: 3x, 5: 5x, ..., (2^w-1): (2^w-1)x}."""
        odd: Dict[int, List[int]] = {1: list(x)}
        if w <= 1:
            return odd
        two_x = [CONST_FALSE] + list(x)
        prev = list(x)
        for d in range(3, 1 << w, 2):
            cur = self.add_uint(prev, two_x)
            # Trim exact max bit-length
            max_len = len(x) + d.bit_length()
            cur = cur[:max_len]
            odd[d] = cur
            prev = cur
        return odd

    def mul_const_uint(self, x: Sequence[int], c: int, w: int = 1) -> List[int]:
        if c == 0:
            return [CONST_FALSE]
        if c == 1:
            return list(x)
        if _is_const_vec(x):
            prod = _const_vec_to_int(x) * c
            return int_to_const_vec(prod, len(x) + c.bit_length())
        terms = self._sliding_window_terms(c, w)
        if len(terms) == 1 and terms[0][1] == 1:
            shift = terms[0][0]
            return [CONST_FALSE] * shift + list(x)
        odd = self.precompute_odd_multiples(x, w)
        buckets: List[List[int]] = []
        for shift, d in terms:
            self._push_vec(buckets, odd[d], shift)
        return self.compress_buckets(buckets)

    # --- Karatsuba integer multiplication & squaring ---

    def _mul_schoolbook(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if _is_const_vec(a) and _is_const_vec(b):
            return int_to_const_vec(_const_vec_to_int(a) * _const_vec_to_int(b), len(a) + len(b))
        buckets: List[List[int]] = [[] for _ in range(len(a) + len(b))]
        for i, ai in enumerate(a):
            if ai == CONST_FALSE:
                continue
            for j, bj in enumerate(b):
                if bj == CONST_FALSE:
                    continue
                p = self.cnf.gate_and(ai, bj)
                if p != CONST_FALSE:
                    buckets[i + j].append(p)
        return self.compress_buckets(buckets, max_bits=len(a) + len(b))

    def _sqr_schoolbook(self, a: Sequence[int]) -> List[int]:
        if _is_const_vec(a):
            v = _const_vec_to_int(a)
            return int_to_const_vec(v * v, 2 * len(a))
        n = len(a)
        buckets: List[List[int]] = [[] for _ in range(2 * n)]
        for i in range(n):
            ai = a[i]
            if ai == CONST_FALSE:
                continue
            buckets[2 * i].append(ai)
            for j in range(i + 1, n):
                aj = a[j]
                if aj == CONST_FALSE:
                    continue
                p = self.cnf.gate_and(ai, aj)
                if p != CONST_FALSE:
                    buckets[i + j + 1].append(p)
        return self.compress_buckets(buckets, max_bits=2 * n)

    def _sub_two_exact(self, zm: Sequence[int], z0: Sequence[int], z2: Sequence[int]) -> List[int]:
        """Compute exact non-negative z1 = zm - z0 - z2 given 0 <= z1 <= zm < 2^W."""
        W = len(zm)
        buckets: List[List[int]] = [[] for _ in range(W)]
        self._push_vec(buckets, zm, 0, max_bits=W)
        # Push ~z0 (padded to W) and ~z2 (padded to W) and +2
        for i in range(W):
            b0 = z0[i] if i < len(z0) else CONST_FALSE
            b2 = z2[i] if i < len(z2) else CONST_FALSE
            nb0 = neg(b0)
            nb2 = neg(b2)
            if nb0 != CONST_FALSE:
                buckets[i].append(nb0)
            if nb2 != CONST_FALSE:
                buckets[i].append(nb2)
        self._push_const(buckets, 2, 0, max_bits=W)
        return self.compress_buckets(buckets, max_bits=W)

    def mul_uint(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if _is_const_vec(a) and _is_const_vec(b):
            return int_to_const_vec(_const_vec_to_int(a) * _const_vec_to_int(b), len(a) + len(b))
        na, nb = len(a), len(b)
        if min(na, nb) <= self.karatsuba_thresh:
            return self._mul_schoolbook(a, b)
        k = max(na, nb) // 2
        a0, a1 = a[:k], a[k:]
        b0, b1 = b[:k], b[k:]
        if not a1 or not b1:
            return self._mul_schoolbook(a, b)
        z0 = self.mul_uint(a0, b0)
        z2 = self.mul_uint(a1, b1)
        sa = self.add_uint(a0, a1)
        sb = self.add_uint(b0, b1)
        zm = self.mul_uint(sa, sb)
        z1 = self._sub_two_exact(zm, z0, z2)
        out_w = na + nb
        buckets: List[List[int]] = [[] for _ in range(out_w)]
        self._push_vec(buckets, z0, 0, max_bits=out_w)
        self._push_vec(buckets, z1, k, max_bits=out_w)
        self._push_vec(buckets, z2, 2 * k, max_bits=out_w)
        return self.compress_buckets(buckets, max_bits=out_w)

    def sqr_uint(self, a: Sequence[int]) -> List[int]:
        if _is_const_vec(a):
            v = _const_vec_to_int(a)
            return int_to_const_vec(v * v, 2 * len(a))
        n = len(a)
        if n <= self.karatsuba_thresh:
            return self._sqr_schoolbook(a)
        k = n // 2
        a0, a1 = a[:k], a[k:]
        z0 = self.sqr_uint(a0)
        z2 = self.sqr_uint(a1)
        sa = self.add_uint(a0, a1)
        zm = self.sqr_uint(sa)
        z1 = self._sub_two_exact(zm, z0, z2)
        out_w = 2 * n
        buckets: List[List[int]] = [[] for _ in range(out_w)]
        self._push_vec(buckets, z0, 0, max_bits=out_w)
        self._push_vec(buckets, z1, k, max_bits=out_w)
        self._push_vec(buckets, z2, 2 * k, max_bits=out_w)
        return self.compress_buckets(buckets, max_bits=out_w)

    # --- Modular reduction mod p ---

    def _reduce_restoring(self, u: Sequence[int]) -> List[int]:
        """Exact restoring binary division u mod p (fallback for non-pseudo-Mersenne p)."""
        rem = [CONST_FALSE] * self.bits
        for i in range(len(u) - 1, -1, -1):
            cur = [u[i]] + rem  # 2*rem + u[i], length bits + 1, < 2*p
            rem = self.cond_sub_p(cur)[: self.bits]
        return rem

    def reduce_mod_p(self, u: Sequence[int], max_val: int) -> List[int]:
        """Exact functional reduction u mod p given 0 <= u <= max_val."""
        if _is_const_vec(u):
            return int_to_const_vec(_const_vec_to_int(u) % self.p, self.bits)
        if max_val < self.p:
            return list(u[: self.bits]) + [CONST_FALSE] * max(0, self.bits - len(u))
        if not self.use_pseudo_mersenne:
            return self._reduce_restoring(u)

        # 2-fold pseudo-Mersenne reduction for p = 2^m + delta:
        #   U = U_lo + 2^m * U_hi
        #   S = U_hi * delta = S_lo + 2^m * S_hi
        #   T = S_hi * delta
        #   W = U_lo + T + (~S_lo) + (delta + 1)  == U (mod p), strictly > 0
        m = self.m
        delta = self.delta
        u_lo = list(u[:m]) + [CONST_FALSE] * max(0, m - len(u))
        u_hi_max = max_val >> m
        u_hi_len = u_hi_max.bit_length()
        u_hi = list(u[m : m + u_hi_len])
        if not u_hi:
            # u < 2^m < p
            return u_lo + [CONST_FALSE] * (self.bits - m)

        s = self.mul_const_uint(u_hi, delta, w=self.delta_window)
        s_max = u_hi_max * delta
        s_lo = list(s[:m]) + [CONST_FALSE] * max(0, m - len(s))
        s_hi_max = s_max >> m
        s_hi_len = s_hi_max.bit_length()
        s_hi = list(s[m : m + s_hi_len])
        if s_hi:
            t = self.mul_const_uint(s_hi, delta, w=self.delta_window)
            t_max = s_hi_max * delta
        else:
            t = []
            t_max = 0

        w_max = ((1 << m) - 1) + t_max + self.p
        w_bits = w_max.bit_length()
        buckets: List[List[int]] = [[] for _ in range(w_bits)]
        self._push_vec(buckets, u_lo, 0, max_bits=w_bits)
        if t:
            self._push_vec(buckets, t, 0, max_bits=w_bits)
        # ~s_lo has exact width m, representing (2^m - 1) - s_lo
        neg_s_lo = [neg(b) for b in s_lo]
        self._push_vec(buckets, neg_s_lo, 0, max_bits=w_bits)
        self._push_const(buckets, delta + 1, 0, max_bits=w_bits)
        w_vec = self.compress_buckets(buckets, max_bits=w_bits)

        n_subs = w_max // self.p
        cur = w_vec
        cur_max = w_max
        for _ in range(n_subs):
            cur = self.cond_sub_p(cur)
            cur_max = max(cur_max - self.p, self.p - 1)
            cur = cur[: max(self.bits, cur_max.bit_length())]
        return cur[: self.bits]

    # --- Field multiplication, squaring, S-box x^5, and MDS ---

    def mul_mod_p(self, a: Sequence[int], b: Sequence[int]) -> List[int]:
        if _is_const_vec(a) and _is_const_vec(b):
            return int_to_const_vec((_const_vec_to_int(a) * _const_vec_to_int(b)) % self.p, self.bits)
        prod = self.mul_uint(a, b)
        return self.reduce_mod_p(prod, (self.p - 1) ** 2)

    def sqr_mod_p(self, a: Sequence[int]) -> List[int]:
        if _is_const_vec(a):
            v = _const_vec_to_int(a)
            return int_to_const_vec((v * v) % self.p, self.bits)
        prod = self.sqr_uint(a)
        return self.reduce_mod_p(prod, (self.p - 1) ** 2)

    def sbox_pow5(self, x: Sequence[int]) -> List[int]:
        if _is_const_vec(x):
            return int_to_const_vec(pow(_const_vec_to_int(x), 5, self.p), self.bits)
        x2 = self.sqr_mod_p(x)
        x4 = self.sqr_mod_p(x2)
        return self.mul_mod_p(x4, x)

    def mds_layer(
        self,
        state: Sequence[Sequence[int]],
        mds: Sequence[Sequence[int]],
        rows_needed: Sequence[int] = (0, 1, 2),
    ) -> List[Optional[List[int]]]:
        """Fused windowed MDS multiplication: one mod-p reduction per needed output row."""
        # Precompute odd multiples ONCE per non-constant input lane (shared across rows!)
        # Only use windowing if multiple rows need this lane
        w = self.mds_window if len(rows_needed) > 1 else min(self.mds_window, 4)
        odd_tables: List[Optional[Dict[int, List[int]]]] = [None, None, None]
        const_vals: List[Optional[int]] = [None, None, None]
        for col in range(3):
            if _is_const_vec(state[col]):
                const_vals[col] = _const_vec_to_int(state[col])
            else:
                odd_tables[col] = self.precompute_odd_multiples(state[col], w)

        out: List[Optional[List[int]]] = [None, None, None]
        for r in rows_needed:
            const_acc = 0
            buckets: List[List[int]] = []
            max_val = 0
            for col in range(3):
                coeff = mds[r][col] % self.p
                if coeff == 0:
                    continue
                if const_vals[col] is not None:
                    const_acc = (const_acc + coeff * const_vals[col]) % self.p
                else:
                    terms = self._sliding_window_terms(coeff, w)
                    tbl = odd_tables[col]
                    assert tbl is not None
                    for shift, d in terms:
                        self._push_vec(buckets, tbl[d], shift)
                    max_val += coeff * (self.p - 1)
            if const_acc != 0:
                self._push_const(buckets, const_acc, 0)
                max_val += const_acc
            if max_val == 0:
                out[r] = int_to_const_vec(0, self.bits)
            elif not buckets:
                out[r] = int_to_const_vec(const_acc % self.p, self.bits)
            else:
                summed = self.compress_buckets(buckets, max_bits=max_val.bit_length())
                out[r] = self.reduce_mod_p(summed, max_val)
        return out


# ---------------------------------------------------------------------------
# Poseidon-Orchard CNF encoder
# ---------------------------------------------------------------------------

def encode_poseidon_instance(
    fc: FieldCircuit,
    rounds: int,
    bits: int,
    raw_rounds: Optional[int] = None,
    bypass_rounds: int = 0,
    fixed_rho: Optional[int] = None,
    fixed_input: Optional[Tuple[int, int]] = None,
    fixed_T: Optional[int] = None,
    input_mask_bits: Optional[int] = None,
) -> Dict[str, object]:
    """Encode a single Poseidon-Orchard evaluation H(nk, rho) -> digest_bits.

    Returns dict with input bit-vectors, digest bit-vector, and per-round stats.
    """
    p, rc, mds, cap_iv = ps.parameters_for_bits(bits)
    sched = ps.round_schedule(rounds, raw_rounds)
    cnf = fc.cnf
    round_stats: List[Dict[str, object]] = []

    if bypass_rounds == 2:
        if len(sched) < 2 or not (sched[0] == (0, True) and sched[1] == (1, True)):
            raise ValueError("--bypass-rounds 2 requires at least initial full rounds 0 and 1")
        line = ps.compute_two_round_bypass_line(0, bits=bits)
        T_vec = cnf.new_vec(fc.bits)
        fc.assert_lt_p(T_vec)
        if fixed_T is not None:
            cnf.assert_const_vec(T_vec, fixed_T)
        if input_mask_bits is not None and input_mask_bits < fc.bits:
            for i in range(input_mask_bits, fc.bits):
                cnf.add_clause(-T_vec[i])
        # Build s2(T) = s2_const + s2_lin * T mod p
        v0, c0 = cnf.num_vars, cnf.num_clauses
        w_lin = min(fc.mds_window, 4)
        odd_T = fc.precompute_odd_multiples(T_vec, w_lin)
        state: List[List[int]] = []
        for lane in range(3):
            coeff = line["s2_lin"][lane]
            cst = line["s2_const"][lane]
            bks: List[List[int]] = []
            max_v = cst
            if cst:
                fc._push_const(bks, cst, 0)
            if coeff:
                for shift, d in fc._sliding_window_terms(coeff, w_lin):
                    fc._push_vec(bks, odd_T[d], shift)
                max_v += coeff * (p - 1)
            summed = fc.compress_buckets(bks, max_bits=max(1, max_v.bit_length()))
            state.append(fc.reduce_mod_p(summed, max_v))
        round_stats.append({
            "stage": "bypass_r0_r1_line",
            "vars": cnf.num_vars - v0,
            "clauses": cnf.num_clauses - c0,
        })
        start_step = 2
        input_info = {"type": "bypass2_T", "T": T_vec, "line": line}
    elif bypass_rounds == 1:
        if len(sched) < 1 or sched[0] != (0, True):
            raise ValueError("--bypass-rounds 1 requires initial full round 0")
        u0_vec = cnf.new_vec(fc.bits)
        u1_vec = cnf.new_vec(fc.bits)
        fc.assert_lt_p(u0_vec)
        fc.assert_lt_p(u1_vec)
        if fixed_input is not None:
            u0_val = pow((fixed_input[0] + rc[0][0]) % p, 5, p)
            u1_val = pow((fixed_input[1] + rc[0][1]) % p, 5, p)
            cnf.assert_const_vec(u0_vec, u0_val)
            cnf.assert_const_vec(u1_vec, u1_val)
        elif fixed_rho is not None:
            u1_val = pow((fixed_rho + rc[0][1]) % p, 5, p)
            cnf.assert_const_vec(u1_vec, u1_val)
        if input_mask_bits is not None and input_mask_bits < fc.bits:
            for i in range(input_mask_bits, fc.bits):
                cnf.add_clause(-u0_vec[i])
        u2_val = pow((cap_iv + rc[0][2]) % p, 5, p)
        v0, c0 = cnf.num_vars, cnf.num_clauses
        rows = (0,) if len(sched) == 1 else (0, 1, 2)
        mds_out = fc.mds_layer([u0_vec, u1_vec, int_to_const_vec(u2_val, fc.bits)], mds, rows_needed=rows)
        state = [mds_out[0] or [], mds_out[1] or [], mds_out[2] or []]
        round_stats.append({
            "stage": "bypass_r0_mds",
            "vars": cnf.num_vars - v0,
            "clauses": cnf.num_clauses - c0,
        })
        start_step = 1
        input_info = {"type": "bypass1_u", "u0": u0_vec, "u1": u1_vec}
    else:
        nk_vec = cnf.new_vec(fc.bits)
        rho_vec = cnf.new_vec(fc.bits)
        fc.assert_lt_p(nk_vec)
        fc.assert_lt_p(rho_vec)
        if fixed_input is not None:
            cnf.assert_const_vec(nk_vec, fixed_input[0])
            cnf.assert_const_vec(rho_vec, fixed_input[1])
        elif fixed_rho is not None:
            cnf.assert_const_vec(rho_vec, fixed_rho)
        if input_mask_bits is not None and input_mask_bits < fc.bits:
            for i in range(input_mask_bits, fc.bits):
                cnf.add_clause(-nk_vec[i])
                if fixed_rho is None and fixed_input is None:
                    cnf.add_clause(-rho_vec[i])
        state = [nk_vec, rho_vec, int_to_const_vec(cap_iv, fc.bits)]
        start_step = 0
        input_info = {"type": "direct", "nk": nk_vec, "rho": rho_vec}

    # Execute remaining rounds
    total_steps = len(sched)
    for step in range(start_step, total_steps):
        rc_idx, is_full = sched[step]
        is_last = (step == total_steps - 1)
        v0, c0 = cnf.num_vars, cnf.num_clauses

        # 1. ARK
        state = [fc.add_const_mod_p(state[j], rc[rc_idx][j]) for j in range(3)]
        v_ark, c_ark = cnf.num_vars - v0, cnf.num_clauses - c0

        # 2. S-box
        v1, c1 = cnf.num_vars, cnf.num_clauses
        cols = (0, 1, 2) if is_full else (0,)
        for col in cols:
            state[col] = fc.sbox_pow5(state[col])
        v_sbox, c_sbox = cnf.num_vars - v1, cnf.num_clauses - c1

        # 3. MDS (last round only needs row 0 for digest!)
        v2, c2 = cnf.num_vars, cnf.num_clauses
        rows = (0,) if is_last else (0, 1, 2)
        mds_out = fc.mds_layer(state, mds, rows_needed=rows)
        state = [mds_out[0] or [], mds_out[1] or [], mds_out[2] or []]
        v_mds, c_mds = cnf.num_vars - v2, cnf.num_clauses - c2

        round_stats.append({
            "step": step,
            "rc_idx": rc_idx,
            "kind": "full" if is_full else "partial",
            "vars": cnf.num_vars - v0,
            "clauses": cnf.num_clauses - c0,
            "ark_vars": v_ark,
            "sbox_vars": v_sbox,
            "mds_vars": v_mds,
            "ark_clauses": c_ark,
            "sbox_clauses": c_sbox,
            "mds_clauses": c_mds,
        })

    return {
        "input": input_info,
        "digest": state[0],
        "round_stats": round_stats,
    }


def _vec_from_model(vec: Sequence[int], assign: Dict[int, bool]) -> int:
    val = 0
    for i, lit in enumerate(vec):
        if lit == CONST_TRUE:
            bit = True
        elif lit == CONST_FALSE:
            bit = False
        elif lit > 0:
            bit = assign.get(lit, False)
        else:
            bit = not assign.get(-lit, False)
        if bit:
            val |= 1 << i
    return val


def _extract_input_from_model(
    inp_info: Dict[str, object],
    assign: Dict[int, bool],
    bits: int,
) -> Tuple[int, int]:
    p, rc, _, _ = ps.parameters_for_bits(bits)
    inv5 = pow(5, -1, p - 1)
    kind = inp_info["type"]
    if kind == "direct":
        nk = _vec_from_model(inp_info["nk"], assign)
        rho = _vec_from_model(inp_info["rho"], assign)
        return nk, rho
    if kind == "bypass1_u":
        u0 = _vec_from_model(inp_info["u0"], assign)
        u1 = _vec_from_model(inp_info["u1"], assign)
        nk = (pow(u0, inv5, p) - rc[0][0]) % p
        rho = (pow(u1, inv5, p) - rc[0][1]) % p
        return nk, rho
    if kind == "bypass2_T":
        T = _vec_from_model(inp_info["T"], assign)
        return inp_info["line"]["recover_input"](T)
    raise ValueError(f"Unknown input type {kind}")


def run_cadical(cnf_path: Path, timeout: Optional[float] = None, extra_args: Sequence[str] = ()) -> Dict[str, object]:
    cmd = ["/usr/bin/cadical", str(cnf_path), *extra_args]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - t0
        timed_out = False
        stdout = proc.stdout
        rc = proc.returncode
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        timed_out = True
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        rc = -1

    status = "TIMEOUT" if timed_out else ("SAT" if rc == 10 else ("UNSAT" if rc == 20 else f"UNKNOWN({rc})"))
    assign: Dict[int, bool] = {}
    conflicts = None
    decisions = None
    propagations = None
    for line in stdout.splitlines():
        if line.startswith("v "):
            for tok in line[2:].split():
                v = int(tok)
                if v == 0:
                    continue
                assign[abs(v)] = v > 0
        elif line.startswith("c conflicts:"):
            parts = line.split()
            if len(parts) >= 3:
                try:
                    conflicts = int(parts[2])
                except ValueError:
                    pass
        elif line.startswith("c decisions:"):
            parts = line.split()
            if len(parts) >= 3:
                try:
                    decisions = int(parts[2])
                except ValueError:
                    pass
        elif line.startswith("c propagations:"):
            parts = line.split()
            if len(parts) >= 3:
                try:
                    propagations = int(parts[2])
                except ValueError:
                    pass

    return {
        "status": status,
        "returncode": rc,
        "elapsed_s": elapsed,
        "conflicts": conflicts,
        "decisions": decisions,
        "propagations": propagations,
        "assignment": assign,
    }


def generate_cnf(
    mode: str = "pair",
    rounds: int = 1,
    raw_rounds: Optional[int] = None,
    bits: int = 255,
    trunc_bits: Optional[int] = None,
    bypass_rounds: int = 0,
    out_path: Optional[Path] = None,
    count_only: bool = False,
    karatsuba_thresh: int = 48,
    fixed_x1: Tuple[int, int] = (1, 2),
    fix_rho: Optional[int] = None,
    input_mask_bits: Optional[int] = None,
) -> Dict[str, object]:
    p, _, _, _ = ps.parameters_for_bits(bits)
    k = bits if trunc_bits is None else trunc_bits
    if not 1 <= k <= bits:
        raise ValueError(f"trunc_bits={k} must be in 1..{bits}")

    t0 = time.perf_counter()
    cnf = CNFBuilder(out_path=out_path, count_only=count_only)
    fc = FieldCircuit(cnf, p=p, karatsuba_thresh=karatsuba_thresh)
    cnf.add_comment(
        f"Poseidon-Orchard bit-blasted CNF | mode={mode} bits={bits} "
        f"rounds={rounds} raw_rounds={raw_rounds} trunc_bits={k} bypass_rounds={bypass_rounds}"
    )

    x1_canon = (fixed_x1[0] % p, fixed_x1[1] % p)
    meta: Dict[str, object] = {
        "mode": mode,
        "rounds": rounds,
        "raw_rounds": raw_rounds,
        "bits": bits,
        "trunc_bits": k,
        "bypass_rounds": bypass_rounds,
        "karatsuba_thresh": karatsuba_thresh,
    }

    if mode == "eval":
        inst = encode_poseidon_instance(
            fc,
            rounds=rounds,
            bits=bits,
            raw_rounds=raw_rounds,
            bypass_rounds=bypass_rounds,
            fixed_input=None if bypass_rounds == 2 else x1_canon,
            fixed_T=x1_canon[0] if bypass_rounds == 2 else None,
        )
        meta["inst1"] = inst
        if bypass_rounds == 2:
            meta["eval_input"] = inst["input"]["line"]["recover_input"](x1_canon[0])
        else:
            meta["eval_input"] = x1_canon
        meta["expected_digest"] = ps.hash_two(
            meta["eval_input"][0], meta["eval_input"][1], rounds=rounds, bits=bits, raw_rounds=raw_rounds
        )
    elif mode == "fixed-target":
        # Choose concrete canonical x1, compute target digest y1, find x2 != x1 with H(x2) == y1 (mod 2^k)
        y1 = ps.hash_two(x1_canon[0], x1_canon[1], rounds=rounds, bits=bits, raw_rounds=raw_rounds)
        inst2 = encode_poseidon_instance(
            fc,
            rounds=rounds,
            bits=bits,
            raw_rounds=raw_rounds,
            bypass_rounds=bypass_rounds,
            fixed_rho=fix_rho,
            input_mask_bits=input_mask_bits,
        )
        # Digest equality on bottom k bits
        cnf.assert_const_vec(inst2["digest"][:k], y1 & ((1 << k) - 1))
        # Distinctness x2 != x1 (for bypass2, x1 is outside the line unless we check T; check if x1 is on line!)
        inp2 = inst2["input"]
        if inp2["type"] == "direct":
            cnf.assert_neq_vecs([
                (inp2["nk"], int_to_const_vec(x1_canon[0], bits)),
                (inp2["rho"], int_to_const_vec(x1_canon[1], bits)),
            ])
        elif inp2["type"] == "bypass1_u":
            _, rc, _, _ = ps.parameters_for_bits(bits)
            u1_0 = pow((x1_canon[0] + rc[0][0]) % p, 5, p)
            u1_1 = pow((x1_canon[1] + rc[0][1]) % p, 5, p)
            cnf.assert_neq_vecs([
                (inp2["u0"], int_to_const_vec(u1_0, bits)),
                (inp2["u1"], int_to_const_vec(u1_1, bits)),
            ])
        else:
            # Verify fixed_x1 is NOT on L^(0); if it happens to be, shift x1[0] by +1
            line = inp2["line"]
            # On line L^(0), v1[0] = const; almost certainly x1 is off-line.
            # Add guard: compute if x1 lies on L^(0), else automatically distinct for every T!
            _, rc, mds, cap_iv = ps.parameters_for_bits(bits)
            s1_x1 = ps.permute((x1_canon[0], x1_canon[1], cap_iv), raw_rounds=1, bits=bits)
            v1_0 = (s1_x1[0] + rc[1][0]) % p
            # If on line, exclude its T
            T_cand = pow((s1_x1[1] + rc[1][1]) % p, 5, p)
            if line["recover_input"](T_cand) == x1_canon:
                cnf.assert_neq_vecs([(inp2["T"], int_to_const_vec(T_cand, bits))])
        meta["fixed_x1"] = x1_canon
        meta["target_digest"] = y1
        meta["inst2"] = inst2
    elif mode == "pair":
        inst1 = encode_poseidon_instance(
            fc,
            rounds=rounds,
            bits=bits,
            raw_rounds=raw_rounds,
            bypass_rounds=bypass_rounds,
            fixed_rho=fix_rho,
            input_mask_bits=input_mask_bits,
        )
        inst2 = encode_poseidon_instance(
            fc,
            rounds=rounds,
            bits=bits,
            raw_rounds=raw_rounds,
            bypass_rounds=bypass_rounds,
            fixed_rho=fix_rho,
            input_mask_bits=input_mask_bits,
        )
        # Collision on bottom k bits of final_state[0]
        cnf.assert_eq_vec(inst1["digest"][:k], inst2["digest"][:k])
        # Distinct inputs x1 != x2
        inp1, inp2 = inst1["input"], inst2["input"]
        if inp1["type"] == "direct":
            cnf.assert_neq_vecs([(inp1["nk"], inp2["nk"]), (inp1["rho"], inp2["rho"])])
        elif inp1["type"] == "bypass1_u":
            cnf.assert_neq_vecs([(inp1["u0"], inp2["u0"]), (inp1["u1"], inp2["u1"])])
        else:
            cnf.assert_neq_vecs([(inp1["T"], inp2["T"])])
        meta["inst1"] = inst1
        meta["inst2"] = inst2
    else:
        raise ValueError(f"Unknown mode: {mode}")

    nvars, nclauses = cnf.close()
    gen_s = time.perf_counter() - t0
    meta["num_vars"] = nvars
    meta["num_clauses"] = nclauses
    meta["gen_elapsed_s"] = gen_s
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Bit-blasted Poseidon-Orchard DIMACS CNF generator & CaDiCaL runner")
    ap.add_argument("--mode", choices=("pair", "fixed-target", "eval"), default="pair")
    ap.add_argument("--rounds", type=int, default=1, help="Partial rounds R in official prefix schedule (4 full + R partial + 4 full)")
    ap.add_argument("--raw-rounds", type=int, default=None, help="If set, encode only first N full rounds (0..N-1) instead of prefix schedule")
    ap.add_argument("--bits", type=int, default=255, help="Prime field bit width (255 = exact Pallas)")
    ap.add_argument("--trunc-bits", type=int, default=None, help="Truncated digest bits k to match (default: full --bits)")
    ap.add_argument("--bypass-rounds", type=int, choices=(0, 1, 2), default=0, help="Exact algebraic front bypass (0=none, 1=R0 bijection, 2=R0+R1 1D line)")
    ap.add_argument("--karatsuba-thresh", type=int, default=48, help="Karatsuba cutoff width")
    ap.add_argument("--fix-rho", type=int, default=None, help="Fix rho input to a constant (for 1D scaling tests)")
    ap.add_argument("--input-mask-bits", type=int, default=None, help="Restrict free inputs to low M bits (for scaling tests)")
    ap.add_argument("--fixed-x1", type=str, default="1,2", help="Comma-separated nk,rho for fixed-target / eval modes")
    ap.add_argument("-o", "--out", type=Path, default=None, help="Output DIMACS CNF path")
    ap.add_argument("--count-only", action="store_true", help="Count exact (vars, clauses) without writing CNF")
    ap.add_argument("--solve", action="store_true", help="Run /usr/bin/cadical and verify any solution")
    ap.add_argument("--timeout", type=float, default=30.0, help="CaDiCaL timeout in seconds")
    ap.add_argument("--json", action="store_true", help="Print compact JSON summary")
    args = ap.parse_args()

    x1_parts = [int(x, 0) for x in args.fixed_x1.split(",")]
    fixed_x1 = (x1_parts[0], x1_parts[1])

    tmp_path: Optional[Path] = None
    out_path = args.out
    if args.solve and out_path is None:
        fd, name = tempfile.mkstemp(prefix="poseidon_cnf_", suffix=".cnf")
        os.close(fd)
        tmp_path = Path(name)
        out_path = tmp_path

    try:
        meta = generate_cnf(
            mode=args.mode,
            rounds=args.rounds,
            raw_rounds=args.raw_rounds,
            bits=args.bits,
            trunc_bits=args.trunc_bits,
            bypass_rounds=args.bypass_rounds,
            out_path=out_path,
            count_only=args.count_only and not args.solve,
            karatsuba_thresh=args.karatsuba_thresh,
            fixed_x1=fixed_x1,
            fix_rho=args.fix_rho,
            input_mask_bits=args.input_mask_bits,
        )

        summary: Dict[str, object] = {
            "mode": meta["mode"],
            "rounds": meta["rounds"],
            "raw_rounds": meta["raw_rounds"],
            "bits": meta["bits"],
            "trunc_bits": meta["trunc_bits"],
            "bypass_rounds": meta["bypass_rounds"],
            "num_vars": meta["num_vars"],
            "num_clauses": meta["num_clauses"],
            "gen_elapsed_s": round(meta["gen_elapsed_s"], 4),
            "round_stats": (meta.get("inst1") or meta.get("inst2"))["round_stats"],
        }
        if out_path is not None and out_path.exists():
            summary["cnf_bytes"] = out_path.stat().st_size

        if args.solve:
            assert out_path is not None
            res = run_cadical(out_path, timeout=args.timeout)
            summary["solver"] = {
                "status": res["status"],
                "elapsed_s": round(res["elapsed_s"], 4),
                "conflicts": res["conflicts"],
                "decisions": res["decisions"],
                "propagations": res["propagations"],
            }
            if res["status"] == "SAT":
                assign = res["assignment"]
                k = meta["trunc_bits"]
                mask = (1 << k) - 1
                if args.mode == "eval":
                    got = _vec_from_model(meta["inst1"]["digest"], assign)
                    exp = meta["expected_digest"]
                    ok = got == exp
                    summary["verified"] = ok
                    summary["digest_hex"] = hex(got)
                    if not ok:
                        raise RuntimeError(f"EVAL MISMATCH! got={hex(got)} exp={hex(exp)}")
                elif args.mode == "fixed-target":
                    x1 = meta["fixed_x1"]
                    x2 = _extract_input_from_model(meta["inst2"]["input"], assign, args.bits)
                    h1 = ps.hash_two(x1[0], x1[1], rounds=args.rounds, bits=args.bits, raw_rounds=args.raw_rounds)
                    h2 = ps.hash_two(x2[0], x2[1], rounds=args.rounds, bits=args.bits, raw_rounds=args.raw_rounds)
                    ok = (x1 != x2) and ((h1 & mask) == (h2 & mask))
                    summary["verified"] = ok
                    summary["x1"] = [hex(x1[0]), hex(x1[1])]
                    summary["x2"] = [hex(x2[0]), hex(x2[1])]
                    summary["h1"] = hex(h1)
                    summary["h2"] = hex(h2)
                    if not ok:
                        raise RuntimeError("FIXED-TARGET COLLISION VERIFICATION FAILED!")
                elif args.mode == "pair":
                    x1 = _extract_input_from_model(meta["inst1"]["input"], assign, args.bits)
                    x2 = _extract_input_from_model(meta["inst2"]["input"], assign, args.bits)
                    h1 = ps.hash_two(x1[0], x1[1], rounds=args.rounds, bits=args.bits, raw_rounds=args.raw_rounds)
                    h2 = ps.hash_two(x2[0], x2[1], rounds=args.rounds, bits=args.bits, raw_rounds=args.raw_rounds)
                    ok = (x1 != x2) and ((h1 & mask) == (h2 & mask))
                    summary["verified"] = ok
                    summary["x1"] = [hex(x1[0]), hex(x1[1])]
                    summary["x2"] = [hex(x2[0]), hex(x2[1])]
                    summary["h1"] = hex(h1)
                    summary["h2"] = hex(h2)
                    if not ok:
                        raise RuntimeError("PAIR COLLISION VERIFICATION FAILED!")

        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"Poseidon-Orchard CNF: mode={summary['mode']} bits={summary['bits']} "
                f"rounds={summary['rounds']} raw_rounds={summary['raw_rounds']} "
                f"trunc={summary['trunc_bits']} bypass={summary['bypass_rounds']}"
            )
            print(
                f"  vars={summary['num_vars']:,}  clauses={summary['num_clauses']:,}  "
                f"gen={summary['gen_elapsed_s']:.3f}s"
            )
            if "solver" in summary:
                sv = summary["solver"]
                print(
                    f"  cadical: status={sv['status']} time={sv['elapsed_s']:.4f}s "
                    f"conflicts={sv['conflicts']} decisions={sv['decisions']} "
                    f"props={sv['propagations']} verified={summary.get('verified')}"
                )
        return 0
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
