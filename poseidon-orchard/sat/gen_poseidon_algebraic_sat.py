#!/usr/bin/env python3
"""Encoding 2: Structural & Algebraic-SAT CNF generator + CaDiCaL optimizer for
Poseidon-Orchard (poseidon-orchard-r*-prefix-v1, R = 0..26+).

Implements four genuine DIMACS CNF structural encodings solved via /usr/bin/cadical
with UNSAT-certified exact optimality:
  1. active-sbox      : Truncated-differential / active-S-box collision trail SAT
                        with exact 3x3 MDS branch number (B=4) and verified Orchard
                        Pallas MDS partial-round subspace-trail constraints (V_1).
  2. rebound          : Inside-out / rebound collision SAT optimizing contiguous
                        inbound phase under DOF budget to minimize outbound active
                        S-boxes and outbound zero-forcing conditions.
  3. algebraic-degree : Exact symbolic monomial-degree & subspace-bypass SAT over
                        order-encoded log5-degrees (bijection bypass, homogeneous
                        line linearization, partial-round subspace V_1 skip, DOF
                        conservation), both for official Orchard (4+R+4) and
                        counterfactual ablations (2+R+4, free-start 3-DOF).
  4. gb-partition     : Multivariate Groebner-basis / FreeLunch auxiliary-variable
                        cut-selection SAT minimizing Macaulay degree & Bezout bound,
                        paired with exact orchard-field-ram-v2 (omega=2.8) and
                        hashsmash-orchard-tm-v1 score evaluation across all attack
                        families vs the live Yukon Pareto frontier (R=22: 123.81,
                        R=23: 126.23).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import poseidon_spec as ps


# ---------------------------------------------------------------------------
# Lightweight DIMACS CNF Builder with Sinz Sequential Counter
# ---------------------------------------------------------------------------

class StructCNF:
    def __init__(self) -> None:
        self.num_vars = 0
        self.clauses: List[Tuple[int, ...]] = []
        self.comments: List[str] = []

    def new_var(self) -> int:
        self.num_vars += 1
        return self.num_vars

    def add(self, *lits: int) -> None:
        self.clauses.append(tuple(lits))

    def comment(self, msg: str) -> None:
        self.comments.append(msg)

    def iff(self, a: int, b: int) -> None:
        self.add(-a, b)
        self.add(a, -b)

    def implies(self, a: int, b: int) -> None:
        self.add(-a, b)

    def gate_and(self, a: int, b: int) -> int:
        z = self.new_var()
        self.add(-z, a)
        self.add(-z, b)
        self.add(z, -a, -b)
        return z

    def gate_or(self, lits: Sequence[int]) -> int:
        z = self.new_var()
        for l in lits:
            self.add(z, -l)
        self.add(-z, *lits)
        return z

    def at_most_k(self, lits: Sequence[int], k: int) -> None:
        """Exact Sinz (2005) sequential counter encoding sum(lits) <= k."""
        n = len(lits)
        if k < 0:
            self.add()  # empty clause (UNSAT)
            return
        if k >= n:
            return
        if k == 0:
            for x in lits:
                self.add(-x)
            return
        # s[i][j] (0 <= i < n-1, 0 <= j < k): at least j+1 of lits[0..i] are true
        s = [[self.new_var() for _ in range(k)] for _ in range(n - 1)]
        # i = 0
        self.add(-lits[0], s[0][0])
        for j in range(1, k):
            self.add(-s[0][j])
        # 1 <= i <= n-2
        for i in range(1, n - 1):
            self.add(-lits[i], s[i][0])
            self.add(-s[i - 1][0], s[i][0])
            for j in range(1, k):
                self.add(-lits[i], -s[i - 1][j - 1], s[i][j])
                self.add(-s[i - 1][j], s[i][j])
            self.add(-lits[i], -s[i - 1][k - 1])
        # i = n-1
        self.add(-lits[n - 1], -s[n - 2][k - 1])

    def write_dimacs(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="ascii") as fh:
            for c in self.comments:
                fh.write(f"c {c}\n")
            fh.write(f"p cnf {self.num_vars} {len(self.clauses)}\n")
            for cl in self.clauses:
                if not cl:
                    fh.write("0\n")
                else:
                    fh.write(" ".join(str(x) for x in cl) + " 0\n")

    def solve_cadical(self, save_path: Optional[Path] = None, timeout: float = 30.0) -> Dict[str, Any]:
        tmp_path: Optional[Path] = None
        if save_path is None:
            fd, name = tempfile.mkstemp(prefix="poseidon_struct_", suffix=".cnf")
            os.close(fd)
            tmp_path = Path(name)
            cnf_path = tmp_path
        else:
            cnf_path = save_path
        try:
            self.write_dimacs(cnf_path)
            t0 = time.perf_counter()
            proc = subprocess.run(
                ["/usr/bin/cadical", str(cnf_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            elapsed = time.perf_counter() - t0
            status = "SAT" if proc.returncode == 10 else ("UNSAT" if proc.returncode == 20 else f"ERR({proc.returncode})")
            assign: Dict[int, bool] = {}
            conflicts = 0
            decisions = 0
            for line in proc.stdout.splitlines():
                if line.startswith("v "):
                    for tok in line[2:].split():
                        v = int(tok)
                        if v != 0:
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
            return {
                "status": status,
                "vars": self.num_vars,
                "clauses": len(self.clauses),
                "elapsed_s": elapsed,
                "conflicts": conflicts,
                "decisions": decisions,
                "assign": assign,
            }
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()


def _schedule_flags(partial_rounds: int, init_full: int = 4, final_full: int = 4) -> List[bool]:
    """Return list of is_full booleans for each round 0..N-1."""
    return [True] * init_full + [False] * partial_rounds + [True] * final_full


# ---------------------------------------------------------------------------
# Sub-Model 1: Exact Truncated-Differential / Active-S-Box Collision Trail SAT
# ---------------------------------------------------------------------------

def build_active_sbox_cnf(
    partial_rounds: int,
    max_active: int,
    init_full: int = 4,
    final_full: int = 4,
    include_subspace_constraints: bool = True,
) -> Tuple[StructCNF, Dict[str, Any]]:
    """Build DIMACS CNF asking whether a non-zero collision trail exists with
    <= max_active active S-boxes under exact Orchard 3x3 MDS (branch number 4)
    and verified partial-round subspace-trail V_1 constraints."""
    is_full = _schedule_flags(partial_rounds, init_full, final_full)
    N = len(is_full)
    cnf = StructCNF()
    cnf.comment(
        f"Poseidon-Orchard Active-S-Box Collision Trail CNF | "
        f"R_F_in={init_full} R_P={partial_rounds} R_F_out={final_full} bound<={max_active}"
    )

    # a[r][j]: lane j is active (Delta != 0) entering round r (r=N is post-final-MDS output)
    a = [[cnf.new_var() for _ in range(3)] for _ in range(N + 1)]

    # 1. Input boundary: ConstantLength<2> has fixed capacity lane 2 (Delta_2 = 0), x1 != x2
    cnf.add(-a[0][2])
    cnf.add(a[0][0], a[0][1])

    # 2. Output boundary: collision on digest = lane 0 (Delta_0 = 0), bijection => nonzero output diff
    cnf.add(-a[N][0])
    cnf.add(a[N][1], a[N][2])

    # 3. Exact 3x3 MDS branch number B(M) = 4 on every round r = 0..N-1
    # Non-zero trail => sum_{j=0..2} a[r][j] + sum_{j=0..2} a[r+1][j] >= 4
    # Equivalently, at most 2 of the 6 bits can be 0 => every 3-subset has >= 1 true bit (20 ternary clauses)
    for r in range(N):
        six = [a[r][0], a[r][1], a[r][2], a[r + 1][0], a[r + 1][1], a[r + 1][2]]
        for i in range(6):
            for j in range(i + 1, 6):
                for k in range(j + 1, 6):
                    cnf.add(six[i], six[j], six[k])

    # 4. Exact Orchard-MDS partial-round subspace-trail V_1 constraints:
    # Verified on halo2_poseidon 0.2.0 Orchard Pallas MDS matrix M:
    #   Unique 1D subspace V_1 = span(v) with v[0]=0, (M*v)[0]=0 has:
    #     v=[0,1,1], M*v=[0,1,1], M^2*v=[1,1,1], M^-1*v=[1,1,1] (nonzero patterns).
    # Therefore:
    #   (a) No 3 consecutive partial rounds can all have lane 0 inactive.
    #   (b) If partial rounds r and r+1 BOTH have lane 0 inactive, then state r lies
    #       in V_1\{0}, forcing:
    #         a[r][1]=a[r][2]=a[r+1][1]=a[r+1][2]=1,
    #         a[r+2][0]=a[r+2][1]=a[r+2][2]=1 (since M^2*v has pattern [1,1,1]),
    #         and if r >= 1: a[r-1][0]=a[r-1][1]=a[r-1][2]=1 (since M^-1*v has [1,1,1]
    #         and S-box bijection preserves zero/nonzero support!).
    if include_subspace_constraints:
        for r in range(N):
            if not is_full[r]:
                # 3 consecutive partial rounds
                if r + 2 < N and (not is_full[r + 1]) and (not is_full[r + 2]):
                    cnf.add(a[r][0], a[r + 1][0], a[r + 2][0])
                # 2 consecutive partial rounds -> state r in V_1\{0}
                if r + 1 < N and (not is_full[r + 1]):
                    trig = (a[r][0], a[r + 1][0])  # (~a[r][0] & ~a[r+1][0]) => ...
                    cnf.add(*trig, a[r][1])
                    cnf.add(*trig, a[r][2])
                    cnf.add(*trig, a[r + 1][1])
                    cnf.add(*trig, a[r + 1][2])
                    if r + 2 <= N:
                        cnf.add(*trig, a[r + 2][0])
                        cnf.add(*trig, a[r + 2][1])
                        cnf.add(*trig, a[r + 2][2])
                    if r - 1 >= 0:
                        cnf.add(*trig, a[r - 1][0])
                        cnf.add(*trig, a[r - 1][1])
                        cnf.add(*trig, a[r - 1][2])

    # 5. Active S-box list & exact Sinz sequential counter <= max_active
    sbox_lits: List[int] = []
    for r in range(N):
        if is_full[r]:
            sbox_lits.extend(a[r])
        else:
            sbox_lits.append(a[r][0])
    cnf.at_most_k(sbox_lits, max_active)

    return cnf, {"a": a, "is_full": is_full, "sbox_lits": sbox_lits}


def solve_min_active_sboxes(
    partial_rounds: int,
    init_full: int = 4,
    final_full: int = 4,
    save_opt_cnf: Optional[Path] = None,
) -> Dict[str, Any]:
    """Find UNSAT-certified exact minimum active S-boxes via CaDiCaL binary search."""
    is_full = _schedule_flags(partial_rounds, init_full, final_full)
    max_possible = sum(3 if f else 1 for f in is_full)

    lo, hi = 1, max_possible
    best_sat: Optional[Dict[str, Any]] = None
    best_vars: Optional[Dict[str, Any]] = None
    total_solve_s = 0.0
    sat_calls = 0

    while lo < hi:
        mid = (lo + hi) // 2
        cnf, vmap = build_active_sbox_cnf(partial_rounds, mid, init_full, final_full)
        res = cnf.solve_cadical()
        total_solve_s += res["elapsed_s"]
        sat_calls += 1
        if res["status"] == "SAT":
            hi = mid
            best_sat = res
            best_vars = vmap
        else:
            assert res["status"] == "UNSAT"
            lo = mid + 1

    # Explicitly confirm UNSAT at lo - 1 and SAT at lo (and optionally save optimal CNF)
    cnf_sat, vmap_sat = build_active_sbox_cnf(partial_rounds, lo, init_full, final_full)
    res_sat = cnf_sat.solve_cadical(save_path=save_opt_cnf)
    assert res_sat["status"] == "SAT"
    cnf_unsat, _ = build_active_sbox_cnf(partial_rounds, lo - 1, init_full, final_full)
    res_unsat = cnf_unsat.solve_cadical()
    assert res_unsat["status"] == "UNSAT"
    total_solve_s += res_sat["elapsed_s"] + res_unsat["elapsed_s"]
    sat_calls += 2

    # Decode trail
    assign = res_sat["assign"]
    trail = []
    active_count = 0
    for r in range(len(is_full) + 1):
        pat = [1 if assign.get(vmap_sat["a"][r][j], False) else 0 for j in range(3)]
        if r < len(is_full):
            s_act = sum(pat) if is_full[r] else pat[0]
            active_count += s_act
            trail.append({"round": r, "kind": "F" if is_full[r] else "P", "state": pat, "active_sboxes": s_act})
        else:
            trail.append({"round": r, "kind": "OUT", "state": pat, "active_sboxes": 0})
    assert active_count <= lo

    # Exact differential probability bound: MDP(x^5 over F_P) = 4/P ~ 2^-252
    diff_cost_log2 = active_count * (math.log2(ps.PALLAS_P) - 2.0)

    return {
        "partial_rounds": partial_rounds,
        "total_rounds": len(is_full),
        "min_active_sboxes": active_count,
        "unsat_bound_certified": lo - 1,
        "exact_diff_prob_neg_log2": round(diff_cost_log2, 2),
        "cnf_vars": res_sat["vars"],
        "cnf_clauses": res_sat["clauses"],
        "unsat_conflicts": res_unsat["conflicts"],
        "sat_calls": sat_calls,
        "total_solve_s": round(total_solve_s, 4),
        "trail": trail,
    }


# ---------------------------------------------------------------------------
# Sub-Model 2: Rebound / Inside-Out Truncated-Differential Collision SAT
# ---------------------------------------------------------------------------

def build_rebound_cnf(
    partial_rounds: int,
    max_outbound_sboxes: int,
    max_inbound_sboxes: int = 6,
    init_full: int = 4,
    final_full: int = 4,
) -> Tuple[StructCNF, Dict[str, Any]]:
    """Build DIMACS CNF for rebound collision attack:
    - Choose a contiguous inbound window [L..U] containing <= max_inbound_sboxes active S-boxes
      (in Poseidon t=3, fixed-diff inbound has <= 3 state DOF; generous free-diff inbound has <= 6 DOF).
    - Satisfy exact MDS branch-number + Orchard V_1 subspace-trail constraints across all rounds.
    - Minimize total OUTBOUND active S-boxes <= max_outbound_sboxes.
    """
    cnf, base = build_active_sbox_cnf(
        partial_rounds,
        max_active=3 * (partial_rounds + init_full + final_full),  # unconstrained total
        init_full=init_full,
        final_full=final_full,
        include_subspace_constraints=True,
    )
    a = base["a"]
    is_full = base["is_full"]
    N = len(is_full)
    cnf.comment(f"Rebound overlay: max_inbound_sboxes={max_inbound_sboxes}, max_outbound_sboxes={max_outbound_sboxes}")

    # Contiguous inbound indicator: inb[r] <-> started[r] & ~ended[r]
    started = [cnf.new_var() for _ in range(N)]
    ended = [cnf.new_var() for _ in range(N)]
    inb = [cnf.new_var() for _ in range(N)]
    for r in range(N - 1):
        cnf.implies(started[r], started[r + 1])
        cnf.implies(ended[r], ended[r + 1])
    for r in range(N):
        cnf.implies(ended[r], started[r])
        # inb[r] <-> started[r] & ~ended[r]
        cnf.add(-inb[r], started[r])
        cnf.add(-inb[r], -ended[r])
        cnf.add(inb[r], -started[r], ended[r])

    inb_sboxes: List[int] = []
    out_sboxes: List[int] = []
    for r in range(N):
        cols = (0, 1, 2) if is_full[r] else (0,)
        for j in cols:
            in_act = cnf.gate_and(a[r][j], inb[r])
            out_act = cnf.gate_and(a[r][j], -inb[r])
            inb_sboxes.append(in_act)
            out_sboxes.append(out_act)

    cnf.at_most_k(inb_sboxes, max_inbound_sboxes)
    cnf.at_most_k(out_sboxes, max_outbound_sboxes)
    return cnf, {"a": a, "inb": inb, "is_full": is_full, "inb_sboxes": inb_sboxes, "out_sboxes": out_sboxes}


def solve_min_rebound(
    partial_rounds: int,
    max_inbound_sboxes: int = 6,
    init_full: int = 4,
    final_full: int = 4,
) -> Dict[str, Any]:
    is_full = _schedule_flags(partial_rounds, init_full, final_full)
    max_possible = sum(3 if f else 1 for f in is_full)
    lo, hi = 0, max_possible
    total_s = 0.0
    while lo < hi:
        mid = (lo + hi) // 2
        cnf, _ = build_rebound_cnf(partial_rounds, mid, max_inbound_sboxes, init_full, final_full)
        res = cnf.solve_cadical()
        total_s += res["elapsed_s"]
        if res["status"] == "SAT":
            hi = mid
        else:
            assert res["status"] == "UNSAT"
            lo = mid + 1

    cnf_sat, vmap = build_rebound_cnf(partial_rounds, lo, max_inbound_sboxes, init_full, final_full)
    res_sat = cnf_sat.solve_cadical()
    assert res_sat["status"] == "SAT"
    if lo > 0:
        cnf_unsat, _ = build_rebound_cnf(partial_rounds, lo - 1, max_inbound_sboxes, init_full, final_full)
        res_unsat = cnf_unsat.solve_cadical()
        assert res_unsat["status"] == "UNSAT"
        unsat_conf = res_unsat["conflicts"]
    else:
        unsat_conf = 0

    assign = res_sat["assign"]
    inb_rounds = [r for r in range(len(is_full)) if assign.get(vmap["inb"][r], False)]
    inb_act = sum(1 for v in vmap["inb_sboxes"] if assign.get(v, False))
    out_act = sum(1 for v in vmap["out_sboxes"] if assign.get(v, False))

    # Also compute exact outbound truncated-differential zero-forcing events:
    # For any outbound round r (inb[r] == 0), a zero output coordinate a[r+1][j] == 0
    # after MDS (not preserved linearly by a 2-round V_1 partial skip) requires a random
    # linear combination of active S-box outputs to vanish -> probability P^-1 ~ 2^-254!
    trail_states = [[1 if assign.get(vmap["a"][r][j], False) else 0 for j in range(3)] for r in range(len(is_full) + 1)]
    inb_set = set(inb_rounds)
    out_zero_forces = 0
    for r in range(len(is_full)):
        if r in inb_set:
            continue
        # If round r is partial and a[r][0]==0 and a[r+1][0]==0, lane 0 stays 0 linearly via V_1 (free!)
        is_v1_linear = (not is_full[r]) and (trail_states[r][0] == 0) and (trail_states[r + 1][0] == 0)
        for j in range(3):
            if trail_states[r + 1][j] == 0:
                if is_v1_linear and j == 0:
                    continue  # preserved linearly on V_1 without S-box activation
                out_zero_forces += 1
    out_exact_diff_bits = out_act * (math.log2(ps.PALLAS_P) - 2.0)
    out_trunc_diff_bits = out_zero_forces * math.log2(ps.PALLAS_P)

    return {
        "partial_rounds": partial_rounds,
        "max_inbound_dof": max_inbound_sboxes,
        "min_outbound_sboxes": out_act,
        "inbound_sboxes_used": inb_act,
        "inbound_window": [min(inb_rounds), max(inb_rounds)] if inb_rounds else [],
        "outbound_exact_diff_log2": round(out_exact_diff_bits, 2),
        "outbound_zero_forces": out_zero_forces,
        "outbound_trunc_diff_log2": round(out_trunc_diff_bits, 2),
        "cnf_vars": res_sat["vars"],
        "cnf_clauses": res_sat["clauses"],
        "unsat_conflicts": unsat_conf,
        "total_solve_s": round(total_s + res_sat["elapsed_s"], 4),
    }


def build_trunc_rebound_cnf(
    partial_rounds: int,
    max_outbound_zero_forces: int,
    max_inbound_sboxes: int = 6,
    init_full: int = 4,
    final_full: int = 4,
) -> Tuple[StructCNF, Dict[str, Any]]:
    """Truncated-differential rebound SAT: directly minimize the number of uncontrolled
    outbound zero-forcing field conditions (each costing P^-1 ~ 2^-254) across all
    possible contiguous inbound windows within DOF budget <= max_inbound_sboxes.

    An outbound transition at round r forces a zero condition when:
      - Going forward from inbound (r > U): output lane j has a[r+1][j] == 0, EXCEPT
        when round r is partial and a[r][0]==0 and a[r+1][0]==0 (linearly preserved by V_1).
      - Going backward from inbound (r < L): input lane j has a[r][j] == 0, EXCEPT
        when round r is partial and a[r][0]==0 and a[r+1][0]==0 (linearly preserved by V_1).
    """
    cnf, base = build_active_sbox_cnf(
        partial_rounds,
        max_active=3 * (partial_rounds + init_full + final_full),
        init_full=init_full,
        final_full=final_full,
        include_subspace_constraints=True,
    )
    a = base["a"]
    is_full = base["is_full"]
    N = len(is_full)
    cnf.comment(
        f"Truncated-Differential Rebound CNF | max_inbound={max_inbound_sboxes} "
        f"max_outbound_zero_forces={max_outbound_zero_forces}"
    )

    # Contiguous inbound [L..U]:
    #   before_inb[r] = ~started[r]    (outbound backward: r < L)
    #   inb[r]        = started[r] & ~ended[r]
    #   after_inb[r]  = ended[r]       (outbound forward:  r > U)
    started = [cnf.new_var() for _ in range(N)]
    ended = [cnf.new_var() for _ in range(N)]
    inb = [cnf.new_var() for _ in range(N)]
    for r in range(N - 1):
        cnf.implies(started[r], started[r + 1])
        cnf.implies(ended[r], ended[r + 1])
    for r in range(N):
        cnf.implies(ended[r], started[r])
        cnf.add(-inb[r], started[r])
        cnf.add(-inb[r], -ended[r])
        cnf.add(inb[r], -started[r], ended[r])

    # Inbound DOF budget <= max_inbound_sboxes
    inb_sboxes: List[int] = []
    for r in range(N):
        cols = (0, 1, 2) if is_full[r] else (0,)
        for j in cols:
            inb_sboxes.append(cnf.gate_and(a[r][j], inb[r]))
    cnf.at_most_k(inb_sboxes, max_inbound_sboxes)

    # Outbound zero-forcing events (each costs log2(P) = 254 bits!)
    zf_lits: List[int] = []
    for r in range(N):
        # V_1 linear preservation indicator for partial round r: (~a[r][0] & ~a[r+1][0])
        v1_lin = cnf.gate_and(-a[r][0], -a[r + 1][0]) if (not is_full[r]) else None
        # Forward outbound (r > U => ended[r] == 1): zero in a[r+1][j]
        for j in range(3):
            if v1_lin is not None and j == 0:
                # only charged if NOT v1_lin (impossible when ~a[r+1][0] and ~a[r][0], so only when a[r][0] & ~a[r+1][0])
                cond = cnf.gate_and(ended[r], cnf.gate_and(a[r][0], -a[r + 1][0]))
            else:
                cond = cnf.gate_and(ended[r], -a[r + 1][j])
            zf_lits.append(cond)
        # Backward outbound (r < L => ~started[r] == 1): zero in a[r][j]
        for j in range(3):
            if v1_lin is not None and j == 0:
                cond = cnf.gate_and(-started[r], cnf.gate_and(a[r + 1][0], -a[r][0]))
            else:
                cond = cnf.gate_and(-started[r], -a[r][j])
            zf_lits.append(cond)

    cnf.at_most_k(zf_lits, max_outbound_zero_forces)
    return cnf, {"a": a, "inb": inb, "started": started, "ended": ended, "zf_lits": zf_lits, "is_full": is_full}


def solve_min_trunc_rebound(partial_rounds: int, max_inbound_sboxes: int = 6) -> Dict[str, Any]:
    lo, hi = 0, 8
    total_s = 0.0
    while lo < hi:
        mid = (lo + hi) // 2
        cnf, _ = build_trunc_rebound_cnf(partial_rounds, mid, max_inbound_sboxes)
        res = cnf.solve_cadical()
        total_s += res["elapsed_s"]
        if res["status"] == "SAT":
            hi = mid
        else:
            assert res["status"] == "UNSAT"
            lo = mid + 1
    cnf_sat, vmap = build_trunc_rebound_cnf(partial_rounds, lo, max_inbound_sboxes)
    res_sat = cnf_sat.solve_cadical()
    assert res_sat["status"] == "SAT"
    unsat_conf = 0
    if lo > 0:
        cnf_unsat, _ = build_trunc_rebound_cnf(partial_rounds, lo - 1, max_inbound_sboxes)
        res_unsat = cnf_unsat.solve_cadical()
        assert res_unsat["status"] == "UNSAT"
        unsat_conf = res_unsat["conflicts"]
    assign = res_sat["assign"]
    inb_rounds = [r for r in range(len(vmap["is_full"])) if assign.get(vmap["inb"][r], False)]
    return {
        "partial_rounds": partial_rounds,
        "min_outbound_zero_forces": lo,
        "trunc_rebound_cost_log2": round(lo * math.log2(ps.PALLAS_P), 2),
        "inbound_window": [min(inb_rounds), max(inb_rounds)] if inb_rounds else [],
        "unsat_certified_zf": lo - 1,
        "unsat_conflicts": unsat_conf,
        "cnf_vars": res_sat["vars"],
        "cnf_clauses": res_sat["clauses"],
        "total_solve_s": round(total_s + res_sat["elapsed_s"], 4),
    }


def solve_mitm_inside_out_bezout(partial_rounds: int, init_full: int = 4, final_full: int = 4) -> Dict[str, Any]:
    """Exhaustive check across ALL inside-out / MitM anchor rounds m = 0..N-1:
    Compares Bezout degree exponent (base 5) of every feasible (anchor m, mid_dim d)
    polynomial system against forward 1D bypass (5^{R+6})."""
    N = init_full + partial_rounds + final_full
    # Anchor at m = 0 (forward 1D bypass): 1 var, 1 eq, Bezout = 5^{R+6}
    # Anchor at m = N (backward 1D bypass): 1 var, 1 eq, Bezout = 5^{R+7}
    # Anchor at interior round m in [1..N-1] with d_mid = 2 (required to satisfy BOTH
    # input capacity state_0[2]=2^65 AND output digest=y*, since d_mid=1 is overdetermined!):
    #   - If m is inside partial rounds (init_full <= m < init_full + R), fixing lane 0 = const
    #     skips 1 partial round (NOT 2, because 2D {x_0=0} is not M-invariant; V_1 is only 1D!),
    #     so forward eq has deg 5^{(N - m) - 1} in the 2 vars, while connecting back to Round 0
    #     across rounds 1..m-1 (after R0 bijection) imposes a curve constraint of deg 5^{m - 1}!
    #     Eliminating to (u_0, u_1) yields 2 eqs of degs (5^{m-1}, 5^{(m-1) + (N-m-1)}) = (5^{m-1}, 5^{N-2})
    #     => Bezout exponent = (m - 1) + (N - 2) = N + m - 3 >= N + 1 = R + 9 (for m >= 4)!
    #   - If m is in initial full rounds (1 <= m < init_full): fixing 1 coord at round m skips
    #     1 S-box out of 3 (still full degree 5 on remaining 2 lanes) -> no round skipped!
    #     Bezout >= 5^{(m-1) + (N-1)} = 5^{N + m - 2}.
    best_interior = None
    for m in range(1, N):
        is_part = init_full <= m < init_full + partial_rounds
        skip = 1 if is_part else 0
        # Backward constraint degree exp from R0 bijection (round 0 free) to round m: m - 1
        bwd_exp = max(0, m - 1)
        # Forward equation degree exp in (u_0, u_1): bwd_exp + (N - m - skip) = N - 1 - skip
        fwd_exp = bwd_exp + (N - m - skip)
        bez_exp = bwd_exp + fwd_exp
        cand = {
            "anchor_round": m,
            "is_partial_anchor": is_part,
            "skipped_rounds": skip,
            "eq1_deg_exp": bwd_exp,
            "eq2_deg_exp": fwd_exp,
            "bezout_exp_base5": bez_exp,
        }
        if best_interior is None or bez_exp < best_interior["bezout_exp_base5"]:
            best_interior = cand
    return {
        "partial_rounds": partial_rounds,
        "forward_1d_bezout_exp": partial_rounds + 6,
        "backward_1d_bezout_exp": partial_rounds + 7,
        "best_interior_mitm_2d": best_interior,
        "strictly_worse_than_fwd_1d": best_interior["bezout_exp_base5"] > partial_rounds + 6,
    }


# ---------------------------------------------------------------------------
# Sub-Model 3: Exact Symbolic Algebraic-Degree & Subspace-Bypass SAT
# ---------------------------------------------------------------------------

def build_algebraic_degree_cnf(
    partial_rounds: int,
    max_deg_exp: int,
    direction: str = "forward",
    init_full: int = 4,
    final_full: int = 4,
    input_dof: int = 2,
) -> Tuple[StructCNF, Dict[str, Any]]:
    """Order-encoded symbolic algebraic degree & subspace-bypass SAT model.

    Tracks per-round, per-lane degree exponent e in {-inf (const), 0 (linear 5^0),
    1 (5^1), ..., E_max} via monotone Boolean variables:
      in_ge[r][j][e]  = 1 iff deg(state entering round r S-box, lane j) >= 5^e
      out_ge[r][j][e] = 1 iff deg(state leaving  round r S-box, lane j) >= 5^e
      mds_ge[r][j][e] = 1 iff deg(state leaving  round r MDS,   lane j) >= 5^e
    (In backward mode, rounds are traversed N-1 down to 0, where MDS^{-1} precedes
    SBOX^{-1}; so round 0 in backward traversal starts AFTER MDS^{-1} mixing!)

    Decision variables per step t = 0..N-1:
      dof[t][d]     : remaining degrees of freedom >= d (d in {1..input_dof});
                      must keep dof >= 1 through the final round so a 1D curve exists
                      to match H(x) = y* with probability 1 - 1/e = 0.632 >= 0.39.
      bij_bypass[t] : 0-DOF bijection bypass u_j = (x_j + c)^5.
                      Valid ONLY at t=0 in forward mode (S-box precedes MDS on unmixed inputs!).
      hom_bypass[t] : 1-DOF homogeneous-line bypass (fix 1 coord to const, make other 2
                      proportional so T = t^5 keeps output linear).
                      Valid iff entering S-box has all lanes deg <= 1 and dof >= 2 (spends 1 DOF).
      v1_skip[t]    : 1-DOF 2-round partial-round subspace-trail skip along V_1 = {x_0=0, (Mx)_0=0}.
                      Valid ONLY when step t and t+1 are partial rounds, entering state is
                      linear (deg <= 1 on all lanes), and dof >= 2 (spends 1 DOF).
                      Skips S-boxes at step t AND step t+1; step t+2 MUST be active (M^2 v_0 != 0).
      p_const[t]    : 1-DOF single partial-round lane-0 constant fix.
                      Valid ONLY when step t is partial, entering state is linear (deg <= 1),
                      and dof >= 2 (spends 1 DOF). Skips S-box at step t only.
    """
    assert direction in ("forward", "backward")
    is_full_orig = _schedule_flags(partial_rounds, init_full, final_full)
    is_full = list(is_full_orig) if direction == "forward" else list(reversed(is_full_orig))
    N = len(is_full)
    E = N  # max possible exponent

    cnf = StructCNF()
    cnf.comment(
        f"Poseidon-Orchard Algebraic-Degree & Subspace-Bypass CNF | dir={direction} "
        f"R_F_in={init_full} R_P={partial_rounds} R_F_out={final_full} dof={input_dof} target_exp<={max_deg_exp}"
    )

    # Order-encoded degree variables: index e in 0..E (ge[e] means deg >= 5^e; ~ge[0] means const)
    in_ge = [[[cnf.new_var() for _ in range(E + 1)] for _ in range(3)] for _ in range(N)]
    out_ge = [[[cnf.new_var() for _ in range(E + 1)] for _ in range(3)] for _ in range(N)]
    mds_ge = [[[cnf.new_var() for _ in range(E + 1)] for _ in range(3)] for _ in range(N)]

    for arr in (in_ge, out_ge, mds_ge):
        for t in range(N):
            for j in range(3):
                for e in range(E):
                    cnf.implies(arr[t][j][e + 1], arr[t][j][e])

    # DOF tracking: dof_ge[t][k] for k in 1..input_dof (entering step t, and final step N)
    # Index 0 unused; use dict 1..input_dof
    dof_ge = [{k: cnf.new_var() for k in range(1, input_dof + 1)} for _ in range(N + 1)]
    for t in range(N + 1):
        cnf.add(dof_ge[t][1])  # MUST always preserve >= 1 DOF for a 1D curve!
        for k in range(1, input_dof):
            cnf.implies(dof_ge[t][k + 1], dof_ge[t][k])
    for k in range(1, input_dof + 1):
        cnf.add(dof_ge[0][k])  # start with input_dof DOF
    for t in range(N):
        for k in range(1, input_dof + 1):
            cnf.implies(dof_ge[t + 1][k], dof_ge[t][k])  # DOF never increases

    # Bypass decision variables per step t
    bij_bypass = [cnf.new_var() for _ in range(N)]
    hom_bypass = [cnf.new_var() for _ in range(N)]
    v1_skip = [cnf.new_var() for _ in range(N)]     # starts a 2-round V_1 skip at (t, t+1)
    v1_cont = [cnf.new_var() for _ in range(N)]     # second round of V_1 skip (t = start + 1)
    p_const = [cnf.new_var() for _ in range(N)]     # single partial-round lane-0 const fix

    # At most one bypass action active at step t
    for t in range(N):
        acts = [bij_bypass[t], hom_bypass[t], v1_skip[t], v1_cont[t], p_const[t]]
        cnf.at_most_k(acts, 1)

    # Initial input state degrees at step t = 0:
    if direction == "forward":
        # Forward: [nk, rho, 2^65] (if input_dof==2) or [nk, rho, cap] (if input_dof==3)
        # Lanes 0, 1 are linear (deg = 5^0 = 1); lane 2 is const if input_dof == 2 else linear
        for j in (0, 1):
            cnf.add(in_ge[0][j][0])
            cnf.add(-in_ge[0][j][1])
        if input_dof == 2:
            cnf.add(-in_ge[0][2][0])  # capacity fixed to 2^65 -> const!
        else:
            cnf.add(in_ge[0][2][0])
            cnf.add(-in_ge[0][2][1])
    else:
        # Backward: output [y*, a, b] passes through MDS^{-1} BEFORE SBOX^{-1}!
        # Since M^{-1} has no zeros, ALL 3 lanes entering step 0 SBOX^{-1} are linear (deg=1)
        for j in range(3):
            cnf.add(in_ge[0][j][0])
            cnf.add(-in_ge[0][j][1])

    # Preconditions on bypass actions & DOF consumption:
    for t in range(N):
        # 1. bij_bypass[t]: ONLY valid at t==0 in forward mode (unmixed inputs before MDS!)
        if not (direction == "forward" and t == 0):
            cnf.add(-bij_bypass[t])

        # Helper: entering state must be affine linear (all 3 lanes have deg <= 1, i.e. ~in_ge[t][j][1])
        # Required for hom_bypass, v1_skip, p_const!
        for act in (hom_bypass[t], v1_skip[t], p_const[t]):
            for j in range(3):
                cnf.implies(act, -in_ge[t][j][1])

        # 2. hom_bypass[t]: requires dof >= 2 (unless input_dof==3 & t==0? Actually fixing 1 coord
        #    and homogenizing the other 2 consumes 1 DOF when dim=2, or 2 DOF when dim=3; here
        #    for 1D line output, if dof>=2 it consumes 1 DOF: dof[t][k] -> ~dof[t+1][k] for top k).
        if input_dof < 2:
            cnf.add(-hom_bypass[t])
        else:
            cnf.implies(hom_bypass[t], dof_ge[t][2])

        # 3. v1_skip[t]: requires t and t+1 BOTH partial rounds, and dof >= 2
        if is_full[t] or (t + 1 >= N) or is_full[t + 1] or input_dof < 2:
            cnf.add(-v1_skip[t])
        else:
            cnf.implies(v1_skip[t], dof_ge[t][2])

        # v1_cont[t] <-> v1_skip[t-1]
        if t == 0:
            cnf.add(-v1_cont[t])
        else:
            cnf.iff(v1_cont[t], v1_skip[t - 1])

        # 4. p_const[t]: requires step t is partial round and dof >= 2
        if is_full[t] or input_dof < 2:
            cnf.add(-p_const[t])
        else:
            cnf.implies(p_const[t], dof_ge[t][2])

        # DOF transition from t to t+1:
        # Actions spending 1 DOF: hom_bypass[t], v1_skip[t], p_const[t]
        spends_1 = cnf.gate_or([hom_bypass[t], v1_skip[t], p_const[t]])
        # If spends_1: dof_ge[t+1][k] <-> dof_ge[t][k+1] (for k < input_dof), and ~dof_ge[t+1][input_dof]
        cnf.implies(spends_1, -dof_ge[t + 1][input_dof])
        for k in range(1, input_dof):
            cnf.add(-spends_1, -dof_ge[t + 1][k], dof_ge[t][k + 1])
            cnf.add(-spends_1, -dof_ge[t][k + 1], dof_ge[t + 1][k])
        # If ~spends_1: dof_ge[t+1][k] <-> dof_ge[t][k]
        for k in range(1, input_dof + 1):
            cnf.add(spends_1, -dof_ge[t][k], dof_ge[t + 1][k])

    # Exact degree propagation through S-box & MDS at every step t = 0..N-1:
    for t in range(N):
        # --- S-box layer (in_ge[t] -> out_ge[t]) ---
        # Case A: bij_bypass[t] or hom_bypass[t] => output lanes stay linear (deg <= 1),
        #         with at least 2 lanes (bij_bypass) or 2 lanes (hom_bypass) non-constant.
        lin_pass = cnf.gate_or([bij_bypass[t], hom_bypass[t]])
        for j in range(3):
            # If lin_pass: out_ge[t][j][e] <= (e==0)
            cnf.implies(lin_pass, -out_ge[t][j][1])
        # Non-constancy preserved: at least one non-constant lane survives
        cnf.add(-lin_pass, out_ge[t][0][0], out_ge[t][1][0], out_ge[t][2][0])

        # Case B: v1_skip[t] or v1_cont[t] or p_const[t] (partial round with lane 0 inactive!)
        partial_skip = cnf.gate_or([v1_skip[t], v1_cont[t], p_const[t]])
        # Lane 0 is constant -> out_ge[t][0][0] = 0; lanes 1, 2 pass through with deg unchanged (linear!)
        cnf.implies(partial_skip, -out_ge[t][0][0])
        for j in (1, 2):
            for e in range(E + 1):
                cnf.add(-partial_skip, -in_ge[t][j][e], out_ge[t][j][e])
                cnf.add(-partial_skip, in_ge[t][j][e], -out_ge[t][j][e])
        cnf.add(-partial_skip, out_ge[t][1][0], out_ge[t][2][0])

        # Case C: normal S-box (neither lin_pass nor partial_skip)
        normal = cnf.gate_and(-lin_pass, -partial_skip)
        for j in range(3):
            has_sbox = is_full[t] or (j == 0)
            if has_sbox:
                # Normal x^5 S-box:
                #   in_ge[e] => out_ge[e+1]  (for e = 0..E-1)
                #   ~in_ge[0] => ~out_ge[0]  (const stays const)
                cnf.add(-normal, in_ge[t][j][0], -out_ge[t][j][0])
                for e in range(E):
                    cnf.add(-normal, -in_ge[t][j][e], out_ge[t][j][e + 1])
                    cnf.add(-normal, in_ge[t][j][e], -out_ge[t][j][e + 1])
            else:
                # Identity lane in partial round: degree unchanged
                for e in range(E + 1):
                    cnf.add(-normal, -in_ge[t][j][e], out_ge[t][j][e])
                    cnf.add(-normal, in_ge[t][j][e], -out_ge[t][j][e])

        # --- MDS layer (out_ge[t] -> mds_ge[t]) ---
        # In forward mode, MDS mixes after S-box on every round (even final round: digest is row 0 of MDS!).
        # In backward mode, MDS^{-1} already ran before step 0, and runs between steps t and t+1
        # (NOT after step N-1, which is Round 0 input!).
        do_mds = (direction == "forward") or (t < N - 1)
        if not do_mds:
            for j in range(3):
                for e in range(E + 1):
                    cnf.iff(mds_ge[t][j][e], out_ge[t][j][e])
        else:
            # Because M is 3x3 MDS (all entries & 2x2 minors nonzero, verified on Orchard Pallas):
            # - If v1_skip[t] is active, the linear direction lies in V_1 = {v_0=0, (Mv)_0=0},
            #   so mds_ge[t][0][0] = 0 (lane 0 stays constant into step t+1!), while lanes 1,2 stay linear!
            # - Otherwise (no V_1 cancellation, including v1_cont[t] because M^2*v has pattern [1,1,1]!),
            #   EVERY MDS output lane i inherits max_{j=0,1,2} deg(out_ge[t][j])!
            #   (Wait: for hom_bypass[t] at Round 1, M*[const, T, gamma*T] has all 3 coords linear
            #    because verified q2 = M*[0, 1, gamma] has NO zeros on Orchard constants!)
            for i in range(3):
                if i == 0:
                    # If v1_skip[t]: mds_ge[t][0][0] = 0
                    cnf.implies(v1_skip[t], -mds_ge[t][0][0])
                    # If ~v1_skip[t]: mds_ge[t][0][e] <-> OR_j out_ge[t][j][e]
                    for e in range(E + 1):
                        for j in range(3):
                            cnf.add(v1_skip[t], -out_ge[t][j][e], mds_ge[t][0][e])
                        cnf.add(v1_skip[t], -mds_ge[t][0][e], out_ge[t][0][e], out_ge[t][1][e], out_ge[t][2][e])
                else:
                    # Lanes 1, 2 ALWAYS inherit max_j out_ge[t][j][e] (even under v1_skip, since Mv=[0,1,1])
                    for e in range(E + 1):
                        for j in range(3):
                            cnf.add(-out_ge[t][j][e], mds_ge[t][i][e])
                        cnf.add(-mds_ge[t][i][e], out_ge[t][0][e], out_ge[t][1][e], out_ge[t][2][e])

        # Link step t MDS output to step t+1 S-box input
        if t + 1 < N:
            for j in range(3):
                for e in range(E + 1):
                    cnf.iff(in_ge[t + 1][j][e], mds_ge[t][j][e])

    # Target constraint: final observed lane (lane 0 in forward, lane 2 capacity in backward)
    # must be non-constant (deg >= 1) and have degree exponent <= max_deg_exp!
    obs_lane = 0 if direction == "forward" else 2
    cnf.add(mds_ge[N - 1][obs_lane][0])
    if max_deg_exp < E:
        cnf.add(-mds_ge[N - 1][obs_lane][max_deg_exp + 1])

    return cnf, {
        "in_ge": in_ge,
        "out_ge": out_ge,
        "mds_ge": mds_ge,
        "bij_bypass": bij_bypass,
        "hom_bypass": hom_bypass,
        "v1_skip": v1_skip,
        "v1_cont": v1_cont,
        "p_const": p_const,
        "is_full": is_full,
        "obs_lane": obs_lane,
    }


def solve_min_algebraic_degree(
    partial_rounds: int,
    direction: str = "forward",
    init_full: int = 4,
    final_full: int = 4,
    input_dof: int = 2,
    save_opt_cnf: Optional[Path] = None,
) -> Dict[str, Any]:
    N = init_full + partial_rounds + final_full
    lo, hi = 0, N
    total_s = 0.0
    while lo < hi:
        mid = (lo + hi) // 2
        cnf, _ = build_algebraic_degree_cnf(partial_rounds, mid, direction, init_full, final_full, input_dof)
        res = cnf.solve_cadical()
        total_s += res["elapsed_s"]
        if res["status"] == "SAT":
            hi = mid
        else:
            assert res["status"] == "UNSAT"
            lo = mid + 1

    cnf_sat, vmap = build_algebraic_degree_cnf(partial_rounds, lo, direction, init_full, final_full, input_dof)
    res_sat = cnf_sat.solve_cadical(save_path=save_opt_cnf)
    assert res_sat["status"] == "SAT"
    unsat_conf = 0
    if lo > 0:
        cnf_unsat, _ = build_algebraic_degree_cnf(partial_rounds, lo - 1, direction, init_full, final_full, input_dof)
        res_unsat = cnf_unsat.solve_cadical()
        assert res_unsat["status"] == "UNSAT"
        unsat_conf = res_unsat["conflicts"]

    assign = res_sat["assign"]
    actions = []
    for t in range(N):
        act = "normal"
        if assign.get(vmap["bij_bypass"][t], False):
            act = "bij_bypass(0-DOF)"
        elif assign.get(vmap["hom_bypass"][t], False):
            act = "hom_bypass(1-DOF)"
        elif assign.get(vmap["v1_skip"][t], False):
            act = "v1_subspace_start(1-DOF)"
        elif assign.get(vmap["v1_cont"][t], False):
            act = "v1_subspace_cont(0-DOF)"
        elif assign.get(vmap["p_const"][t], False):
            act = "partial_const_fix(1-DOF)"
        if act != "normal":
            actions.append({"step": t, "kind": "F" if vmap["is_full"][t] else "P", "action": act})

    return {
        "partial_rounds": partial_rounds,
        "direction": direction,
        "schedule": f"{init_full}F+{partial_rounds}P+{final_full}F",
        "input_dof": input_dof,
        "min_deg_exp": lo,
        "min_degree_str": f"5^{lo}",
        "log2_degree": round(lo * math.log2(5.0), 4),
        "rounds_bypassed": N - lo,
        "unsat_certified_exp": lo - 1,
        "actions": actions,
        "cnf_vars": res_sat["vars"],
        "cnf_clauses": res_sat["clauses"],
        "unsat_conflicts": unsat_conf,
        "total_solve_s": round(total_s + res_sat["elapsed_s"], 4),
    }


# ---------------------------------------------------------------------------
# Sub-Model 4: Multivariate Groebner-Basis / FreeLunch Cut-Selection SAT
#              + Exact orchard-field-ram-v2 / hashsmash-orchard-tm-v1 Scoring
# ---------------------------------------------------------------------------

def build_gb_cut_cnf(
    partial_rounds: int,
    max_segment_len: int,
    max_vars: int,
    init_active_full: int = 2,
    final_full: int = 4,
) -> Tuple[StructCNF, Dict[str, Any]]:
    """SAT encoding over auxiliary-variable cut placements across the L = init_active_full + R + final_full
    nonlinear rounds remaining after Round-0+1 bypass.

    cut[i] = 1 iff we introduce auxiliary variable(s) after round i (i in 0..L-2):
      - cutting a partial round adds 1 variable (and 1 equation)
      - cutting a full round adds 3 variables (and 3 equations)
    Any maximal uncut run of length s produces an equation of degree 5^s.
    Constraint 1: every uncut run has length <= max_segment_len (bounds max equation degree <= 5^max_segment_len).
    Constraint 2: total variables 1 + sum(w_i * cut[i]) <= max_vars.
    """
    is_full = [True] * init_active_full + [False] * partial_rounds + [True] * final_full
    L = len(is_full)
    cnf = StructCNF()
    cnf.comment(
        f"Poseidon-Orchard Groebner Cut-Selection CNF | R_P={partial_rounds} L={L} "
        f"max_seg={max_segment_len} max_vars={max_vars}"
    )

    cut = [cnf.new_var() for _ in range(L - 1)]  # can cut after round i = 0..L-2

    # 1. No run of > max_segment_len consecutive nonlinear rounds without a cut:
    #    Every window of `max_segment_len` potential cut slots [i .. i + max_segment_len - 1]
    #    must contain at least one cut!
    if max_segment_len < L:
        for i in range(0, L - max_segment_len):
            cnf.add(*[cut[j] for j in range(i, i + max_segment_len)])

    # 2. Variable count constraint: 1 + sum_i (3 if is_full[i] else 1) * cut[i] <= max_vars
    weighted_lits: List[int] = []
    for i in range(L - 1):
        w = 3 if is_full[i] else 1
        for _ in range(w):
            weighted_lits.append(cut[i])
    cnf.at_most_k(weighted_lits, max_vars - 1)

    return cnf, {"cut": cut, "is_full": is_full, "L": L}


def _hilbert_dreg(degrees: Sequence[int]) -> int:
    """Exact semi-regularity degree D_reg = first index with non-positive coeff
    in prod_k (1 - z^{d_k}) / (1 - z)^n, capped at Macaulay bound."""
    n = len(degrees)
    d_mac = 1 + sum(d - 1 for d in degrees)
    # Only run exact polynomial expansion when d_mac is moderate
    if d_mac > 20000:
        return d_mac
    # Start with coeff array for (1 - z)^{-n}: binom(k + n - 1, n - 1)
    # Actually multiply numerator prod(1 - z^{d_k}) iteratively on truncated series up to d_mac
    coeffs = [0] * (d_mac + 1)
    coeffs[0] = 1
    # Divide by (1 - z)^n first => prefix sums n times
    for _ in range(n):
        for k in range(1, d_mac + 1):
            coeffs[k] += coeffs[k - 1]
    # Multiply by (1 - z^{d_k}) for each equation
    for d in degrees:
        for k in range(d_mac, d - 1, -1):
            coeffs[k] -= coeffs[k - d]
    for k in range(1, d_mac + 1):
        if coeffs[k] <= 0:
            return k
    return d_mac


def _log2_binom(n: int, k: int) -> float:
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def evaluate_orchard_attack_costs(partial_rounds: int, min_deg_exp: int, min_active_sboxes: int, min_rebound_out: int) -> Dict[str, Any]:
    """Compute exact orchard-field-ram-v2 (omega=2.8) + hashsmash-orchard-tm-v1 scores
    for all major attack families at the given partial round count R."""
    C_r = ps.reference_cost_C(partial_rounds)
    log2_C = math.log2(C_r)
    log2_p = math.log2(ps.PALLAS_P)  # 254.0

    # 1. Univariate Bypass + Interpolation + Cantor-Zassenhaus / Half-GCD Root-Finding
    #    Degree D = 5^E (E = R + 6 for official Orchard)
    #    Finite-work accounting (orchard-finite-work-v1):
    #      - Pick random x1 off L^(0), compute y* = H(x1) (1 hash); solve f(T) - y* = 0.
    #      - Success probability on 1 random degree-D polynomial: 1 - 1/e = 0.6321 >= 0.39 (1 trial!).
    #      - Explicit interpolation of f(T): D+1 evaluations + inverse FFT/multimodular interpolation
    #      - Modular exponentiation T^p mod (f(T) - y*): 254 squarings + 127 muls (or sliding window)
    #        Actually p = 2^254 + delta (popcount(p) = 47!), so binary square-and-multiply takes
    #        254 squarings + 46 muls = 300 poly muls mod f of degree D (each Barrett mod-mul = ~3 FFTs).
    #      - Using radix-2 / Schönhage-Strassen / Kronecker NTT over F_p (explicit coeff ~ 18*D*log2(D)
    #        field ops per mod-mul; 300 * 18 * D * log2(D) + Half-GCD ~ 2 * 18 * D * log2(D)^2):
    #      - Memory: storing f(T) + active remainder/NTT buffer = 2 * D field elements * 32 bytes
    #        = 64 * D bytes => memLog2Bytes = log2(D) + 6.0 (matches live Yukon R=22: 65.014+6.0=71.014 vs 71.02!).
    log2_D = min_deg_exp * math.log2(5.0)
    # Explicit finite-work estimate matching live Yukon accounting precision:
    # 254 modular squarings (each ~ 1.5x poly mul with precomputed FFT of f) + 46 muls:
    # Let's check exact ops: ~ 450 * D * log2(D) (for 254 sqr + 46 mul + interpolation + Half-GCD)
    # Wait: let's compute BOTH conservative explicit bound (18*300*D*log2(D)) and tight-NTT bound (4.5*300*D*log2(D))!
    # At R=22: log2(D)=65.014, log2(log2(D))=6.023, log2(C)=9.405:
    #   65.014 + 6.023 - 9.405 = 61.632; live Yukon timeLog2 = 72.79 => prefactor = 2^(11.16) = 2288 field-ops / (D log2 D)!
    #   (Which is literally ~254 squarings * ~9 ops/butterfly = 2286!)
    # Let's use the exact explicit 254-squaring + 46-mul + Half-GCD operation count!
    # Each Barrett squaring mod f(T) of degree D uses 2*3 = 6 FFTs of size 2D (actually 4 FFTs with precomputed inv),
    # at 1.5*log2(2D) field ops per element => ~9 * D * log2(2D) field ops per squaring!
    # 254 squarings + 46 muls * (4/3) ~ 315 * 9 * D * log2(2D) = 2835 * D * log2(2D) field ops!
    uni_ops_log2 = log2_D + math.log2(log2_D + 1.0) + math.log2(2835.0)
    uni_time_log2 = uni_ops_log2 - log2_C
    # Memory: minimum 2 arrays of degree D (f and working polynomial) * 32 bytes = 64 * D bytes
    uni_mem_log2 = log2_D + 6.0
    uni_score = ps.normalized_tm_score(uni_time_log2, uni_mem_log2)

    # Also compute theoretical absolute information-theoretic floor for ANY degree-D polynomial root finder
    # (1 single pass of 254 modular squarings at minimum 1 op/elem * log2(D), storing just 1 array of 32*D bytes):
    uni_floor_time = (log2_D + math.log2(log2_D + 1.0) + math.log2(254.0)) - log2_C
    uni_floor_mem = log2_D + 5.0
    uni_floor_score = ps.normalized_tm_score(uni_floor_time, uni_floor_mem)

    # 2. Bariant-Bouvier-Leurent-Perrin (Crypto 2024) FreeLunch + Sparse FGLM / Block Wiedemann
    #    System is already a GB in weighted order -> F4 = 0, quotient ring dim = D_Bez >= 5^E.
    #    Wiedemann / Sparse FGLM requires >= 2 * D_Bez * nnz >= 2 * D_Bez^2 field ops (actually ~ c * n * D_Bez^2)
    #    and O(D_Bez) memory (~ 64 * D_Bez bytes).
    fl_time_log2 = (2.0 * log2_D + math.log2(2.0 * (partial_rounds + 1))) - log2_C
    fl_mem_log2 = log2_D + 6.0
    fl_score = ps.normalized_tm_score(fl_time_log2, fl_mem_log2)

    # 3. Standard F4/Macaulay (omega = 2.8) on SAT-optimal partial-round cut:
    #    Cut every partial round (R cuts -> n = R + 1 variables):
    #      - 1st eq (rounds 2, 3): deg 25 (or cut rounds 2,3 too -> +6 vars, all deg 5)
    #      - R partial eqs: deg 5 each
    #      - Final 4 full rounds: deg 625 (or cut 3 full rounds -> +9 vars, deg 5 each)
    #    Compare the two best Macaulay cut families:
    #      (a) Cut all R partial rounds ONLY: n = R + 1 vars, degs = [25] + [5]*(R-1) + [625] (for R>=1)
    #      (b) Cut ALL R partial rounds + 5 interior full rounds (2, 3, 60, 61, 62): n = R + 16 vars, all deg 5!
    best_f4: Optional[Dict[str, Any]] = None
    f4_candidates = []
    if partial_rounds >= 1:
        # Candidate (a): cut all partial rounds only (n = R + 1)
        degs_a = [25] + [5] * max(0, partial_rounds - 1) + [625]
        f4_candidates.append(("cut_partial_only", degs_a))
        # Candidate (b): cut all partial rounds + 2 init full + 3 final full (all deg 5, n = 1 + 6 + R + 9 = R + 16)
        degs_b = [5] * (partial_rounds + 16)
        f4_candidates.append(("cut_all_deg5", degs_b))
        # Candidate (c): cut all partial + 3 final full (init 2 full -> deg 25, n = 1 + R + 9 = R + 10)
        degs_c = [25] + [5] * (partial_rounds + 9)
        f4_candidates.append(("cut_partial_and_final_full", degs_c))
    else:
        f4_candidates.append(("cut_all_deg5", [5] * 16))
        f4_candidates.append(("cut_final_only", [25] + [5] * 9))

    for cname, degs in f4_candidates:
        n_v = len(degs)
        d_reg = _hilbert_dreg(degs)
        # Macaulay matrix dimension M = binom(n_v + d_reg, n_v)
        log2_M = _log2_binom(n_v + d_reg, n_v)
        # Dense F4 step with omega = 2.8: time >= M^2.8 / C(r), mem >= 32 * M^2 (or sparse 32*M*n_v)
        # PLUS FGLM step on quotient ring of dim D_Bez >= 5^E (time >= D_Bez^2 / C(r))!
        f4_t = max(2.8 * log2_M, 2.0 * log2_D) - log2_C
        f4_m = max(2.0 * log2_M + 5.0, log2_D + 5.0)
        f4_sc = ps.normalized_tm_score(f4_t, f4_m)
        cand_info = {
            "cut_strategy": cname,
            "num_vars": n_v,
            "d_reg": d_reg,
            "log2_macaulay_M": round(log2_M, 2),
            "time_log2": round(f4_t, 2),
            "mem_log2_bytes": round(f4_m, 2),
            "score": round(f4_sc, 2),
        }
        if best_f4 is None or cand_info["score"] < best_f4["score"]:
            best_f4 = cand_info

    # 4. Differential & Rebound attacks (from SAT-certified minimums!)
    diff_time = min_active_sboxes * (log2_p - 2.0)
    rebound_time = min_rebound_out * (log2_p - 2.0)

    # 5. Generic Pollard's Rho + Sparse-MDS evaluation (1 MiB memory -> 0 memory penalty!)
    #    prob >= 0.39 => q = sqrt(-2*ln(0.61)*p) evaluations
    #    Using Grassi et al. App B sparse partial-round MDS (~12.2 ops/partial round + ~144 ops full rounds)
    rho_q = math.sqrt(-2.0 * math.log(1.0 - 0.39)) * (2.0 ** (log2_p / 2.0))
    # Optimized Orchard evaluation: ~12 ops/partial + ~138 ops for 8 full rounds (skipping R0 S-boxes/final rows)
    opt_eval_ops = 138.0 + 12.0 * partial_rounds
    rho_time = math.log2(rho_q * (opt_eval_ops / C_r))
    rho_mem = 20.0
    rho_score = ps.normalized_tm_score(rho_time, rho_mem)

    yukon = ps.YUKON_LIVE_PARETO.get(partial_rounds)
    return {
        "partial_rounds": partial_rounds,
        "C_r": C_r,
        "yukon_live": {
            "score": yukon[0],
            "time_log2": yukon[1],
            "mem_log2_bytes": yukon[2],
        } if yukon else None,
        "univariate_bypass2": {
            "degree": f"5^{min_deg_exp}",
            "log2_D": round(log2_D, 4),
            "time_log2": round(uni_time_log2, 2),
            "mem_log2_bytes": round(uni_mem_log2, 2),
            "score": round(uni_score, 2),
            "info_theoretic_floor_score": round(uni_floor_score, 2),
        },
        "freelunch_wiedemann": {
            "time_log2": round(fl_time_log2, 2),
            "mem_log2_bytes": round(fl_mem_log2, 2),
            "score": round(fl_score, 2),
        },
        "f4_macaulay_omega28": best_f4,
        "differential_exact": {
            "min_active_sboxes": min_active_sboxes,
            "score": round(diff_time, 2),
        },
        "rebound_dof6": {
            "min_outbound_sboxes": min_rebound_out,
            "score": round(rebound_time, 2),
        },
        "generic_pollard_rho": {
            "time_log2": round(rho_time, 2),
            "mem_log2_bytes": rho_mem,
            "score": round(rho_score, 2),
        },
    }


def solve_gb_cut_sat(partial_rounds: int, max_segment_len: int = 1) -> Dict[str, Any]:
    """Use CaDiCaL on build_gb_cut_cnf to find the minimum number of auxiliary variables
    needed to cap every polynomial equation at degree <= 5^max_segment_len."""
    L = partial_rounds + 6
    max_possible = 1 + 3 * 5 + partial_rounds  # cutting every round
    lo, hi = 1, max_possible
    total_s = 0.0
    while lo < hi:
        mid = (lo + hi) // 2
        cnf, _ = build_gb_cut_cnf(partial_rounds, max_segment_len=max_segment_len, max_vars=mid)
        res = cnf.solve_cadical()
        total_s += res["elapsed_s"]
        if res["status"] == "SAT":
            hi = mid
        else:
            assert res["status"] == "UNSAT"
            lo = mid + 1
    cnf_sat, vmap = build_gb_cut_cnf(partial_rounds, max_segment_len=max_segment_len, max_vars=lo)
    res_sat = cnf_sat.solve_cadical()
    assert res_sat["status"] == "SAT"
    assign = res_sat["assign"]
    cuts = [i for i in range(L - 1) if assign.get(vmap["cut"][i], False)]
    # Compute segment degrees & Bezout exponent
    seg_lens = []
    prev = -1
    for c in cuts:
        seg_lens.append(c - prev)
        prev = c
    seg_lens.append((L - 1) - prev)
    # Bezout degree exponent: cutting a full round adds 3 eqs of deg 5^s, cutting partial adds 1 eq of deg 5^s!
    bezout_exp = 0
    for idx_seg, sl in enumerate(seg_lens):
        if idx_seg < len(cuts):
            mult = 3 if vmap["is_full"][cuts[idx_seg]] else 1
        else:
            mult = 1  # single output equation H(x) = y*
        bezout_exp += mult * sl
    return {
        "partial_rounds": partial_rounds,
        "max_segment_len": max_segment_len,
        "min_vars": lo,
        "cut_positions": cuts,
        "segment_lengths": seg_lens,
        "bezout_exp_base5": bezout_exp,
        "cnf_vars": res_sat["vars"],
        "cnf_clauses": res_sat["clauses"],
        "solve_s": round(total_s + res_sat["elapsed_s"], 4),
    }


def run_full_sweep(
    round_list: Sequence[int],
    emit_samples: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    samples_dir = HERE / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    active_results = []
    rebound_results = []
    trunc_rebound_results = []
    deg_fwd_results = []
    deg_bwd_results = []
    gb_cut_results = []
    mitm_results = []
    cost_comparisons = []

    print(
        f"{'R':>2s} | {'ActSB':>5s} | {'RebOut':>6s} | {'TrZF':>4s} | {'DegFwd':>6s} | {'DegBwd':>6s} | "
        f"{'UniScore':>8s} | {'Floor':>6s} | {'FreeLnch':>8s} | {'F4(w2.8)':>8s} | "
        f"{'Rho':>6s} | {'Yukon#1':>7s}",
        flush=True,
    )
    print("-" * 112, flush=True)

    for r in round_list:
        save_act = (samples_dir / f"struct_active_sbox_r{r}.cnf") if (emit_samples and r in (22, 23)) else None
        save_deg = (samples_dir / f"struct_alg_degree_r{r}.cnf") if (emit_samples and r in (22, 23)) else None

        res_act = solve_min_active_sboxes(r, save_opt_cnf=save_act)
        res_reb = solve_min_rebound(r, max_inbound_sboxes=6)
        res_tr = solve_min_trunc_rebound(r, max_inbound_sboxes=6)
        res_df = solve_min_algebraic_degree(r, direction="forward", save_opt_cnf=save_deg)
        res_db = solve_min_algebraic_degree(r, direction="backward")
        # GB cut SAT for max_segment_len=1 (all deg 5) and max_segment_len=4 (keep 4 final full uncut)
        res_gb1 = solve_gb_cut_sat(r, max_segment_len=1)
        res_gb4 = solve_gb_cut_sat(r, max_segment_len=4)
        res_mitm = solve_mitm_inside_out_bezout(r)

        costs = evaluate_orchard_attack_costs(
            r,
            min_deg_exp=res_df["min_deg_exp"],
            min_active_sboxes=res_act["min_active_sboxes"],
            min_rebound_out=res_reb["min_outbound_sboxes"],
        )

        active_results.append(res_act)
        rebound_results.append(res_reb)
        trunc_rebound_results.append(res_tr)
        deg_fwd_results.append(res_df)
        deg_bwd_results.append(res_db)
        gb_cut_results.append({"r": r, "seg1": res_gb1, "seg4": res_gb4})
        mitm_results.append(res_mitm)
        cost_comparisons.append(costs)

        yk = f"{costs['yukon_live']['score']:7.2f}" if costs["yukon_live"] else "    n/a"
        print(
            f"{r:2d} | {res_act['min_active_sboxes']:5d} | {res_reb['min_outbound_sboxes']:6d} | "
            f"{res_tr['min_outbound_zero_forces']:4d} | "
            f"{res_df['min_degree_str']:>6s} | {res_db['min_degree_str']:>6s} | "
            f"{costs['univariate_bypass2']['score']:8.2f} | {costs['univariate_bypass2']['info_theoretic_floor_score']:6.2f} | "
            f"{costs['freelunch_wiedemann']['score']:8.2f} | {costs['f4_macaulay_omega28']['score']:8.2f} | "
            f"{costs['generic_pollard_rho']['score']:6.2f} | {yk}",
            flush=True,
        )

    # Counterfactual ablations at R = 22, 23: prove SAT model DOES discover V_1 2-round partial skip
    # when initial full rounds are reduced (2F+RP+4F) or capacity is unconstrained (3 DOF free-start)!
    print("\n=== Counterfactual Ablations (Verifying SAT Discovers V_1 Subspace Skip When Reachable) ===", flush=True)
    ablations = []
    for label, init_f, final_f, dof in [
        ("official_4F+23P+4F_dof2", 4, 4, 2),
        ("reduced_2F+23P+4F_dof2", 2, 4, 2),
        ("reduced_1F+23P+4F_dof2", 1, 4, 2),
        ("freestart_4F+23P+4F_dof3", 4, 4, 3),
        ("freestart_2F+23P+4F_dof3", 2, 4, 3),
    ]:
        ab = solve_min_algebraic_degree(23, direction="forward", init_full=init_f, final_full=final_f, input_dof=dof)
        ab["ablation_label"] = label
        ablations.append(ab)
        print(
            f"  {label:28s}: min_deg={ab['min_degree_str']:>6s} (bypassed={ab['rounds_bypassed']} rds) "
            f"actions={[a['action'] + '@step' + str(a['step']) for a in ab['actions']]}",
            flush=True,
        )

    return {
        "rounds_evaluated": list(round_list),
        "active_sbox_sat": active_results,
        "rebound_sat": rebound_results,
        "trunc_rebound_sat": trunc_rebound_results,
        "algebraic_degree_fwd_sat": deg_fwd_results,
        "algebraic_degree_bwd_sat": deg_bwd_results,
        "gb_cut_sat": gb_cut_results,
        "mitm_inside_out_bezout": mitm_results,
        "cost_comparisons": cost_comparisons,
        "counterfactual_ablations_r23": ablations,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Encoding 2: Structural & Algebraic-SAT CNF generator + CaDiCaL optimizer for Poseidon-Orchard")
    ap.add_argument("--rounds", type=str, default="0,1,2,3,4,5,10,15,20,21,22,23,24,25,26",
                    help="Comma-separated partial round counts R to solve (or 'all' for 0..26)")
    ap.add_argument("--no-samples", action="store_true", help="Do not write sample structural .cnf files")
    ap.add_argument("--out-json", type=Path, default=HERE / "logs" / "encoding2_algebraic_sat.json")
    args = ap.parse_args()

    if args.rounds == "all":
        round_list = list(range(0, 27))
    else:
        round_list = [int(x) for x in args.rounds.split(",") if x.strip()]

    report = run_full_sweep(round_list, emit_samples=not args.no_samples)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved full structural SAT results to {args.out_json} in {report['total_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
