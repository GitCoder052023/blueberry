"""Linear compartmental pharmacokinetics with exact discretisation, an effect site, and Emax PD.

One drug = depot (oral / subcutaneous / intramuscular absorption) -> central compartment, with
up to two peripheral compartments, elimination split into a non-renal and a renal part (the renal
part scales with the patient's GFR relative to normal), and an effect-site concentration that
follows plasma with rate constant ke0. Because the system is linear between events, each step
uses the matrix exponential, so short half-lives (adenosine, esmolol, nitroprusside) are handled
exactly with 10-60 s slow steps.

Units: amounts in the drug's dose unit (mg, mcg, units or mmol), volumes in L, time in hours
internally (rates per hour); concentrations in dose-unit per L. Values are given for a 70 kg
adult and scaled allometrically (volumes x W/70, clearances x (W/70)^0.75) unless a drug says
otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm

DEPOT, CENT, P1, P2, EFF = range(5)


@dataclass
class PKModel:
    v1: float                       # central volume, L (70 kg)
    cl: float                       # total clearance with normal kidneys, L/h (70 kg)
    fe: float = 0.0                 # fraction of clearance that is renal (scales with GFR)
    v2: float = 0.0                 # first peripheral volume, L
    q2: float = 0.0                 # intercompartmental clearance, L/h
    v3: float = 0.0
    q3: float = 0.0
    ka: float = 0.0                 # absorption rate constant, 1/h
    f_oral: float = 1.0             # oral bioavailability
    f_sc: float = 1.0               # subcutaneous/intramuscular bioavailability
    ka_sc: float = 0.0              # subcutaneous absorption rate, 1/h (0: use ka)
    ke0: float = 0.0                # effect-site equilibration, 1/h (0: effect site = plasma)
    weight_scaled: bool = True


@dataclass
class DrugState:
    x: np.ndarray = field(default_factory=lambda: np.zeros(5))
    infusion: float = 0.0           # dose-unit per hour into the central compartment
    depot_route: str = "oral"       # route that last filled the depot (sets its absorption rate)
    given: float = 0.0              # cumulative amount given (any route, before bioavailability)
    eliminated: float = 0.0         # cumulative amount eliminated
    renal_excreted: float = 0.0     # cumulative amount excreted in urine (unchanged)


class PK:
    """Exact-step linear PK for one drug in one patient."""

    def __init__(self, m: PKModel, weight_kg: float = 70.0):
        self.m = m
        s = weight_kg / 70.0 if m.weight_scaled else 1.0
        self.v1 = m.v1 * s
        self.v2 = m.v2 * s
        self.v3 = m.v3 * s
        c = s ** 0.75 if m.weight_scaled else 1.0
        self.cl = m.cl * c
        self.q2 = m.q2 * c
        self.q3 = m.q3 * c
        self._cache: dict = {}

    def matrix(self, gfr_rel: float, ka: float) -> np.ndarray:
        cl = self.cl * ((1.0 - self.m.fe) + self.m.fe * max(gfr_rel, 0.0))
        A = np.zeros((5, 5))
        A[DEPOT, DEPOT] = -ka
        A[CENT, DEPOT] = ka
        k10 = cl / self.v1
        A[CENT, CENT] = -k10
        if self.v2 > 0 and self.q2 > 0:
            A[CENT, CENT] -= self.q2 / self.v1
            A[CENT, P1] += self.q2 / self.v2
            A[P1, CENT] += self.q2 / self.v1
            A[P1, P1] -= self.q2 / self.v2
        if self.v3 > 0 and self.q3 > 0:
            A[CENT, CENT] -= self.q3 / self.v1
            A[CENT, P2] += self.q3 / self.v3
            A[P2, CENT] += self.q3 / self.v1
            A[P2, P2] -= self.q3 / self.v3
        if self.m.ke0 > 0:
            A[EFF, CENT] = self.m.ke0 / self.v1
            A[EFF, EFF] = -self.m.ke0
        return A

    def step(self, st: DrugState, dt_h: float, gfr_rel: float = 1.0) -> None:
        ka = self.m.ka_sc if (st.depot_route == "sc" and self.m.ka_sc > 0) else self.m.ka
        key = (round(dt_h, 9), round(gfr_rel, 3), ka)
        E = self._cache.get(key)
        if E is None:
            A = self.matrix(round(gfr_rel, 3), ka)
            M = np.zeros((6, 6))
            M[:5, :5] = A
            M[CENT, 5] = 1.0                       # unit infusion into central
            E = expm(M * dt_h)
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = E
        cent0 = st.x[CENT]
        x_new = E[:5, :5] @ st.x + E[:5, 5] * st.infusion
        # elimination bookkeeping: trapezoid on central amount (exact enough for the ledger)
        cl = self.cl * ((1.0 - self.m.fe) + self.m.fe * max(round(gfr_rel, 3), 0.0))
        cmean = 0.5 * (cent0 + x_new[CENT]) / self.v1
        elim = cl * cmean * dt_h
        st.eliminated += elim
        st.renal_excreted += elim * (self.m.fe * max(gfr_rel, 0.0) / ((1.0 - self.m.fe) + self.m.fe * max(gfr_rel, 0.0))
                                     if cl > 0 else 0.0)
        st.given += st.infusion * dt_h
        st.x = np.maximum(x_new, 0.0)
        if self.m.ke0 <= 0:
            st.x[EFF] = st.x[CENT] / self.v1

    # ------------------------------------------------------------------ dosing
    def bolus(self, st: DrugState, amount: float, route: str = "iv") -> None:
        st.given += amount
        if route == "iv":
            st.x[CENT] += amount
        elif route == "oral":
            st.x[DEPOT] += amount * self.m.f_oral
            st.depot_route = "oral"
        elif route in ("sc", "im"):
            st.x[DEPOT] += amount * self.m.f_sc
            st.depot_route = "sc"
        else:
            raise ValueError(route)

    def cp(self, st: DrugState) -> float:
        return st.x[CENT] / self.v1

    def ce(self, st: DrugState) -> float:
        return st.x[EFF] if self.m.ke0 > 0 else st.x[CENT] / self.v1

    def renal_excretion_rate(self, st: DrugState, gfr_rel: float) -> float:
        """Unchanged drug entering the urine per hour (luminal delivery for diuretics)."""
        return self.cl * self.m.fe * max(gfr_rel, 0.0) * self.cp(st)


def emax(c: float, emax_: float, ec50: float, hill: float = 1.0) -> float:
    if c <= 0.0 or ec50 <= 0.0:
        return 0.0
    r = (c / ec50) ** hill
    return emax_ * r / (1.0 + r)


def half_life_from(v: float, cl: float) -> float:
    """Elimination half-life (h) of a one-compartment model."""
    return math.log(2.0) * v / cl
