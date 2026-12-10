"""Python wrapper around the compiled cardiovascular core.

`CVSim` owns the state, parameters, reflex history and a seeded random generator,
advances the model in chunks, and turns accumulators and per-beat records into
clinical observables (HR, BP, CO, filling pressures, volumes...).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from . import cv_core as cv
from .params import INITIAL_VOLUMES, default_params

DT = 0.0005  # s, integration step (stability-tested in tests/test_cv_core.py)


def _initial_state(p: np.ndarray) -> np.ndarray:
    y = np.zeros(cv.N_STATE)
    for name, v in INITIAL_VOLUMES.items():
        y[cv.STATE_NAMES.index(name)] = v
    g = lambda n: p[cv.PARAM_NAMES.index(n)]  # noqa: E731
    pn = g("br_pn")
    y[cv.S_BR_PCS] = pn
    y[cv.S_BR_PPREV] = pn
    y[cv.S_X_TS] = g("g_ts") * g("br_sigref")
    y[cv.S_X_TV] = g("g_tv") * g("br_fevref")
    y[cv.S_RR_PREV] = 0.9
    y[cv.S_T_A] = 10.0
    y[cv.S_T_V] = 10.0
    y[cv.S_T_AVN] = 1.0
    y[cv.S_AV_TIMER] = -1.0
    y[cv.S_HV_TIMER] = -1.0
    y[cv.S_T_HIS] = 1.0
    y[cv.S_NEXT_IMP] = 0.1
    s = np.sqrt(0.9)
    y[cv.S_TC_V_CUR] = g("tc_v") * s
    y[cv.S_TR_V_CUR] = g("tr_v") * s
    y[cv.S_DH_T1] = g("v_tau1") * s
    y[cv.S_DH_T2] = g("v_tau2") * s
    y[cv.S_DH_K] = float(cv._dhill_norm(y[cv.S_DH_T1], y[cv.S_DH_T2], g("v_m1"), g("v_m2")))
    y[cv.S_SINUS_PHASE] = 0.99
    y[cv.S_V_SPT] = g("spt_v0")
    return y


@dataclass
class ChunkResult:
    t0: float
    t1: float
    acc: np.ndarray
    beats: np.ndarray
    wave: np.ndarray | None = None
    atrial: np.ndarray | None = None      # absolute times of atrial depolarisations (P waves)


@dataclass
class CVSim:
    params: np.ndarray = field(default_factory=default_params)
    seed: int = 0
    dt: float = DT

    def __post_init__(self) -> None:
        self.y = _initial_state(self.params)
        self.hist = np.zeros(2 * cv.HIST_N)
        self.bt = np.zeros(cv.N_BT)  # beat in progress, carried across chunks
        self._fill_hist()
        self.rng = np.random.default_rng(self.seed)

    # ------------------------------------------------------------------ helpers
    def _fill_hist(self) -> None:
        g = lambda n: self.params[cv.PARAM_NAMES.index(n)]  # noqa: E731
        fcs = 0.5 * (g("br_fmin") + g("br_fmax"))
        fes = g("br_fesinf") + (g("br_fes0") - g("br_fesinf")) * np.exp(-g("br_kes") * fcs)
        self.hist[: cv.HIST_N] = fes
        self.hist[cv.HIST_N:] = g("br_fevref")

    def set_param(self, name: str, value: float) -> None:
        self.params[cv.PARAM_NAMES.index(name)] = value

    def get_param(self, name: str) -> float:
        return float(self.params[cv.PARAM_NAMES.index(name)])

    def get_state(self, name: str) -> float:
        return float(self.y[cv.STATE_NAMES.index(name)])

    @property
    def time(self) -> float:
        return float(self.y[cv.S_TIME])

    def blood_volume(self) -> float:
        return float(self.y[: 14].sum())

    def snapshot(self) -> dict:
        return {
            "params": self.params.copy(),
            "y": self.y.copy(),
            "hist": self.hist.copy(),
            "bt": self.bt.copy(),
            "rng": copy.deepcopy(self.rng.bit_generator.state),
            "seed": self.seed,
        }

    def restore(self, snap: dict) -> None:
        self.params = snap["params"].copy()
        self.y = snap["y"].copy()
        self.hist = snap["hist"].copy()
        self.bt = snap["bt"].copy() if "bt" in snap else np.zeros(cv.N_BT)
        self.rng = np.random.default_rng(snap["seed"])
        self.rng.bit_generator.state = copy.deepcopy(snap["rng"])

    # ------------------------------------------------------------------ running
    def run(self, seconds: float, wave_every: int = 0) -> ChunkResult:
        """Advance the model by `seconds`; return accumulators and beats."""
        nsteps = int(round(seconds / self.dt))
        acc = np.zeros(cv.N_ACC)
        nmax = max(cv.MAX_BEATS, int(seconds * 5.0) + 16)      # room for 300 events/min
        beats = np.zeros((nmax, cv.N_BEAT))
        aev = np.zeros(nmax)
        nw = (nsteps // wave_every + 1) if wave_every > 0 else 1
        wave = np.zeros((nw, cv.N_WAVE))
        # stochastic rhythm events consume uniforms; give each chunk a fresh supply
        n_u = int(seconds * 40) + 64
        if self.get_param("n_sd_sym") > 0.0 or self.get_param("n_sd_vag") > 0.0:
            n_u += 2 * int(seconds / cv.NOISE_DT) + 8     # central autonomic fluctuations
        u = self.rng.random(n_u)
        self.y[cv.S_RNG_PTR] = 0.0
        t0 = self.time
        whole = self.bt[cv.BT_VALID] > 0.5
        nb, nwr, na = cv.integrate_chunk(self.y, self.params, self.hist, u, self.dt, nsteps,
                                         acc, beats, wave, wave_every, self.bt, aev)
        # Every record is a whole beat once a beat is in progress across chunks; only the first chunk
        # after construction starts mid-beat, and its first record is dropped.
        first = 0 if whole else min(1, nb)
        if not np.all(np.isfinite(self.y)):
            bad = [cv.STATE_NAMES[i] for i in np.where(~np.isfinite(self.y))[0]]
            raise FloatingPointError(f"CV core diverged at t={self.time:.3f}s; non-finite: {bad[:6]}")
        return ChunkResult(t0, self.time, acc, beats[first:nb].copy(),
                           wave[:nwr].copy() if wave_every > 0 else None, aev[:na].copy())

    def settle(self, seconds: float = 60.0) -> None:
        """Run to (quasi) steady state, discarding outputs."""
        step = 10.0
        t = 0.0
        while t < seconds:
            self.run(min(step, seconds - t))
            t += step


def calibrate_reflex_reference(sim: "CVSim", rounds: int = 4, seconds: float = 40.0) -> None:
    """Make the baroreflex effector states zero at the resting operating point.

    With a pulsatile afferent input (Ursino 1998) the resting sympathetic sigma and
    vagal firing differ from their values at a constant pressure equal to the
    set-point. Nominal resistances, elastances and unstressed volumes are defined
    as resting values, so the reference sigma/vagal levels must be the actual
    resting ones. Iterate: run, measure, update references."""
    for _ in range(rounds):
        sim.settle(seconds)
        r = sim.run(20.0)
        T = r.t1 - r.t0
        sig = r.acc[cv.A_SIG] / T
        fev = r.acc[cv.A_F_EV] / T
        sim.set_param("br_sigref", sig)
        sim.set_param("br_fevref", fev)


def observables(res: ChunkResult) -> dict[str, float]:
    """Clinical observables averaged over one ChunkResult."""
    T = res.t1 - res.t0
    a = res.acc
    o: dict[str, float] = {}
    mean = lambda f: a[getattr(cv, "A_" + f.upper())] / T  # noqa: E731
    b = res.beats
    o["map_mmhg"] = mean("p_sa")
    o["cvp_mmhg"] = mean("p_ra")
    o["rap_mean_mmhg"] = o["cvp_mmhg"]
    o["mpap_mmhg"] = mean("p_pa")
    o["lap_mean_mmhg"] = mean("p_la")
    o["pcwp_mmhg"] = o["lap_mean_mmhg"]
    o["co_lpm"] = mean("q_av") * 60.0 / 1000.0
    o["coronary_flow_mlmin"] = mean("q_cor") * 60.0
    o["cerebral_flow_mlmin"] = mean("q_cer") * 60.0
    o["renal_blood_flow_mlmin"] = mean("q_ren") * 60.0
    o["splanchnic_flow_mlmin"] = mean("q_spl") * 60.0
    o["muscle_other_flow_mlmin"] = mean("q_oth") * 60.0
    o["blood_volume_ml"] = mean("v_total")
    o["pericardial_pressure_mmhg"] = mean("p_peri")
    # compartment pressures used by slow layers (absolute, mmHg)
    o["p_cer_mmhg"] = mean("p_cer")
    o["p_ren_mmhg"] = mean("p_ren")
    o["p_spl_mmhg"] = mean("p_spl")
    o["p_oth_mmhg"] = mean("p_oth")
    o["p_pc_mmhg"] = mean("p_pc")
    o["p_it_mmhg"] = mean("p_it")
    o["p_vc_mmhg"] = mean("p_vc")
    o["f_es"] = mean("f_es")
    o["f_ev"] = mean("f_ev")
    if len(b) >= 1:
        bb = b
        o["hr_bpm"] = 60.0 / bb[:, cv.B_RR].mean()
        o["sbp_mmhg"] = bb[:, cv.B_SBP].mean()
        o["dbp_mmhg"] = bb[:, cv.B_DBP].mean()
        o["pulse_pressure_mmhg"] = o["sbp_mmhg"] - o["dbp_mmhg"]
        o["lvedv_ml"] = bb[:, cv.B_EDV_LV].mean()
        o["lvesv_ml"] = bb[:, cv.B_ESV_LV].mean()
        o["sv_ml"] = bb[:, cv.B_SV_FWD].mean()
        o["lvef_pct"] = 100.0 * (o["lvedv_ml"] - o["lvesv_ml"]) / o["lvedv_ml"]
        o["rvedv_ml"] = bb[:, cv.B_EDV_RV].mean()
        o["rvesv_ml"] = bb[:, cv.B_ESV_RV].mean()
        o["rvef_pct"] = 100.0 * (o["rvedv_ml"] - o["rvesv_ml"]) / o["rvedv_ml"]
        o["lvedp_mmhg"] = bb[:, cv.B_LVEDP].mean()
        o["lvsp_mmhg"] = bb[:, cv.B_LV_SP].mean()
        o["pasp_mmhg"] = bb[:, cv.B_PA_SYS].mean()
        o["padp_mmhg"] = bb[:, cv.B_PA_DIA].mean()
        o["mr_regurgitant_volume_ml"] = bb[:, cv.B_REGURG_MV].mean()
        fwd = bb[:, cv.B_SV_FWD].mean()
        reg = o["mr_regurgitant_volume_ml"]
        o["mr_regurgitant_fraction"] = reg / (fwd + reg) if (fwd + reg) > 0 else 0.0
        # pulsus paradoxus: range of beat systolic pressure across respiration
        o["pulsus_paradoxus_mmhg"] = float(bb[:, cv.B_SBP].max() - bb[:, cv.B_SBP].min())
        o["rr_sd_ms"] = 1000.0 * bb[:, cv.B_RR].std()
    co_mls = mean("q_av")
    if co_mls > 0:
        o["svr_dyn_s_cm5"] = (o["map_mmhg"] - o["cvp_mmhg"]) / co_mls * 1333.22
        o["pvr_wood"] = (o["mpap_mmhg"] - o["pcwp_mmhg"]) / (co_mls * 60.0 / 1000.0)
        o["cpo_w"] = o["map_mmhg"] * o["co_lpm"] / 451.0
    return o
