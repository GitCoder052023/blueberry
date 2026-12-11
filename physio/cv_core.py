"""Cardiovascular core of the Blueberry physiology world.

A closed-loop, lumped-parameter (0-D) model of the human circulation, integrated
with a fixed-step RK4 scheme inside numba-compiled code.

Components
----------
* Four cardiac chambers (LA, LV, RA, RV): time-varying elastance with a nonlinear
  end-diastolic pressure-volume relation (EDPVR).
    P_tm = e(t) * Ees * (V - Vd) + (1 - e(t)) * P0 * (exp(lam * (V - V0)) - 1)
  Structure after Suga & Sagawa (time-varying elastance) and Smith et al. 2004
  (Med Eng Phys 26:131, minimal closed-loop model with pericardium).
* Four valves: forward flow is a state with inertance; pressure loss is
  viscous + Bernoulli (orifice) so stenosis can be represented by an effective
  orifice area (EOA). A separate regurgitant orifice gives backward leak.
    L dQ/dt = dP - R Q - B Q|Q|,  B = 3.98e-4 / EOA^2  [mmHg / (mL/s)^2, EOA in cm^2]
  (simplified Bernoulli: dP[mmHg] = 3.98 v^2, v[m/s] = 0.01 Q[mL/s] / EOA[cm^2]).
* Interventricular septum (Smith et al. 2004): the LV and RV share a septal wall whose
  deflection is solved each step from the trans-septal pressure, giving direct ventricular
  interaction (septal shift in RV overload, inspiratory LV underfilling in tamponade).
* Pericardium: shared exponential pressure on all four chambers as a function of
  total cardiac volume plus effusion volume (tamponade physiology emerges).
* Intrathoracic pressure varies with respiration and acts on the heart, the
  thoracic aorta, the pulmonary vessels and the thoracic great veins.
* Systemic circulation: aortic root -> systemic arteries -> four parallel organ
  beds (cerebral, renal, splanchnic, other) -> thoracic great veins -> RA, plus a
  coronary branch from the aortic root to the RA with systolic compression.
* Pulmonary circulation: pulmonary arteries -> capillaries -> veins -> LA.
* Arterial baroreflex after Ursino 1998 (Am J Physiol 275:H1733): afferent
  carotid-sinus firing, sympathetic and vagal efferents with pure delays and
  first-order effector dynamics acting on heart period, ventricular
  contractility, arteriolar resistances and venous unstressed volumes. Effector
  gains are expressed relative to this model's own resting values.
* Rhythm generator: sinus, atrial fibrillation (AV-node refractoriness model),
  complete heart block (AV dissociation with escape rhythm), ventricular
  tachycardia, and VF/asystole. Beats are generated inside the compiled loop so
  autonomic and drug effects act beat-to-beat.

Units: pressure mmHg, volume mL, flow mL/s, time s, elastance mmHg/mL,
resistance mmHg*s/mL, inertance mmHg*s^2/mL.

All parameters are documented (with source keys or the label `calibrated`) in
`physio/params.py`.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

# ---------------------------------------------------------------------------
# State layout
# ---------------------------------------------------------------------------
STATE_NAMES = [
    # integrated ODE states (RK4) -------------------------------------------
    "V_la", "V_lv", "V_ra", "V_rv",
    "V_ao", "V_sa",
    "V_cer", "V_ren", "V_spl", "V_oth",
    "V_vc",
    "V_pa", "V_pc", "V_pv",
    "Q_mv", "Q_av", "Q_tv", "Q_pv",
    # reflex states (explicit Euler per step) -------------------------------
    "br_pcs", "br_pprev",
    "x_elv", "x_erv", "x_rspl", "x_roth", "x_vuspl", "x_vuoth", "x_ts", "x_tv",
    # rhythm / timing --------------------------------------------------------
    "t_a", "t_v", "sinus_phase", "rr_prev", "t_avn", "av_timer",
    "resp_phase", "next_imp", "esc_phase", "tc_v_cur", "tr_v_cur",
    "hist_ptr", "hist_acc", "time", "rng_ptr",
    # algebraic: interventricular septum deflection volume (Newton warm start)
    "v_spt",
    # actual pericardial effusion volume (follows peri_veff at most peri_rate mL/s)
    "v_eff",
    # central autonomic fluctuations (relative; Ornstein-Uhlenbeck) and their update timer
    "n_sym", "n_vag", "n_acc",
    # this beat's double-Hill ventricular activation time constants (s) and normalising factor
    "dh_t1", "dh_t2", "dh_k",
    # absolute time of the atrial depolarisation now crossing the AV junction (for the PR record)
    "t_a_cond",
    # His-Purkinje: countdown from His to ventricular activation (s, -1 idle) and time since its last
    # excitation (s). t_avn above is the time since the AV node last conducted (its recovery time).
    "hv_timer", "t_his",
    # LV and RV volumes at the last ventricular activation (end-diastole; reference for AV-plane descent)
    "avp_ref_lv", "avp_ref_rv",
]
N_DYN = 18
for _i, _n in enumerate(STATE_NAMES):
    globals()["S_" + _n.upper()] = _i
N_STATE = len(STATE_NAMES)

# ---------------------------------------------------------------------------
# Parameter layout
# ---------------------------------------------------------------------------
PARAM_NAMES = [
    # chambers: ESPVR (Ees, Vd) and EDPVR (P0, lam, V0)
    "lv_ees", "lv_vd", "lv_p0", "lv_lam", "lv_v0",
    "rv_ees", "rv_vd", "rv_p0", "rv_lam", "rv_v0",
    "la_ees", "la_vd", "la_p0", "la_lam", "la_v0",
    "ra_ees", "ra_vd", "ra_p0", "ra_lam", "ra_v0",
    # interventricular septum (Smith 2004): ESPVR and symmetric (sinh) passive curve
    "spt_ees", "spt_vd", "spt_p0", "spt_lam", "spt_v0",
    # activation timing (s); ventricular times scale with sqrt(previous RR)
    "tc_v", "tr_v", "tc_a", "tr_a",
    # pericardium
    "peri_p0", "peri_lam", "peri_v0", "peri_veff", "peri_rate",
    # valves: effective orifice area (cm2), inertance, viscous R, regurgitant orifice (cm2)
    "mv_eoa", "mv_l", "mv_r", "mv_reg",
    "av_eoa", "av_l", "av_r", "av_reg",
    "tv_eoa", "tv_l", "tv_r", "tv_reg",
    "pv_eoa", "pv_l", "pv_r", "pv_reg",
    # systemic vasculature
    "ao_c", "ao_v0", "r_ao_sa",
    "sa_c", "sa_v0",
    "cer_ra", "cer_c", "cer_v0", "cer_rv",
    "ren_ra", "ren_c", "ren_v0", "ren_rv",
    "spl_ra", "spl_c", "spl_v0", "spl_rv",
    "oth_ra", "oth_c", "oth_v0", "oth_rv",
    "cor_r", "cor_k",
    "vc_c", "vc_v0", "r_vc_ra",
    # pulmonary vasculature
    "pa_c", "pa_v0", "r_pa_pc", "pc_c", "pc_v0", "r_pc_pv", "pv_c", "pv_v0", "r_pv_la",
    # thorax / respiration mechanics; abdominal pressure rises when the diaphragm descends
    "pit0", "pit_amp", "resp_rate", "k_abd",
    # breath shape: inspiratory fraction of the breath (0 = legacy symmetric cosine breath) and the point of
    # expiration (fraction of expiratory time) where expiratory flow peaks
    "resp_ti", "resp_te_peak",
    # lung time constant (lung resistance x compliance, s): pleural pressure falls with lung volume plus the
    # flow-resistive drop, so it leads the volume curve
    "lung_tau",
    # baroreflex (Ursino 1998 structure)
    "br_on", "br_pn", "br_ka", "br_fmin", "br_fmax", "br_tauz", "br_taup",
    "br_fes0", "br_fesinf", "br_kes", "br_fev0", "br_fevinf", "br_fcs0", "br_kev", "br_fesmin",
    "br_sigref", "br_fevref",
    "g_elv", "tau_elv", "d_elv",
    "g_erv", "tau_erv", "d_erv",
    "g_rspl", "tau_rspl", "d_rspl",
    "g_roth", "tau_roth", "d_roth",
    "g_vuspl", "tau_vuspl", "d_vuspl",
    "g_vuoth", "tau_vuoth", "d_vuoth",
    "g_ts", "tau_ts", "d_ts",
    "g_tv", "tau_tv", "d_tv",
    "t0_heart",
    # slow-layer / drug / disease multipliers (1 = no effect)
    "m_elv", "m_erv", "m_ela", "m_era",
    "m_rspl", "m_roth", "m_rren", "m_rcer",
    "m_vu", "m_hp",
    # rhythm
    "rhythm", "af_rate", "avn_conceal",
    "esc_j_rate", "esc_v_rate", "esc_site", "vt_rate", "vt_eff",
    # hydrostatics: tilt angle factor (0 supine, 1 upright) and column heights (cm)
    "tilt",
    # atrial pacing: fixed atrial rate (bpm) overriding the sinus node; 0 = off
    "pace_rate",
    # abdominal venous waterfall: intra-abdominal pressure (end-expiration, mmHg) and the share of
    # 'other' (muscle/skin) venous return that drains through the abdominal inferior vena cava
    "iap0", "ivc_oth_frac",
    # extra intra-abdominal pressure from abdominal-wall contraction (straining, Valsalva), mmHg; it
    # surrounds the splanchnic and renal beds and the abdominal inferior vena cava
    "iap_ext",
    # heart-rate variability: respiratory gating of cardiac vagal outflow (depth per unit lung inflation,
    # inflation measured as pleural-pressure fall over rsa_ref mmHg) and slow random fluctuation of
    # sympathetic and vagal drive (relative SD, correlation time s)
    "rsa_k", "rsa_ref", "n_sd_sym", "n_sd_vag", "n_tau",
    # ventricular activation curve: 0 = raised cosine (tc_v, tr_v); 1 = double Hill (Stergiopulos shape:
    # contraction Hill with time constant v_tau1 and exponent v_m1, times relaxation Hill with v_tau2, v_m2;
    # time constants in s at RR 1 s, scaled by sqrt(RR) like tc_v)
    "act_shape", "v_tau1", "v_tau2", "v_m1", "v_m2",
    # AV conduction of sinus/paced and AF impulses: intra-atrial time to the node (pa_t); nodal recovery
    # curve AH = ah_min + avn_alpha * exp(-R / avn_tau), R = time since the node last conducted, block
    # when R < avn_theta; His-Purkinje time hv_t and refractory period hp_erp with beat-to-beat jitter
    # hp_jit (relative SD). All nodal times scale with autonomic tone (avn_kv, avn_ks: fractional change
    # per fractional change of the resting sinus heart period from the vagal and sympathetic limbs) and
    # with the drug/disease multiplier m_avn.
    "pa_t", "ah_min", "avn_alpha", "avn_tau", "avn_theta", "hv_t", "hp_erp", "hp_jit", "avn_kv", "avn_ks",
    "m_avn",
    # atrial electromechanical delay: atrial depolarisation onset (P onset) to the start of atrial contraction
    "a_emd",
    # atrioventricular-plane coupling: fraction of the volume a ventricle has ejected since end-diastole that
    # is added to its atrium's capacity (the AV plane descends in systole and returns in diastole)
    "k_avp", "k_tvp",
    # pulmonary veins: exponential pressure-volume relation when pv_lam > 0 (compliance falls as pressure rises),
    # P = pv_p0 (exp(pv_lam (V - pv_v0)) - 1); linear with pv_c when pv_lam = 0
    "pv_lam", "pv_p0",
    # pulmonary-vein ostia: total ostial area (cm2; 0 = purely resistive inflow) and the fractional fall in that
    # area at peak atrial activation (the veins' myocardial sleeves narrow the ostia while the atrium contracts)
    "pv_area", "pv_orif",
    # interatrial electromechanical delay: the left atrium starts contracting this long after the right (s; 0 = both
    # together). The sinus impulse reaches the left atrium last, so its contraction lags the right atrium's.
    "a_ia",
]
for _i, _n in enumerate(PARAM_NAMES):
    globals()["P_" + _n.upper()] = _i
N_PARAM = len(PARAM_NAMES)

RHYTHM_SINUS, RHYTHM_AF, RHYTHM_CHB, RHYTHM_VT, RHYTHM_ARREST = 0, 1, 2, 3, 4

# History ring buffer for reflex pure delays
HIST_DT = 0.05          # s between samples
NOISE_DT = 0.1          # s between updates of the central autonomic fluctuations
HIST_N = 128            # samples per signal (6.4 s window)
# signal 0: sympathetic efferent firing; signal 1: vagal efferent firing

# Per-beat record fields
BEAT_FIELDS = [
    "t_onset", "rr", "edv_lv", "esv_lv", "sv_fwd", "regurg_mv", "regurg_av",
    "sbp", "dbp", "lv_sp", "lvedp", "edv_rv", "esv_rv", "pa_sys", "pa_dia",
    "la_max", "ra_max", "ao_sys", "ao_dia", "map_beat", "pit_mean",
    # electrical origin of the beat (ORIGIN_*) and its PR interval in s (-1 if not conducted from a P wave)
    "origin", "pr",
]
for _i, _n in enumerate(BEAT_FIELDS):
    globals()["B_" + _n.upper()] = _i
N_BEAT = len(BEAT_FIELDS)
MAX_BEATS = 512          # minimum rows of the per-chunk beat array (the caller sizes it to the chunk)
ORIGIN_SINUS, ORIGIN_AF, ORIGIN_ESCAPE, ORIGIN_VT, ORIGIN_VESC = 0, 1, 2, 3, 4   # ESCAPE = junctional

# Running per-beat trackers carried across chunks (so a beat that spans a chunk boundary, e.g. at a
# parameter change, is recorded whole). Slot 0 marks the array as holding a beat in progress.
BT_FIELDS = [
    "valid", "t0", "sbp", "dbp", "lvsp", "esv", "esv_rv", "pas", "pad", "lamax", "ramax", "aos", "aod",
    "sv", "mreg", "areg", "psum", "pit", "tsum", "edv", "edv_rv", "lvedp", "origin", "pr",
]
for _i, _n in enumerate(BT_FIELDS):
    globals()["BT_" + _n.upper()] = _i
N_BT = len(BT_FIELDS)

# Chunk accumulator fields (time integrals unless noted)
ACC_FIELDS = [
    "p_sa", "p_ao", "p_ra", "p_rv", "p_pa", "p_pc", "p_pv", "p_la", "p_lv", "p_vc",
    "p_cer", "p_ren", "p_spl", "p_oth", "p_peri", "p_it",
    "q_av", "q_ao_sa", "q_cer", "q_ren", "q_spl", "q_oth", "q_cor", "q_pulm",
    "q_vc_ra", "q_mvreg", "q_avreg", "q_tvreg", "q_pvreg",
    "v_total", "e_lv", "f_es", "f_ev", "sig", "hp",
    "p_sa_max", "p_sa_min",   # extremes (not integrals)
]
for _i, _n in enumerate(ACC_FIELDS):
    globals()["A_" + _n.upper()] = _i
N_ACC = len(ACC_FIELDS)

WAVE_FIELDS = ["t", "p_sa", "p_ao", "p_lv", "p_la", "p_ra", "p_rv", "p_pa", "v_lv", "v_rv",
               "q_av", "q_mv", "e_lv", "e_la", "p_it", "p_peri",
               # venous return into the thoracic great veins, split into the superior (head and the upper
               # share of the 'other' bed) and inferior (kidney, splanchnic, lower 'other') caval inflows;
               # great veins to right atrium; tricuspid forward flow (all mL/s)
               "q_svc", "q_ivc", "q_vc_ra", "q_tv", "q_pv",
               # splanchnic (hepatic-vein) outflow; IVC below the hepatic veins (renal plus the lower share
               # of the 'other' bed); pulmonary veins to left atrium (all mL/s)
               "q_hv", "q_ivc_infra", "q_pvein",
               # left- and right-atrial volumes (mL)
               "v_la", "v_ra",
               # right-atrial activation (e_la is the left atrium's; they differ by a_ia)
               "e_ra"]
N_WAVE = len(WAVE_FIELDS)

MMHG_V2 = 3.98e-4  # Bernoulli coefficient (see module docstring)


# ---------------------------------------------------------------------------
# Compiled helpers
# ---------------------------------------------------------------------------
@njit(cache=True, fastmath=False)
def _act(t, tc, tr):
    """Raised-cosine activation: rise over tc, decay over tr, 0 after."""
    if t < 0.0:
        return 0.0
    if t < tc:
        return 0.5 * (1.0 - math.cos(math.pi * t / tc))
    if t < tc + tr:
        return 0.5 * (1.0 + math.cos(math.pi * (t - tc) / tr))
    return 0.0


@njit(cache=True)
def _inflation(ph, ti, th):
    """Lung inflation over one breath, 0 at end-expiration and 1 at end-inspiration; pleural pressure is
    pit0 - pit_amp * inflation. ti <= 0: legacy symmetric raised-cosine breath. Otherwise inspiration
    (phase 0..ti) is a half-cosine rise (half-sine flow) and expiration a braked emptying: with s the
    fraction of expiratory time, the exhaled fraction is 1 - (1 + s/th) exp(-s/th), rescaled to 1 at s = 1.
    Expiratory flow is then zero at the start of expiration (inspiratory muscles still brake it), peaks at
    s = th and decays, and the pressure is back at its end-expiratory level when the next breath starts."""
    if ti <= 0.0:
        return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph))
    if ph < ti:
        return 0.5 * (1.0 - math.cos(math.pi * ph / ti))
    u = (ph - ti) / ((1.0 - ti) * th)
    big_u = 1.0 / th
    return 1.0 - (1.0 - (1.0 + u) * math.exp(-u)) / (1.0 - (1.0 + big_u) * math.exp(-big_u))


@njit(cache=True)
def _inflation_rate(ph, ti, th):
    """d(_inflation)/d(phase): the airflow shape, positive in inspiration and negative in expiration."""
    if ti <= 0.0:
        return math.pi * math.sin(2.0 * math.pi * ph)
    if ph < ti:
        return 0.5 * math.pi / ti * math.sin(math.pi * ph / ti)
    a = (1.0 - ti) * th
    u = (ph - ti) / a
    big_u = 1.0 / th
    return -u * math.exp(-u) / (a * (1.0 - (1.0 + big_u) * math.exp(-big_u)))


@njit(cache=True)
def _pleural_fall(ph, ti, th, tau_hz):
    """Fall of pleural pressure below its end-expiratory level, in units of the elastic swing pit_amp:
    lung volume (elastic recoil) plus the flow-resistive part, lung time constant x airflow.
    tau_hz = lung_tau x breaths per second (airflow is d(inflation)/d(phase) x breaths per second)."""
    return _inflation(ph, ti, th) + tau_hz * _inflation_rate(ph, ti, th)


@njit(cache=True)
def _inflation_mean(ti, th):
    """Mean of _inflation over a breath (closed form of the expiratory integral)."""
    if ti <= 0.0:
        return 0.5
    big_u = 1.0 / th
    e = math.exp(-big_u)
    f1 = 1.0 - (1.0 + big_u) * e
    mean_f = 1.0 - th * (2.0 - (2.0 + big_u) * e)
    return 0.5 * ti + (1.0 - ti) * (1.0 - mean_f / f1)


@njit(cache=True)
def _dhill(t, t1, t2, m1, m2):
    """Double-Hill activation before normalisation: a contraction Hill function (rises from 0 with time
    constant t1) times a relaxation Hill function (falls steeply around t2)."""
    if t <= 0.0:
        return 0.0
    g1 = (t / t1) ** m1
    g2 = (t / t2) ** m2
    return (g1 / (1.0 + g1)) / (1.0 + g2)


@njit(cache=True)
def _dhill_norm(t1, t2, m1, m2):
    """1 / peak of the double-Hill product (grid search over 0..2*t2; the peak is flat, so the grid error
    is far below 0.1%)."""
    best = 0.0
    n = 400
    for i in range(1, n + 1):
        v = _dhill(2.0 * t2 * i / n, t1, t2, m1, m2)
        if v > best:
            best = v
    return 1.0 / best if best > 0.0 else 1.0


@njit(cache=True)
def _vact(t, tc, tr, shape, t1, t2, m1, m2, k):
    """Ventricular activation 0..1 for the chosen curve shape."""
    if shape > 0.5:
        return _dhill(t, t1, t2, m1, m2) * k
    return _act(t, tc, tr)


@njit(cache=True)
def _ped(v, p0, lam, v0):
    x = lam * (v - v0)
    if x > 30.0:
        x = 30.0
    return p0 * (math.exp(x) - 1.0)


@njit(cache=True)
def _chamber_p(v, e, ees, vd, p0, lam, v0):
    return e * ees * (v - vd) + (1.0 - e) * _ped(v, p0, lam, v0)


@njit(cache=True)
def _reg_flow(dp, eoa):
    """Regurgitant (leak) flow through an orifice of area eoa (cm2); dp = up - down.
    Only backward leak is represented (flow when dp < 0). Smoothed near dp = 0."""
    if eoa <= 0.0 or dp >= 0.0:
        return 0.0
    k = eoa / math.sqrt(MMHG_V2)  # mL/s per sqrt(mmHg)
    return k * dp / math.sqrt(-dp + 0.5)


@njit(cache=True)
def _smax(a, b, eps):
    """Smooth maximum of a and b (width eps, mmHg)."""
    d = a - b
    return 0.5 * (a + b + math.sqrt(d * d + eps * eps))


@njit(cache=True)
def _valve_dq(q, dp, l, r, eoa):
    b = MMHG_V2 / (eoa * eoa)
    dq = (dp - r * q - b * q * abs(q)) / l
    if q <= 0.0 and dq < 0.0:
        return 0.0
    return dq


@njit(cache=True)
def _septum(v_lv, v_rv, e, p, mult_l, mult_r, vs, out):
    """Ventricular interaction through the septum (after Smith et al. 2004).

    Total chamber volumes V_lv, V_rv; septal deflection V_spt (positive = toward the RV).
    Free-wall volumes: V_lvf = V_lv - V_spt, V_rvf = V_rv + V_spt. The septum obeys its own
    elastance relation P_spt(V_spt) = P_lvf - P_rvf (trans-septal pressure). Solved by Newton
    from the previous V_spt. Writes [P_lvf, P_rvf, V_spt] (transmural to pericardium) to out."""
    ees_l = p[P_LV_EES] * mult_l
    ees_r = p[P_RV_EES] * mult_r
    ees_s = p[P_SPT_EES] * mult_l
    pl = 0.0
    pr = 0.0
    for _it in range(30):
        vl = v_lv - vs
        vr = v_rv + vs
        xl = p[P_LV_LAM] * (vl - p[P_LV_V0])
        if xl > 30.0:
            xl = 30.0
        el = math.exp(xl)
        pl = e * ees_l * (vl - p[P_LV_VD]) + (1.0 - e) * p[P_LV_P0] * (el - 1.0)
        dpl = e * ees_l + (1.0 - e) * p[P_LV_P0] * p[P_LV_LAM] * el
        xr = p[P_RV_LAM] * (vr - p[P_RV_V0])
        if xr > 30.0:
            xr = 30.0
        er = math.exp(xr)
        pr = e * ees_r * (vr - p[P_RV_VD]) + (1.0 - e) * p[P_RV_P0] * (er - 1.0)
        dpr = e * ees_r + (1.0 - e) * p[P_RV_P0] * p[P_RV_LAM] * er
        xs = p[P_SPT_LAM] * (vs - p[P_SPT_V0])
        if xs > 30.0:
            xs = 30.0
        if xs < -30.0:
            xs = -30.0
        sp = math.exp(xs)
        sm = math.exp(-xs)
        ps = e * ees_s * (vs - p[P_SPT_VD]) + (1.0 - e) * p[P_SPT_P0] * (sp - sm)
        dps = e * ees_s + (1.0 - e) * p[P_SPT_P0] * p[P_SPT_LAM] * (sp + sm)
        f = ps - pl + pr
        dv = f / (dps + dpl + dpr)
        vs -= dv
        if abs(dv) < 1e-9:
            break
    out[0] = pl
    out[1] = pr
    out[2] = vs


@njit(cache=True)
def _derivs(y, p, eff, e_lv, e_rv, e_la, e_ra, pit, pel, dy, pr, fl, vs_ws, v_eff):
    """Time derivatives of the N_DYN integrated states.
    pit: pleural pressure; pel: its elastic (lung-volume) fall below end-expiration, which the diaphragm's
    descent and so the abdominal pressure swing follow.
    eff: effective (reflex/drug-modified) values
         [elv_mult, erv_mult, r_spl, r_oth, r_ren, r_cer, vu_spl, vu_oth]
    pr: scratch for pressures (15); fl: scratch for flows (16)."""
    # temporarily apply reflex-modified unstressed volumes / elastance multipliers
    _pressures_eff(y, p, eff, e_lv, e_rv, e_la, e_ra, pit, pel, pr, vs_ws, v_eff)
    p_la, p_lv, p_ra, p_rv = pr[0], pr[1], pr[2], pr[3]
    p_ao, p_sa = pr[4], pr[5]
    p_cer, p_ren, p_spl, p_oth = pr[6], pr[7], pr[8], pr[9]
    p_vc, p_pa, p_pc, p_pv = pr[10], pr[11], pr[12], pr[13]

    q_mv, q_av, q_tv, q_pv = y[14], y[15], y[16], y[17]
    q_mvreg = _reg_flow(p_la - p_lv, p[P_MV_REG])
    q_avreg = _reg_flow(p_lv - p_ao, p[P_AV_REG])
    q_tvreg = _reg_flow(p_ra - p_rv, p[P_TV_REG])
    q_pvreg = _reg_flow(p_rv - p_pa, p[P_PV_REG])

    q_ao_sa = (p_ao - p_sa) / p[P_R_AO_SA]
    q_cer_a = (p_sa - p_cer) / eff[5]
    q_ren_a = (p_sa - p_ren) / eff[4]
    q_spl_a = (p_sa - p_spl) / eff[2]
    q_oth_a = (p_sa - p_oth) / eff[3]
    # The abdominal inferior vena cava is collapsible: when thoracic great-vein pressure falls below
    # intra-abdominal pressure it behaves as a Starling resistor (vascular waterfall), so abdominal
    # venous return stops rising as right atrial pressure falls further.
    p_abd = p[P_IAP0] + p[P_K_ABD] * pel + p[P_IAP_EXT]
    p_ivc = _smax(p_vc, p_abd, 0.3)
    f_ivc = p[P_IVC_OTH_FRAC]
    q_cer_v = (p_cer - p_vc) / p[P_CER_RV]
    q_ren_v = (p_ren - p_ivc) / p[P_REN_RV]
    q_spl_v = (p_spl - p_ivc) / p[P_SPL_RV]
    # 'other' bed drains through two parallel paths with the same total resistance: share f_ivc into the
    # abdominal IVC (behind the waterfall), the rest straight into the thoracic great veins
    q_oth_ivc = f_ivc * (p_oth - p_ivc) / p[P_OTH_RV]
    q_oth_svc = (1.0 - f_ivc) * (p_oth - p_vc) / p[P_OTH_RV]
    q_oth_v = q_oth_ivc + q_oth_svc
    q_cor = (p_ao - p_ra) / (p[P_COR_R] * (1.0 + p[P_COR_K] * e_lv))
    q_vc_ra = (p_vc - p_ra) / p[P_R_VC_RA]
    q_pa_pc = (p_pa - p_pc) / p[P_R_PA_PC]
    q_pc_pv = (p_pc - p_pv) / p[P_R_PC_PV]
    # vein-to-atrium inflow: viscous resistance plus, when an ostial area is set, a Bernoulli (orifice) loss over the
    # ostia, whose area narrows while the atrium contracts; |dP| = r q + k q^2 solved for q (stable root form)
    dp_pvla = p_pv - p_la
    if p[P_PV_AREA] > 0.0:
        a_o = p[P_PV_AREA] * (1.0 - p[P_PV_ORIF] * e_la)
        k_o = MMHG_V2 / (a_o * a_o)
        x_o = abs(dp_pvla)
        q_o = 2.0 * x_o / (p[P_R_PV_LA] + math.sqrt(p[P_R_PV_LA] * p[P_R_PV_LA] + 4.0 * k_o * x_o))
        q_pv_la = q_o if dp_pvla >= 0.0 else -q_o
    else:
        q_pv_la = dp_pvla / p[P_R_PV_LA]

    dy[0] = q_pv_la - (q_mv + q_mvreg)
    dy[1] = (q_mv + q_mvreg) - (q_av + q_avreg)
    dy[2] = q_vc_ra + q_cor - (q_tv + q_tvreg)
    dy[3] = (q_tv + q_tvreg) - (q_pv + q_pvreg)
    dy[4] = (q_av + q_avreg) - q_ao_sa - q_cor
    dy[5] = q_ao_sa - q_cer_a - q_ren_a - q_spl_a - q_oth_a
    dy[6] = q_cer_a - q_cer_v
    dy[7] = q_ren_a - q_ren_v
    dy[8] = q_spl_a - q_spl_v
    dy[9] = q_oth_a - q_oth_v
    dy[10] = q_cer_v + q_ren_v + q_spl_v + q_oth_v - q_vc_ra
    dy[11] = (q_pv + q_pvreg) - q_pa_pc
    dy[12] = q_pa_pc - q_pc_pv
    dy[13] = q_pc_pv - q_pv_la
    dy[14] = _valve_dq(q_mv, p_la - p_lv, p[P_MV_L], p[P_MV_R], p[P_MV_EOA])
    dy[15] = _valve_dq(q_av, p_lv - p_ao, p[P_AV_L], p[P_AV_R], p[P_AV_EOA])
    dy[16] = _valve_dq(q_tv, p_ra - p_rv, p[P_TV_L], p[P_TV_R], p[P_TV_EOA])
    dy[17] = _valve_dq(q_pv, p_rv - p_pa, p[P_PV_L], p[P_PV_R], p[P_PV_EOA])

    fl[0] = q_ao_sa
    fl[1] = q_cer_a
    fl[2] = q_ren_a
    fl[3] = q_spl_a
    fl[4] = q_oth_a
    fl[5] = q_cor
    fl[6] = q_vc_ra
    fl[7] = q_pa_pc
    fl[8] = q_mvreg
    fl[9] = q_avreg
    fl[10] = q_tvreg
    fl[11] = q_pvreg
    fl[12] = q_cer_v + q_oth_svc
    fl[13] = q_ren_v + q_spl_v + q_oth_ivc
    fl[14] = q_spl_v
    fl[15] = q_ren_v + q_oth_ivc
    fl[16] = q_pv_la


@njit(cache=True)
def _pressures_eff(y, p, eff, e_lv, e_rv, e_la, e_ra, pit, pel, out, vs_ws, v_eff):
    v_heart = y[0] + y[1] + y[2] + y[3]
    p_peri = _ped(v_heart + v_eff, p[P_PERI_P0], p[P_PERI_LAM], p[P_PERI_V0])
    ext = p_peri + pit
    v_la, v_ra = y[0], y[2]
    if eff[8] > 0.0:
        v_la = v_la - p[P_K_AVP] * (eff[8] - y[1])
    if eff[9] > 0.0:
        v_ra = v_ra - p[P_K_TVP] * (eff[9] - y[3])
    out[0] = _chamber_p(v_la, e_la, p[P_LA_EES] * p[P_M_ELA], p[P_LA_VD], p[P_LA_P0], p[P_LA_LAM], p[P_LA_V0]) + ext
    out[2] = _chamber_p(v_ra, e_ra, p[P_RA_EES] * p[P_M_ERA], p[P_RA_VD], p[P_RA_P0], p[P_RA_LAM], p[P_RA_V0]) + ext
    _septum(y[1], y[3], e_lv, p, eff[0], eff[1], vs_ws, out[15:18])
    out[1] = out[15] + ext
    out[3] = out[16] + ext
    out[4] = (y[4] - p[P_AO_V0]) / p[P_AO_C] + pit
    out[5] = (y[5] - p[P_SA_V0]) / p[P_SA_C]
    out[6] = (y[6] - p[P_CER_V0]) / p[P_CER_C]
    # kidneys (retroperitoneal) and splanchnic bed both sit inside the abdomen: each feels the respiratory
    # swing of abdominal pressure and any external intra-abdominal pressure
    p_abd_swing = p[P_K_ABD] * pel
    out[7] = (y[7] - p[P_REN_V0]) / p[P_REN_C] + p_abd_swing + p[P_IAP_EXT]
    out[8] = (y[8] - eff[6]) / p[P_SPL_C] + p_abd_swing + p[P_IAP_EXT]
    out[9] = (y[9] - eff[7]) / p[P_OTH_C]
    out[10] = (y[10] - p[P_VC_V0]) / p[P_VC_C] + pit
    out[11] = (y[11] - p[P_PA_V0]) / p[P_PA_C] + pit
    out[12] = (y[12] - p[P_PC_V0]) / p[P_PC_C] + pit
    if p[P_PV_LAM] > 0.0:
        out[13] = _ped(y[13], p[P_PV_P0], p[P_PV_LAM], p[P_PV_V0]) + pit
    else:
        out[13] = (y[13] - p[P_PV_V0]) / p[P_PV_C] + pit
    out[14] = p_peri


@njit(cache=True)
def _hist_get(hist, ptr, sig, delay):
    """Value of signal `sig` `delay` seconds ago from the ring buffer."""
    k = int(delay / HIST_DT + 0.5)
    if k > HIST_N - 1:
        k = HIST_N - 1
    idx = (ptr - k) % HIST_N
    return hist[sig * HIST_N + idx]


@njit(cache=True)
def _symp_sigma(fes, fesmin):
    if fes < fesmin:
        return 0.0
    return math.log(fes - fesmin + 1.0)


@njit(cache=True)
def _next_u(y, u):
    """Consume the next pre-generated uniform random number (deterministic)."""
    i = int(y[S_RNG_PTR])
    if i >= u.shape[0]:
        return 0.5
    y[S_RNG_PTR] = i + 1
    return u[i]


@njit(cache=True)
def integrate_chunk(y, p, hist, u, dt, nsteps, acc, beats, wave, wave_every, bt, aev):
    """Advance the cardiovascular core by nsteps * dt seconds.

    y      : state vector (N_STATE), modified in place
    p      : parameter vector (N_PARAM)
    hist   : reflex history ring buffer (2 * HIST_N), modified in place
    u      : pre-generated uniform random numbers for stochastic rhythm events
    acc    : accumulator array (N_ACC), zeroed by caller; integrals over the chunk
    beats  : (n, N_BEAT) per-beat records; returns number of completed beats
    wave   : (nw, N_WAVE) waveform samples if wave_every > 0
    bt     : beat-in-progress trackers carried across chunks
    aev    : (m,) absolute times of atrial depolarisations (P waves) in this chunk
    Returns (n_beats, n_wave, n_atrial_events).
    """
    k1 = np.zeros(N_DYN)
    k2 = np.zeros(N_DYN)
    k3 = np.zeros(N_DYN)
    k4 = np.zeros(N_DYN)
    ytmp = np.zeros(N_DYN)
    pr = np.zeros(18)
    fl = np.zeros(17)
    eff = np.zeros(10)

    nb = 0
    nw = 0
    na = 0
    acc[A_P_SA_MAX] = -1e9
    acc[A_P_SA_MIN] = 1e9

    # running per-beat trackers
    b_sbp = -1e9
    b_dbp = 1e9
    b_lvsp = -1e9
    b_esv = 1e9
    b_esv_rv = 1e9
    b_pas = -1e9
    b_pad = 1e9
    b_lamax = -1e9
    b_ramax = -1e9
    b_aos = -1e9
    b_aod = 1e9
    b_sv = 0.0
    b_mreg = 0.0
    b_areg = 0.0
    b_psum = 0.0
    b_pit = 0.0
    b_tsum = 0.0
    b_edv = y[S_V_LV]
    b_edv_rv = y[S_V_RV]
    b_lvedp = 0.0
    b_origin = 0.0
    b_pr = -1.0
    b_t0 = y[S_TIME]
    if bt[BT_VALID] > 0.5:
        b_t0 = bt[BT_T0]
        b_sbp = bt[BT_SBP]
        b_dbp = bt[BT_DBP]
        b_lvsp = bt[BT_LVSP]
        b_esv = bt[BT_ESV]
        b_esv_rv = bt[BT_ESV_RV]
        b_pas = bt[BT_PAS]
        b_pad = bt[BT_PAD]
        b_lamax = bt[BT_LAMAX]
        b_ramax = bt[BT_RAMAX]
        b_aos = bt[BT_AOS]
        b_aod = bt[BT_AOD]
        b_sv = bt[BT_SV]
        b_mreg = bt[BT_MREG]
        b_areg = bt[BT_AREG]
        b_psum = bt[BT_PSUM]
        b_pit = bt[BT_PIT]
        b_tsum = bt[BT_TSUM]
        b_edv = bt[BT_EDV]
        b_edv_rv = bt[BT_EDV_RV]
        b_lvedp = bt[BT_LVEDP]
        b_origin = bt[BT_ORIGIN]
        b_pr = bt[BT_PR]
    b_rr = y[S_RR_PREV]

    rhythm = int(p[P_RHYTHM] + 0.5)

    for step in range(nsteps):
        # ---------------- reflex effector values (effective parameters) ----------
        eff[0] = p[P_M_ELV] * (1.0 + y[S_X_ELV])
        eff[1] = p[P_M_ERV] * (1.0 + y[S_X_ERV])
        eff[2] = p[P_SPL_RA] * p[P_M_RSPL] * (1.0 + y[S_X_RSPL])
        eff[3] = p[P_OTH_RA] * p[P_M_ROTH] * (1.0 + y[S_X_ROTH])
        eff[4] = p[P_REN_RA] * p[P_M_RREN] * (1.0 + 0.5 * y[S_X_ROTH])
        eff[5] = p[P_CER_RA] * p[P_M_RCER]
        eff[6] = (p[P_SPL_V0] + y[S_X_VUSPL]) * p[P_M_VU]
        eff[7] = (p[P_OTH_V0] + y[S_X_VUOTH]) * p[P_M_VU]
        eff[8] = y[S_AVP_REF_LV]
        eff[9] = y[S_AVP_REF_RV]
        if eff[2] < 0.05:
            eff[2] = 0.05
        if eff[3] < 0.05:
            eff[3] = 0.05
        if eff[4] < 0.05:
            eff[4] = 0.05

        # ---------------- rhythm events ----------------------------------------
        hp = (p[P_T0_HEART] + y[S_X_TS] + y[S_X_TV]) * p[P_M_HP]
        if hp < 0.25:
            hp = 0.25
        # AV-nodal times scale with autonomic tone (reflex heart-period effects relative to rest) and m_avn
        hp_rest = p[P_T0_HEART] + p[P_G_TS] * p[P_BR_SIGREF] + p[P_G_TV] * p[P_BR_FEVREF]
        f_avn = p[P_M_AVN] * (1.0 + (p[P_AVN_KV] * (y[S_X_TV] - p[P_G_TV] * p[P_BR_FEVREF])
                                     + p[P_AVN_KS] * (y[S_X_TS] - p[P_G_TS] * p[P_BR_SIGREF])) / hp_rest)
        if f_avn < 0.3:
            f_avn = 0.3
        y[S_T_AVN] += dt
        y[S_T_HIS] += dt
        v_onset = False
        v_src = 0                 # source of a ventricular activation: 0 conducted, 1 escape, 2 VT
        arrive = -1.0             # >= 0: an atrial impulse reaches the AV node after this extra delay (s)
        if rhythm == RHYTHM_SINUS or rhythm == RHYTHM_CHB or rhythm == RHYTHM_VT:
            # sinus node keeps firing the atria (dissociated in CHB / VT); an atrial pacemaker
            # replaces the sinus rate when pace_rate > 0
            if p[P_PACE_RATE] > 0.0:
                y[S_SINUS_PHASE] += dt * p[P_PACE_RATE] / 60.0
            else:
                y[S_SINUS_PHASE] += dt / hp
            if y[S_SINUS_PHASE] >= 1.0:
                y[S_SINUS_PHASE] -= 1.0
                y[S_T_A] = 0.0
                if na < aev.shape[0]:
                    aev[na] = y[S_TIME]
                    na += 1
                if rhythm == RHYTHM_SINUS:
                    arrive = p[P_PA_T]
        elif rhythm == RHYTHM_AF:
            # atria fibrillate: no organised atrial contraction (t_a held large); impulses reach the
            # node as a Poisson stream
            y[S_T_A] = 10.0
            y[S_NEXT_IMP] -= dt
            if y[S_NEXT_IMP] <= 0.0:
                uu = _next_u(y, u)
                if uu < 1e-12:
                    uu = 1e-12
                y[S_NEXT_IMP] = -math.log(uu) / p[P_AF_RATE]
                arrive = 0.0
        elif rhythm == RHYTHM_ARREST:
            y[S_T_A] = 10.0
            y[S_T_V] = 10.0
            y[S_AV_TIMER] = -1.0
            y[S_HV_TIMER] = -1.0
        if arrive >= 0.0 and y[S_AV_TIMER] < 0.0:
            r_n = y[S_T_AVN] + arrive            # nodal recovery time when the impulse gets there
            theta = p[P_AVN_THETA] * f_avn
            if r_n >= theta:
                ah = f_avn * (p[P_AH_MIN] + p[P_AVN_ALPHA] * math.exp(-r_n / (p[P_AVN_TAU] * f_avn)))
                y[S_AV_TIMER] = arrive + ah
                y[S_T_A_COND] = y[S_TIME]
            elif r_n > 0.5 * theta:
                # blocked, but the impulse penetrates the node partly (concealed conduction), which
                # delays its recovery
                y[S_T_AVN] *= 1.0 - p[P_AVN_CONCEAL]
        if y[S_AV_TIMER] >= 0.0:
            y[S_AV_TIMER] -= dt
            if y[S_AV_TIMER] < 0.0:
                # His activation: the node restarts its recovery; the His-Purkinje system conducts all or
                # none, depending on its own refractoriness
                y[S_AV_TIMER] = -1.0
                y[S_T_AVN] = 0.0
                erp = p[P_HP_ERP]
                if p[P_HP_JIT] > 0.0:
                    erp *= 1.0 + p[P_HP_JIT] * 1.7320508 * (2.0 * _next_u(y, u) - 1.0)
                if y[S_T_HIS] >= erp and y[S_HV_TIMER] < 0.0:
                    y[S_T_HIS] = 0.0
                    y[S_HV_TIMER] = p[P_HV_T]
        if y[S_HV_TIMER] >= 0.0:
            y[S_HV_TIMER] -= dt
            if y[S_HV_TIMER] < 0.0:
                y[S_HV_TIMER] = -1.0
                v_onset = True
        if rhythm == RHYTHM_VT:
            y[S_ESC_PHASE] += dt * p[P_VT_RATE] / 60.0
            if y[S_ESC_PHASE] >= 1.0:
                y[S_ESC_PHASE] -= 1.0
                v_onset = True
                v_src = 2
                y[S_T_HIS] = 0.0
                y[S_HV_TIMER] = -1.0
        elif rhythm != RHYTHM_ARREST:
            # subsidiary pacemaker, junctional or ventricular (esc_site): fires when no ventricular
            # activation has come for one escape cycle; in complete heart block it drives the ventricles
            rate = p[P_ESC_J_RATE] if p[P_ESC_SITE] < 0.5 else p[P_ESC_V_RATE]
            y[S_ESC_PHASE] += dt * rate / 60.0
            if v_onset:
                y[S_ESC_PHASE] = 0.0
            elif y[S_ESC_PHASE] >= 1.0:
                y[S_ESC_PHASE] = 0.0
                v_onset = True
                v_src = 1
                y[S_T_HIS] = 0.0
                y[S_HV_TIMER] = -1.0
                if p[P_ESC_SITE] < 0.5:
                    # a junctional beat also invades the node retrogradely and meets any impulse in it
                    y[S_T_AVN] = 0.0
                    y[S_AV_TIMER] = -1.0

        if v_onset:
            # close the previous beat record
            if nb < beats.shape[0] and y[S_TIME] > b_t0:
                beats[nb, B_T_ONSET] = b_t0
                beats[nb, B_RR] = y[S_TIME] - b_t0
                beats[nb, B_EDV_LV] = b_edv
                beats[nb, B_ESV_LV] = b_esv
                beats[nb, B_SV_FWD] = b_sv
                beats[nb, B_REGURG_MV] = b_mreg
                beats[nb, B_REGURG_AV] = b_areg
                beats[nb, B_SBP] = b_sbp
                beats[nb, B_DBP] = b_dbp
                beats[nb, B_LV_SP] = b_lvsp
                beats[nb, B_LVEDP] = b_lvedp
                beats[nb, B_EDV_RV] = b_edv_rv
                beats[nb, B_ESV_RV] = b_esv_rv
                beats[nb, B_PA_SYS] = b_pas
                beats[nb, B_PA_DIA] = b_pad
                beats[nb, B_LA_MAX] = b_lamax
                beats[nb, B_RA_MAX] = b_ramax
                beats[nb, B_AO_SYS] = b_aos
                beats[nb, B_AO_DIA] = b_aod
                beats[nb, B_MAP_BEAT] = b_psum / b_tsum if b_tsum > 0 else 0.0
                beats[nb, B_PIT_MEAN] = b_pit / b_tsum if b_tsum > 0 else 0.0
                beats[nb, B_ORIGIN] = b_origin
                beats[nb, B_PR] = b_pr
                nb += 1
            # electrical origin of the beat now starting
            b_pr = -1.0
            if v_src == 1:
                b_origin = ORIGIN_ESCAPE if p[P_ESC_SITE] < 0.5 else ORIGIN_VESC
            elif v_src == 2:
                b_origin = ORIGIN_VT
            elif rhythm == RHYTHM_AF:
                b_origin = ORIGIN_AF
            else:
                b_origin = ORIGIN_SINUS
                b_pr = y[S_TIME] - y[S_T_A_COND]
            rr = y[S_TIME] - b_t0
            if rr > 0.15:
                y[S_RR_PREV] = rr
            # ventricular activation times shorten with heart rate (sqrt(RR) scaling)
            s = math.sqrt(min(max(y[S_RR_PREV], 0.25), 2.5))
            y[S_TC_V_CUR] = p[P_TC_V] * s
            y[S_TR_V_CUR] = p[P_TR_V] * s
            if p[P_ACT_SHAPE] > 0.5:
                y[S_DH_T1] = p[P_V_TAU1] * s
                y[S_DH_T2] = p[P_V_TAU2] * s
                y[S_DH_K] = _dhill_norm(y[S_DH_T1], y[S_DH_T2], p[P_V_M1], p[P_V_M2])
            y[S_T_V] = 0.0
            y[S_AVP_REF_LV] = y[S_V_LV]
            y[S_AVP_REF_RV] = y[S_V_RV]
            b_t0 = y[S_TIME]
            b_edv = y[S_V_LV]
            b_edv_rv = y[S_V_RV]
            b_sbp = -1e9
            b_dbp = 1e9
            b_lvsp = -1e9
            b_esv = 1e9
            b_esv_rv = 1e9
            b_pas = -1e9
            b_pad = 1e9
            b_lamax = -1e9
            b_ramax = -1e9
            b_aos = -1e9
            b_aod = 1e9
            b_sv = 0.0
            b_mreg = 0.0
            b_areg = 0.0
            b_psum = 0.0
            b_pit = 0.0
            b_tsum = 0.0
            b_lvedp = -1e9  # filled below from current pressure

        # ---------------- respiration (intrathoracic pressure) ------------------
        y[S_RESP_PHASE] += dt * p[P_RESP_RATE] / 60.0
        if y[S_RESP_PHASE] >= 1.0:
            y[S_RESP_PHASE] -= 1.0

        # ---------------- RK4 ---------------------------------------------------
        vt_scale = p[P_VT_EFF] if rhythm == RHYTHM_VT else 1.0
        vs_ws = y[S_V_SPT]
        # effusion volume moves toward its target no faster than peri_rate (mL/s); it can only grow while the
        # pericardial pressure is below aortic pressure, the highest pressure any source of fluid can have
        dve = p[P_PERI_VEFF] - y[S_V_EFF]
        mx = p[P_PERI_RATE] * dt
        if dve > mx:
            dve = mx
        elif dve < -mx:
            dve = -mx
        if dve > 0.0:
            p_sac = _ped(y[0] + y[1] + y[2] + y[3] + y[S_V_EFF], p[P_PERI_P0], p[P_PERI_LAM], p[P_PERI_V0])
            if p_sac >= (y[4] - p[P_AO_V0]) / p[P_AO_C]:
                dve = 0.0
        y[S_V_EFF] += dve
        v_eff = y[S_V_EFF]
        ta = y[S_T_A]
        tv = y[S_T_V]
        tcv = y[S_TC_V_CUR]
        trv = y[S_TR_V_CUR]
        ash, dh1, dh2, dhk = p[P_ACT_SHAPE], y[S_DH_T1], y[S_DH_T2], y[S_DH_K]
        vm1, vm2 = p[P_V_M1], p[P_V_M2]
        ph = y[S_RESP_PHASE]
        rr_dt = dt * p[P_RESP_RATE] / 60.0
        r_ti = p[P_RESP_TI]
        r_taur = p[P_RESP_TE_PEAK]          # expiratory peak-flow point, fraction of expiratory time
        if r_taur < 0.02:
            r_taur = 0.02
        tau_hz = p[P_LUNG_TAU] * p[P_RESP_RATE] / 60.0
        for stage in range(4):
            if stage == 0:
                h = 0.0
            elif stage == 3:
                h = dt
            else:
                h = 0.5 * dt
            e_v = _vact(tv + h, tcv, trv, ash, dh1, dh2, vm1, vm2, dhk) * vt_scale
            e_ra = _act(ta + h - p[P_A_EMD], p[P_TC_A], p[P_TR_A])
            e_a = _act(ta + h - p[P_A_EMD] - p[P_A_IA], p[P_TC_A], p[P_TR_A])
            php = ph + (h / dt) * rr_dt
            php = php - 1.0 if php >= 1.0 else php
            pel = p[P_PIT_AMP] * _inflation(php, r_ti, r_taur)
            pit = p[P_PIT0] - pel - p[P_PIT_AMP] * tau_hz * _inflation_rate(php, r_ti, r_taur)
            if stage == 0:
                for i in range(N_DYN):
                    ytmp[i] = y[i]
                _derivs(ytmp, p, eff, e_v, e_v, e_a, e_ra, pit, pel, k1, pr, fl, vs_ws, v_eff)
            elif stage == 1:
                for i in range(N_DYN):
                    ytmp[i] = y[i] + 0.5 * dt * k1[i]
                _derivs(ytmp, p, eff, e_v, e_v, e_a, e_ra, pit, pel, k2, pr, fl, vs_ws, v_eff)
            elif stage == 2:
                for i in range(N_DYN):
                    ytmp[i] = y[i] + 0.5 * dt * k2[i]
                _derivs(ytmp, p, eff, e_v, e_v, e_a, e_ra, pit, pel, k3, pr, fl, vs_ws, v_eff)
            else:
                for i in range(N_DYN):
                    ytmp[i] = y[i] + dt * k3[i]
                _derivs(ytmp, p, eff, e_v, e_v, e_a, e_ra, pit, pel, k4, pr, fl, vs_ws, v_eff)
        for i in range(N_DYN):
            y[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        for i in range(14, 18):
            if y[i] < 0.0:
                y[i] = 0.0

        y[S_T_A] += dt
        y[S_T_V] += dt
        y[S_TIME] += dt

        # ---------------- outputs at end of step --------------------------------
        e_v = _vact(y[S_T_V], tcv, trv, ash, dh1, dh2, vm1, vm2, dhk) * vt_scale
        e_ra = _act(y[S_T_A] - p[P_A_EMD], p[P_TC_A], p[P_TR_A])
        e_a = _act(y[S_T_A] - p[P_A_EMD] - p[P_A_IA], p[P_TC_A], p[P_TR_A])
        pel = p[P_PIT_AMP] * _inflation(y[S_RESP_PHASE], r_ti, r_taur)
        pit = p[P_PIT0] - pel - p[P_PIT_AMP] * tau_hz * _inflation_rate(y[S_RESP_PHASE], r_ti, r_taur)
        _derivs(y, p, eff, e_v, e_v, e_a, e_ra, pit, pel, k1, pr, fl, vs_ws, v_eff)
        y[S_V_SPT] = pr[17]
        p_la, p_lv, p_ra, p_rv = pr[0], pr[1], pr[2], pr[3]
        p_ao, p_sa = pr[4], pr[5]

        if b_lvedp == -1e9:
            b_lvedp = p_lv
        if p_sa > b_sbp:
            b_sbp = p_sa
        if p_sa < b_dbp:
            b_dbp = p_sa
        if p_lv > b_lvsp:
            b_lvsp = p_lv
        if y[S_V_LV] < b_esv:
            b_esv = y[S_V_LV]
        if y[S_V_RV] < b_esv_rv:
            b_esv_rv = y[S_V_RV]
        if pr[11] > b_pas:
            b_pas = pr[11]
        if pr[11] < b_pad:
            b_pad = pr[11]
        if p_la > b_lamax:
            b_lamax = p_la
        if p_ra > b_ramax:
            b_ramax = p_ra
        if p_ao > b_aos:
            b_aos = p_ao
        if p_ao < b_aod:
            b_aod = p_ao
        b_sv += y[S_Q_AV] * dt
        b_mreg += -fl[8] * dt
        b_areg += -fl[9] * dt
        b_psum += p_sa * dt
        b_pit += pit * dt
        b_tsum += dt

        acc[A_P_SA] += p_sa * dt
        acc[A_P_AO] += p_ao * dt
        acc[A_P_RA] += p_ra * dt
        acc[A_P_RV] += p_rv * dt
        acc[A_P_PA] += pr[11] * dt
        acc[A_P_PC] += pr[12] * dt
        acc[A_P_PV] += pr[13] * dt
        acc[A_P_LA] += p_la * dt
        acc[A_P_LV] += p_lv * dt
        acc[A_P_VC] += pr[10] * dt
        acc[A_P_CER] += pr[6] * dt
        acc[A_P_REN] += pr[7] * dt
        acc[A_P_SPL] += pr[8] * dt
        acc[A_P_OTH] += pr[9] * dt
        acc[A_P_PERI] += pr[14] * dt
        acc[A_P_IT] += pit * dt
        acc[A_Q_AV] += y[S_Q_AV] * dt
        acc[A_Q_AO_SA] += fl[0] * dt
        acc[A_Q_CER] += fl[1] * dt
        acc[A_Q_REN] += fl[2] * dt
        acc[A_Q_SPL] += fl[3] * dt
        acc[A_Q_OTH] += fl[4] * dt
        acc[A_Q_COR] += fl[5] * dt
        acc[A_Q_VC_RA] += fl[6] * dt
        acc[A_Q_PULM] += fl[7] * dt
        acc[A_Q_MVREG] += fl[8] * dt
        acc[A_Q_AVREG] += fl[9] * dt
        acc[A_Q_TVREG] += fl[10] * dt
        acc[A_Q_PVREG] += fl[11] * dt
        vt = 0.0
        for i in range(14):
            vt += y[i]
        acc[A_V_TOTAL] += vt * dt
        acc[A_E_LV] += e_v * dt
        acc[A_HP] += hp * dt
        if p_sa > acc[A_P_SA_MAX]:
            acc[A_P_SA_MAX] = p_sa
        if p_sa < acc[A_P_SA_MIN]:
            acc[A_P_SA_MIN] = p_sa

        if wave_every > 0 and step % wave_every == 0 and nw < wave.shape[0]:
            wave[nw, 0] = y[S_TIME]
            wave[nw, 1] = p_sa
            wave[nw, 2] = p_ao
            wave[nw, 3] = p_lv
            wave[nw, 4] = p_la
            wave[nw, 5] = p_ra
            wave[nw, 6] = p_rv
            wave[nw, 7] = pr[11]
            wave[nw, 8] = y[S_V_LV]
            wave[nw, 9] = y[S_V_RV]
            wave[nw, 10] = y[S_Q_AV]
            wave[nw, 11] = y[S_Q_MV]
            wave[nw, 12] = e_v
            wave[nw, 13] = e_a
            wave[nw, 14] = pit
            wave[nw, 15] = pr[14]
            wave[nw, 16] = fl[12]
            wave[nw, 17] = fl[13]
            wave[nw, 18] = fl[6]
            wave[nw, 19] = y[S_Q_TV]
            wave[nw, 20] = y[S_Q_PV]
            wave[nw, 21] = fl[14]
            wave[nw, 22] = fl[15]
            wave[nw, 23] = fl[16]
            wave[nw, 24] = y[S_V_LA]
            wave[nw, 25] = y[S_V_RA]
            wave[nw, 26] = e_ra
            nw += 1

        # ---------------- baroreflex (explicit Euler) ---------------------------
        if p[P_BR_ON] > 0.5:
            dp_dt = (p_sa - y[S_BR_PPREV]) / dt
            y[S_BR_PPREV] = p_sa
            y[S_BR_PCS] += dt / p[P_BR_TAUP] * (p_sa + p[P_BR_TAUZ] * dp_dt - y[S_BR_PCS])
            z = (y[S_BR_PCS] - p[P_BR_PN]) / p[P_BR_KA]
            if z > 50.0:
                z = 50.0
            if z < -50.0:
                z = -50.0
            ez = math.exp(z)
            fcs = (p[P_BR_FMIN] + p[P_BR_FMAX] * ez) / (1.0 + ez)
            fes = p[P_BR_FESINF] + (p[P_BR_FES0] - p[P_BR_FESINF]) * math.exp(-p[P_BR_KES] * fcs)
            zv = (fcs - p[P_BR_FCS0]) / p[P_BR_KEV]
            if zv > 50.0:
                zv = 50.0
            ezv = math.exp(zv)
            fev = (p[P_BR_FEV0] + p[P_BR_FEVINF] * ezv) / (1.0 + ezv)
            # slow random fluctuation of central sympathetic and vagal drive (seeded, deterministic); it
            # passes through the same delays and effector dynamics as the reflex itself
            if p[P_N_SD_SYM] > 0.0 or p[P_N_SD_VAG] > 0.0:
                y[S_N_ACC] += dt
                if y[S_N_ACC] >= NOISE_DT:
                    y[S_N_ACC] -= NOISE_DT
                    a_n = math.exp(-NOISE_DT / p[P_N_TAU])
                    b_n = math.sqrt(1.0 - a_n * a_n) * 3.4641016151377544   # x sqrt(12): unit variance
                    y[S_N_SYM] = a_n * y[S_N_SYM] + p[P_N_SD_SYM] * b_n * (_next_u(y, u) - 0.5)
                    y[S_N_VAG] = a_n * y[S_N_VAG] + p[P_N_SD_VAG] * b_n * (_next_u(y, u) - 0.5)
                fes = fes * max(0.0, 1.0 + y[S_N_SYM])
                fev = fev * max(0.0, 1.0 + y[S_N_VAG])
            # respiratory gating of cardiac vagal outflow (respiratory sinus arrhythmia): vagal firing falls
            # in proportion to lung inflation; zero-mean over a breath, so resting heart rate is unchanged
            if p[P_RSA_K] > 0.0:
                infl = ((_inflation_mean(r_ti, r_taur) - _inflation(y[S_RESP_PHASE], r_ti, r_taur))
                        * p[P_PIT_AMP] / p[P_RSA_REF])
                g_rsa = 1.0 + p[P_RSA_K] * infl
                fev = fev * max(0.0, g_rsa)
            acc[A_F_ES] += fes * dt
            acc[A_F_EV] += fev * dt
            acc[A_SIG] += _symp_sigma(fes, p[P_BR_FESMIN]) * dt
            # history sampling for pure delays
            y[S_HIST_ACC] += dt
            if y[S_HIST_ACC] >= HIST_DT:
                y[S_HIST_ACC] -= HIST_DT
                ptr = (int(y[S_HIST_PTR]) + 1) % HIST_N
                y[S_HIST_PTR] = ptr
                hist[ptr] = fes
                hist[HIST_N + ptr] = fev
            ptr = int(y[S_HIST_PTR])
            sref = p[P_BR_SIGREF]
            sig = _symp_sigma(_hist_get(hist, ptr, 0, p[P_D_ELV]), p[P_BR_FESMIN])
            y[S_X_ELV] += dt / p[P_TAU_ELV] * (p[P_G_ELV] * (sig - sref) - y[S_X_ELV])
            sig = _symp_sigma(_hist_get(hist, ptr, 0, p[P_D_ERV]), p[P_BR_FESMIN])
            y[S_X_ERV] += dt / p[P_TAU_ERV] * (p[P_G_ERV] * (sig - sref) - y[S_X_ERV])
            sig = _symp_sigma(_hist_get(hist, ptr, 0, p[P_D_RSPL]), p[P_BR_FESMIN])
            y[S_X_RSPL] += dt / p[P_TAU_RSPL] * (p[P_G_RSPL] * (sig - sref) - y[S_X_RSPL])
            sig = _symp_sigma(_hist_get(hist, ptr, 0, p[P_D_ROTH]), p[P_BR_FESMIN])
            y[S_X_ROTH] += dt / p[P_TAU_ROTH] * (p[P_G_ROTH] * (sig - sref) - y[S_X_ROTH])
            sig = _symp_sigma(_hist_get(hist, ptr, 0, p[P_D_VUSPL]), p[P_BR_FESMIN])
            y[S_X_VUSPL] += dt / p[P_TAU_VUSPL] * (p[P_G_VUSPL] * (sig - sref) - y[S_X_VUSPL])
            sig = _symp_sigma(_hist_get(hist, ptr, 0, p[P_D_VUOTH]), p[P_BR_FESMIN])
            y[S_X_VUOTH] += dt / p[P_TAU_VUOTH] * (p[P_G_VUOTH] * (sig - sref) - y[S_X_VUOTH])
            sig = _symp_sigma(_hist_get(hist, ptr, 0, p[P_D_TS]), p[P_BR_FESMIN])
            y[S_X_TS] += dt / p[P_TAU_TS] * (p[P_G_TS] * sig - y[S_X_TS])
            fv = _hist_get(hist, ptr, 1, p[P_D_TV])
            y[S_X_TV] += dt / p[P_TAU_TV] * (p[P_G_TV] * fv - y[S_X_TV])
        else:
            # open loop (br_on 0): the effectors keep their values, and the reported efferent firing is the
            # firing that would hold the heart-period effectors where they are, so modules that read f_es
            # (renin release) see no change when the loop is opened
            sig_h = y[S_X_TS] / p[P_G_TS] if p[P_G_TS] != 0.0 else p[P_BR_SIGREF]
            if sig_h < 0.0:
                sig_h = 0.0
            acc[A_F_ES] += (p[P_BR_FESMIN] + math.exp(sig_h) - 1.0) * dt
            acc[A_F_EV] += (y[S_X_TV] / p[P_G_TV] if p[P_G_TV] != 0.0 else 0.0) * dt
            acc[A_SIG] += sig_h * dt

    bt[BT_VALID] = 1.0
    bt[BT_T0] = b_t0
    bt[BT_SBP] = b_sbp
    bt[BT_DBP] = b_dbp
    bt[BT_LVSP] = b_lvsp
    bt[BT_ESV] = b_esv
    bt[BT_ESV_RV] = b_esv_rv
    bt[BT_PAS] = b_pas
    bt[BT_PAD] = b_pad
    bt[BT_LAMAX] = b_lamax
    bt[BT_RAMAX] = b_ramax
    bt[BT_AOS] = b_aos
    bt[BT_AOD] = b_aod
    bt[BT_SV] = b_sv
    bt[BT_MREG] = b_mreg
    bt[BT_AREG] = b_areg
    bt[BT_PSUM] = b_psum
    bt[BT_PIT] = b_pit
    bt[BT_TSUM] = b_tsum
    bt[BT_EDV] = b_edv
    bt[BT_EDV_RV] = b_edv_rv
    bt[BT_LVEDP] = b_lvedp
    bt[BT_ORIGIN] = b_origin
    bt[BT_PR] = b_pr
    return nb, nw, na
