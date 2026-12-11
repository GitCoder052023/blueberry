"""Patch: unified AV-node / His-Purkinje conduction model in physio/cv_core.py (+ cvsim init, params).

Run from the repo root:  uv run python /private/tmp/claude-501/s/709769732184/scratchpad/avn_patch.py
"""
import re

ROOT = "/Users/hamdan/blueberry/"


def rep(s, old, new, n=1):
    assert s.count(old) == n, (old[:80], s.count(old))
    return s.replace(old, new)


def between(s, start, end, new):
    i = s.index(start)
    j = s.index(end, i)
    return s[:i] + new + s[j:]


# ------------------------------------------------------------------ cv_core.py
f = ROOT + "physio/cv_core.py"
s = open(f).read()
s = rep(s, '''    # absolute time of the atrial depolarisation now crossing the AV junction (for the PR record)
    "t_a_cond",
]''', '''    # absolute time of the atrial depolarisation now crossing the AV junction (for the PR record)
    "t_a_cond",
    # His-Purkinje: countdown from His to ventricular activation (s, -1 idle) and time since its last
    # excitation (s). t_avn above is the time since the AV node last conducted (its recovery time).
    "hv_timer", "t_his",
]''')
s = rep(s, '''    "tc_v", "tr_v", "tc_a", "tr_a", "pr",
''', '''    "tc_v", "tr_v", "tc_a", "tr_a",
''')
s = rep(s, '''    "rhythm", "af_rate", "avn_erp", "avn_pcond", "avn_delay", "avn_conceal",
''', '''    "rhythm", "af_rate", "avn_conceal",
''')
s = rep(s, '''    "act_shape", "v_tau1", "v_tau2", "v_m1", "v_m2",
]''', '''    "act_shape", "v_tau1", "v_tau2", "v_m1", "v_m2",
    # AV conduction of sinus/paced and AF impulses: intra-atrial time to the node (pa_t); nodal recovery
    # curve AH = ah_min + avn_alpha * exp(-R / avn_tau), R = time since the node last conducted, block
    # when R < avn_theta; His-Purkinje time hv_t and refractory period hp_erp with beat-to-beat jitter
    # hp_jit (relative SD). All nodal times scale with autonomic tone (avn_kv, avn_ks: fractional change
    # per fractional change of the resting sinus heart period from the vagal and sympathetic limbs) and
    # with the drug/disease multiplier m_avn.
    "pa_t", "ah_min", "avn_alpha", "avn_tau", "avn_theta", "hv_t", "hp_erp", "hp_jit", "avn_kv", "avn_ks",
    "m_avn",
]''')

NEW_RHYTHM = '''        # ---------------- rhythm events ----------------------------------------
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

'''
s = between(s, "        # ---------------- rhythm events ----------------------------------------\n",
            "        if v_onset:\n            # close the previous beat record\n", NEW_RHYTHM)

NEW_ORIGIN = '''            # electrical origin of the beat now starting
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
'''
s = between(s, "            # electrical origin of the beat now starting\n", "            rr = y[S_TIME] - b_t0\n", NEW_ORIGIN)
open(f, "w").write(s)

# ------------------------------------------------------------------ cvsim.py
f = ROOT + "physio/cvsim.py"
s = open(f).read()
s = rep(s, '''    y[cv.S_AV_TIMER] = -1.0
    y[cv.S_NEXT_IMP] = 0.1
''', '''    y[cv.S_AV_TIMER] = -1.0
    y[cv.S_HV_TIMER] = -1.0
    y[cv.S_T_HIS] = 1.0
    y[cv.S_NEXT_IMP] = 0.1
''')
open(f, "w").write(s)

# ------------------------------------------------------------------ params.py
f = ROOT + "physio/params.py"
s = open(f).read()
s = re.sub(r'\n    "pr": \(0\.16, "calibrated:normal PR interval", "s from atrial to ventricular activation"\),', "", s)
s = rep(s, '''    "avn_erp": (0.30, "calibrated:AF ventricular rate untreated", "s"),
    "avn_pcond": (0.6, "calibrated:AF ventricular rate untreated", ""),
    "avn_delay": (0.12, "calibrated:AV nodal conduction time in AF", "s"),
''', '')
s = rep(s, '''    "avn_conceal": (0.3, "calibrated:AF RR irregularity", ""),
''', '''    "avn_conceal": (0.3, "calibrated:AF RR irregularity", "fraction of nodal recovery undone by a blocked impulse"),
    "pa_t": (0.035, "pending:avnode", "s, sinus impulse from atrial activation to the AV node"),
    "ah_min": (0.080, "pending:avnode", "s, AV-nodal conduction time when fully recovered"),
    "avn_alpha": (0.25, "pending:avnode", "s, extra nodal conduction time at zero recovery time"),
    "avn_tau": (0.12, "pending:avnode", "s, nodal recovery time constant"),
    "avn_theta": (0.22, "pending:avnode", "s, shortest nodal recovery time that still conducts"),
    "hv_t": (0.045, "pending:avnode", "s, His to ventricular activation"),
    "hp_erp": (0.33, "pending:avnode", "s, His-Purkinje refractory period"),
    "hp_jit": (0.0, "structural", "relative SD of beat-to-beat His-Purkinje refractoriness (conduction disease)"),
    "avn_kv": (1.0, "pending:avn_autonomic", "fractional nodal-time change per fractional heart-period change, vagal"),
    "avn_ks": (1.0, "pending:avn_autonomic", "same for the sympathetic limb"),
    "m_avn": (1.0, "structural", "drug/disease multiplier of all AV-nodal times"),
''')
open(f, "w").write(s)
print("patched")
