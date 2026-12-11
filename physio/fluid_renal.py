"""Body fluids, kidney, electrolytes and volume hormones (slow layer, ~10 s steps).

Compartments: plasma, interstitial fluid (ISF), intracellular fluid (ICF), lung interstitium,
alveolar flooding, red-cell volume. Solutes: ECF Na, Cl; ECF/ICF K; ECF Mg (+ exchangeable
tissue pool); plasma and ISF protein; creatinine; urea. Hormones: renin (PRA), angiotensin II,
aldosterone (+ slow genomic action), ADH, ANP (fast, atrial stretch), BNP, NT-proBNP.

Main relations (parameters in PARAMS, each with provenance):
* Water between ICF and ECF follows effective osmolality instantly (2 Na + glucose).
* Systemic and pulmonary capillary exchange: Starling filtration, protein convection and
  diffusion, lymph return that rises with interstitial pressure (and falls, not to zero, when
  the interstitium dehydrates); interstitial pressure-volume curve with a knee at 0 mmHg (edema
  forms above it); lung interstitium spills into alveoli beyond a threshold and alveolar fluid
  is cleared slowly.
* Kidney: renal blood flow autoregulated by an afferent-resistance controller acting on the CV
  renal bed; GFR from renal perfusion pressure (MAP - CVP), angiotensin-II efferent support,
  venous congestion, tubuloglomerular feedback and natriuretic peptides; sodium handled segment
  by segment (proximal fraction with pressure natriuresis, peritubular oncotic pressure,
  angiotensin and sympathetic effects; loop proportional; DCT and collecting duct saturable,
  aldosterone- and ANP-dependent); potassium from distal secretion (aldosterone, distal flow,
  plasma K); glucose via SGLT2 then SGLT1; urine flow = osmolar excretion / urine osmolality
  (set by ADH and the medullary gradient, which loop block abolishes).
* Macula densa signal = NaCl uptake through NKCC2 (so loop diuretics raise renin and blunt TGF).
* Internal K balance: Na/K-pump uptake (insulin, beta-2 and other drug signals) vs leak.

Drugs and orders act only through `pt.signals` (blocks are 0..1 fractions):
  loop_block, dct_block, enac_block, mr_block, ace_inhib, at1_block, neprilysin_inhib, sglt2,
  ca_inhib, beta1_block, k_uptake_mult, gut_k_binding_mmol_min, gfr_mult,
  intake rates po_*/iv_* and IV fluids iv_<name>_ml_min (compositions in IV_FLUIDS).

At initialisation the module calibrates reference set-points so that the patient is in balance
for the default hospital diet (intake = output for water, Na, K, Cl, Mg).
"""
from __future__ import annotations

import math

from .patient import Module

# name: (value, provenance, note)
PARAMS: dict[str, tuple[float, str, str]] = {
    # ---- body water (fractions of body weight) ----
    "tbw_frac_male": (0.60, "calibrated:total body water ~60% of weight in adult men (textbook)", ""),
    "tbw_frac_female": (0.50, "calibrated:total body water ~50% of weight in adult women (textbook)", ""),
    "icf_frac_tbw": (0.667, "calibrated:intracellular water ~2/3 of total body water (textbook)", ""),
    # ---- reference plasma chemistry ----
    "na0": (140.0, "calibrated:mid reference range for serum Na (plasma osm target renal.bodywater.plasma_osm 275-290)", "mmol/L"),
    "k0": (4.2, "calibrated:mid reference range for serum K (3.5-5.0 mmol/L)", "mmol/L"),
    "cl0": (104.0, "calibrated:mid reference range for serum Cl (98-107 mmol/L)", "mmol/L"),
    "mg0": (0.85, "calibrated:mid reference range for serum Mg (0.70-1.00 mmol/L)", "mmol/L"),
    "tp_plasma0": (7.0, "calibrated:normal plasma total protein", "g/dL"),
    "alb_frac": (0.57, "calibrated:albumin ~4.0 of total protein 7.0 g/dL", ""),
    "tp_isf0": (2.5, "calibrated:interstitial protein about 1/3 of plasma (Guyton & Hall)", "g/dL"),
    "glucose_default": (5.0, "calibrated:normal fasting glucose ~90 mg/dL, used until a metabolism layer supplies it", "mmol/L, used if no glucose signal"),
    # ---- systemic capillary exchange ----
    "kf_sys": (6.67, "calibrated:whole-body capillary filtration coefficient ~6.7 mL/min/mmHg (Guyton & Hall); "
                     "crystalloid plasma-to-interstitium distribution half-life of minutes", "mL/min/mmHg"),
    "sigma_sys": (0.9, "calibrated:systemic protein reflection coefficient", ""),
    "lymph_rest_ml_min": (6.95, "calibrated:total lymph transport 8-12 L/day (target renal.bodywater.lymph_flow, 333-500 mL/h); gives albumin transcapillary escape ~5%/h",
                          "sets the resting capillary pressure fraction at initialisation"),
    "pif0": (-1.0, "calibrated:normal interstitial pressure slightly subatmospheric", "mmHg"),
    "c_isf_low": (400.0, "calibrated:low interstitial compliance below 0 mmHg (Guyton)", "mL/mmHg"),
    "c_isf_high": (4000.0, "calibrated:high interstitial compliance once edema forms (Guyton)", "mL/mmHg"),
    "lymph_gain_hi": (2.0, "calibrated:lymph flow rises steeply as interstitial pressure rises (edema safety factor)",
                      "per mmHg above pif0"),
    "lymph_k_lo": (0.23, "calibrated:intrinsic lymphatic pumping keeps lymph flowing in a dehydrated interstitium "
                         "(roughly halving for a 3 mmHg fall), so plasma refills after haemorrhage or diuresis",
                   "1/mmHg, exponential below pif0"),
    "glyx_jc_frac": (0.5, "calibrated:revised Starling principle (levick2010): at resting filtration the protein under the "
                          "glycocalyx is close to the ultrafiltrate, so interstitial protein matters little unless filtration "
                          "nears zero; scale of filtration that sweeps back-diffusion away, as a fraction of resting lymph",
                     ""),
    "gut_water_t_half": (15.0, "calibrated:drunk water is absorbed with a half-time of ~10-20 min (gastric emptying of water); "
                               "water diuresis peaks 60-120 min after drinking (target renal.water.pedersen_response)",
                         "min"),
    "lymph_floor": (0.05, "calibrated:residual lymph flow in a dehydrated interstitium", "x baseline"),
    "lymph_max": (20.0, "calibrated:max lymph flow multiple in edema (Guyton)", "x baseline"),
    # ---- lung fluid ----
    "kf_lung": (0.3, "calibrated:acute LAP rise above ~25 mmHg floods the lung within about an hour",
                "mL/min/mmHg, whole lungs"),
    "lung_lymph_rest_ml_min": (0.25, "calibrated:resting human lung lymph flow ~10-20 mL/h",
                               "sets resting perimicrovascular pressure at initialisation"),
    "sigma_lung": (0.75, "calibrated:lung protein reflection coefficient", ""),
    "pi_if_lung_frac": (0.65, "calibrated:lung lymph protein ~2/3 of plasma", ""),
    "c_lung_isf": (40.0, "calibrated:lung interstitial compliance; flooding begins near PCWP ~20 mmHg", "mL/mmHg"),
    "lung_isf0": (250.0, "calibrated:lung interstitial water (part of EVLW ~7 mL/kg)", "mL"),
    "evlw_other0": (240.0, "calibrated:remaining EVLW (cellular/other) so EVLW ~7 mL/kg", "mL"),
    "lung_lymph_gain": (2.0, "calibrated:lung lymph rises with interstitial pressure; flooding begins near PCWP ~20 mmHg",
                        "per mmHg"),
    "lung_lymph_max": (8.0, "calibrated:lung lymph can rise several-fold acutely", "x baseline"),
    "flood_threshold": (150.0, "calibrated:interstitial excess before alveolar flooding", "mL above lung_isf0"),
    "flood_rate": (0.02, "calibrated:alveolar flooding rate per mL excess", "1/min"),
    "alv_clear": (0.003, "calibrated:alveolar fluid clearance ~15-20%/h", "1/min"),
    # ---- kidney: hemodynamics ----
    "gfr0_ml_min_173": (107.0, "pottel2017", "mL/min per 1.73 m2 body surface area up to age 40, the same in men "
                                             "and women; each patient's GFR scales with their own body surface area"),
    "bsa_ref_m2": (1.845, "structural", "body surface area of the reference man (70 kg, 175 cm, Mosteller): drug renal "
                                        "clearances are defined at his healthy GFR (gfr_rel = 1)"),
    "gfr_age_slope": (0.8, "calibrated:GFR falls ~0.8 mL/min/y after 40", "mL/min per year"),
    "rpp_knee": (80.0, "calibrated:GFR autoregulation lower limit ~80 mmHg", "MAP - CVP"),
    "rpp_floor": (40.0, "calibrated:filtration ceases ~40 mmHg", ""),
    "acei_knee_shift": (15.0, "calibrated:loss of efferent AngII support raises the knee", "mmHg"),
    "acei_gfr_drop": (0.08, "calibrated:creatinine rises <30% after ACEi start", "fraction"),
    "cl_renal_k": (0.02, "calibrated:hyperchloraemia constricts the renal afferent arteriole; 2 L saline lowers renal flow and "
                         "cortical perfusion while Plasma-Lyte does not (target renal.saline.chowdhury_rbf), ~-10% at +5 mmol/L",
                   "1/(mmol/L) above cl0"),
    "cong_cvp": (8.0, "calibrated:renal venous congestion threshold", "mmHg"),
    "cong_slope": (0.025, "calibrated:GFR fall per mmHg CVP above threshold", "1/mmHg"),
    "autoreg_tau": (30.0, "calibrated:renal autoregulation completes within ~1 min (myogenic seconds, TGF tens of seconds)", "s"),
    "tgf_exp": (0.15, "calibrated:initial eGFR dip of a few mL/min after SGLT2 inhibition (TGF)", ""),
    # ---- kidney: sodium ----
    "phi_pt0": (0.67, "calibrated:proximal tubule reabsorbs ~2/3 of filtered Na", ""),
    "k_pn": (0.004, "calibrated:pressure natriuresis (proximal fraction per mmHg RPP)", "1/mmHg"),
    "k_ang_pt": (0.05, "calibrated:AngII stimulation of proximal Na reabsorption; part of the salt-step response (renal.na.halftime)", ""),
    "k_symp_pt": (0.03, "calibrated:renal sympathetic proximal effect", ""),
    "k_cop_pt": (0.012, "calibrated:saline-load natriuresis via peritubular oncotic pressure", "1/mmHg"),
    "ca_pt_frac": (0.25, "calibrated:carbonic anhydrase inhibition raises FENa to a few percent", ""),
    "phi_loh": (0.758, "calibrated:loop reabsorbs ~25% of filtered Na", "fraction of delivered"),
    "dct_slope": (0.30, "calibrated:fraction of extra DCT delivery reabsorbed at baseline", ""),
    "cd_slope": (0.30, "calibrated:fraction of extra CD delivery reabsorbed at baseline", ""),
    "phi_dct0": (0.625, "calibrated:DCT reabsorbs ~5% of filtered Na", "fraction of delivered at baseline"),
    "aldo_cd_gain": (0.5, "calibrated:aldosterone range of collecting-duct Na reabsorption", ""),
    "np_cd_gain": (0.3, "calibrated:natriuretic peptides inhibit collecting-duct Na reabsorption", ""),
    "np_gfr_gain": (0.06, "calibrated:natriuretic peptides raise GFR slightly", ""),
    # ---- kidney: potassium ----
    "fd_k": (0.10, "calibrated:~10% of filtered K reaches the distal nephron", ""),
    "fd_k_loop": (1.5, "calibrated:loop block raises distal K delivery", ""),
    "k_sec_flow_exp": (0.5, "calibrated:distal K secretion vs Na delivery/flow", ""),
    "k_sec_aldo_exp": (0.6, "calibrated:distal K secretion vs aldosterone", ""),
    "k_sec_k_exp": (1.5, "calibrated:distal K secretion vs plasma K", ""),
    # ---- internal K balance ----
    "k_pump_flux0": (6.0, "calibrated:IV KCl 10 mmol raises serum K only ~0.1 mmol/L (rapid cell uptake)",
                     "mmol/min"),
    "k_icf_conc": (140.0, "calibrated:intracellular K ~140 mmol/L", "mmol/L"),
    "k_icf_exp": (3.0, "calibrated:serum K falls ~0.3 mmol/L per 100 mmol total-body deficit (targets "
                       "renal.k.deficit_slope_aafp, renal.k.deficit_slope_msd); cell K leak rises steeply with cell K", ""),
    # ---- magnesium ----
    "mg_pool": (400.0, "calibrated:rapidly exchangeable Mg pool", "mmol"),
    "mg_exch_tau": (720.0, "calibrated:Mg exchange with tissue pool", "min"),
    "fe_mg_k": (4.0, "calibrated:steep renal Mg excretion above normal level", "per mmol/L"),
    "fe_mg_loop": (2.0, "calibrated:loop block raises Mg excretion", ""),
    # ---- glucose ----
    # joint fit (scratch glufit.py): normal urine glucose <0.3 g/day; spill from ~11 mmol/L, ~30 g/day at
    # 15 mmol/L; ~70 g/day on SGLT2 inhibitors in T2DM and -42/-80/-90% with mild/moderate/severe renal
    # impairment (dapagliflozin label)
    "sglt2_frac": (0.95, "calibrated:SGLT2 reabsorbs ~90-97% of filtered glucose; glucosuria anchors above", ""),
    "tm2_mmol_min": (1.7, "calibrated:glycosuria threshold ~180-200 mg/dL with splay; anchors above", "mmol/min"),
    "glu_curv": (0.9, "calibrated:splay (curvature) of the renal glucose titration curve; anchors above", "0..1"),
    "sglt1_k": (1.3, "calibrated:SGLT2-inhibitor glucosuria and its fall with renal impairment; anchors above",
                "mmol/min; delivery past SGLT2 at which half escapes SGLT1"),
    "sglt1_n": (1.25, "calibrated:steepness of SGLT1 saturation; same glucosuria anchors as sglt1_k", "Hill exponent"),
    # ---- urine concentration ----
    "uosm_max": (1200.0, "calibrated:upper end of maximal urine osmolality (target renal.urine.osm_max 1000-1200)", "mOsm/kg"),
    "uosm_min": (50.0, "calibrated:maximal water diuresis dilutes urine to ~50-100 mOsm/kg (target renal.water.pedersen_response)", "mOsm/kg"),
    "loop_medulla": (0.75, "calibrated:loop block abolishes medullary gradient", ""),
    "other_osm": (0.15, "calibrated:non-electrolyte non-urea urinary solutes", "mOsm/min"),
    "fe_urea0": (0.5, "calibrated:fractional urea excretion ~50%", ""),
    "fe_urea_adh_exp": (0.25, "calibrated:FEurea below 35% in prerenal states with high ADH", ""),
    # ---- creatinine / urea ----
    "cr_gen_mg_kg_day_male": (22.0, "calibrated:creatinine generation ~20-25 mg/kg/day in men", ""),
    "cr_gen_mg_kg_day_female": (17.0, "calibrated:creatinine generation ~15-20 mg/kg/day in women", ""),
    "cr_secretion": (0.10, "calibrated:tubular creatinine secretion ~10% of clearance", ""),
    "cr_kie_ml_min": (275.0, "waikar2009", "mL/min; creatinine clearance from cells (where it is made) to ECF"),
    "urea_gen_mmol_kg_day": (4.8, "calibrated:urea generation at ~1 g/kg/day protein", ""),
    # ---- hormones ----
    "pra0": (1.0, "calibrated:supine plasma renin activity", "ng/mL/h"),
    "ang2_0": (15.0, "calibrated:supine plasma angiotensin II of roughly 10-30 pg/mL (no verified target yet)", "pg/mL"),
    "aldo0": (8.0, "calibrated:supine aldosterone inside the reference range (target renal.raas.aldosterone_normal 0-21 ng/dL)", "ng/dL"),
    "renin_rpp_k": (0.04, "calibrated:renin rises as renal perfusion pressure falls", "1/mmHg"),
    "renin_md_exp": (0.7, "calibrated:macula densa NaCl uptake signal; loop diuretics raise renin 2-3x", ""),
    "renin_symp_exp": (1.0, "calibrated:renal sympathetic (beta-1) stimulation of renin", ""),
    "renin_fb_exp": (0.5, "calibrated:AngII short-loop feedback on renin", ""),
    "renin_np_exp": (0.3, "calibrated:natriuretic peptides suppress renin", ""),
    "renin_tau": (900.0, "calibrated:plasma renin activity changes over tens of minutes (renin half-life ~10-15 min)", "s"),
    "ang2_tau": (120.0, "calibrated:angiotensin II plasma half-life under a minute; follows renin within minutes", "s"),
    "aldo_tau": (1800.0, "calibrated:aldosterone secretion response", "s"),
    "aldo_act_tau": (5400.0, "calibrated:genomic aldosterone action delay", "s"),
    "aldo_ang_exp": (0.7, "calibrated:aldosterone rise with renin on salt restriction and standing (targets renal.raas.*)", ""),
    "aldo_k_exp": (3.0, "calibrated:steep aldosterone response to plasma K (~doubling for +1 mmol/L)", ""),
    "aldo_np_exp": (0.3, "calibrated:natriuretic peptides suppress aldosterone", ""),
    "ang2_vaso": (0.12, "calibrated:AngII systemic vasoconstriction", "fractional R change per unit effect"),
    "adh_slope": (0.63, "calibrated:vasopressin vs plasma osmolality slope (target renal.adh.osmoregulation)", "pg/mL per mOsm"),
    "adh_threshold": (283.3, "calibrated:threshold such that resting vasopressin is ~1.1 pg/mL at effective osmolality 285 "
                             "(target renal.water.pedersen_adh baseline; Baylis threshold ~284, target renal.adh.osmoregulation)", "mOsm/kg effective"),
    "adh_vol_k_loss": (15.0, "calibrated:non-osmotic ADH release rises steeply beyond ~5-10% volume loss", ""),
    "adh_vol_k_gain": (3.0, "calibrated:volume expansion suppresses ADH modestly", ""),
    "adh_map_k": (0.08, "calibrated:non-osmotic vasopressin release once arterial pressure falls >10 mmHg (steep, exponential)", "1/mmHg beyond a 10 mmHg fall"),
    "adh_floor": (0.6, "calibrated:vasopressin nadir 0.65 pg/mL after a 20 mL/kg water load (target renal.water.pedersen_adh); "
                       "basal secretion when plasma osmolality is below threshold", "pg/mL"),
    "adh_tau": (1000.0, "calibrated:vasopressin plasma half-life ~10-20 min", "s"),
    "adh_renal_tau": (1800.0, "calibrated:collecting-duct water permeability falls (aquaporin-2 removal) ~30 min behind plasma "
                              "vasopressin: water diuresis is small in hour 1 and peaks in hour 2 (target "
                              "renal.water.pedersen_response)", "s"),
    "adh_renal_tau_on": (300.0, "calibrated:antidiuresis returns within minutes of a vasopressin rise (aquaporin-2 insertion), "
                                "so the diuresis ends by hour 4 without overshoot (targets renal.water.pedersen_response, "
                                "renal.water.pedersen_adh at 270 min)", "s"),
    "adh_hill": (1.0, "calibrated:urine osmolality rises gradually with vasopressin (Robertson's relation), about 1000 "
                      "mOsm/kg near 3 pg/mL (target renal.water.deprivation_12h)", ""),
    "adh_offset": (0.6, "calibrated:urine is maximally dilute at or below the basal vasopressin floor (Robertson's "
                        "vasopressin-urine osmolality relation: maximal dilution below ~0.5 pg/mL; urine 72 mOsm/kg at the "
                        "water-load nadir, target renal.water.pedersen_response)", "pg/mL"),
    "anp0": (30.0, "calibrated:normal plasma ANP ~20-50 pg/mL", "pg/mL"),
    "anp_cvp_k": (0.12, "calibrated:ANP rises 2-3x with acute atrial stretch", "1/mmHg"),
    "anp_tau": (210.0, "calibrated:ANP plasma half-life ~2-3 min", "s"),
    "bnp0": (20.0, "calibrated:healthy BNP below the 35 pg/mL rule-out limit (target renal.np.bnp_normal)", "pg/mL"),
    "bnp_lvedp_k": (0.12, "calibrated:BNP vs LV filling pressure", "1/mmHg"),
    "bnp_syn_tau": (7200.0, "calibrated:BNP synthesis response (gene expression)", "s"),
    "np_renal_frac": (0.25, "calibrated:about 25% of natriuretic peptide clearance is renal (target renal.np.kidney_function)",
                      ""),
    "bnp_half": (1200.0, "calibrated:BNP half-life ~20 min (target renal.np.bnp_halflife)", "s"),
    "ntbnp_half": (7200.0, "calibrated:NT-proBNP half-life ~120 min, renally cleared (target renal.np.ntprobnp_halflife)", "s"),
    "ntbnp_ratio": (2.5, "calibrated:NT-proBNP/BNP at steady state with normal kidneys", ""),
    # ---- intake (default hospital diet), losses ----
    "diet_water_ml_day": (2200.0, "calibrated:usual oral fluid + food water", ""),
    "metabolic_water_ml_day": (300.0, "calibrated:water of oxidation ~250-350 mL/day in an adult (textbook)", ""),
    "diet_na_mmol_day": (100.0, "calibrated:~2.3 g/day sodium, a standard hospital cardiac diet", ""),
    "diet_k_mmol_day": (70.0, "calibrated:usual adult potassium intake ~60-80 mmol/day", ""),
    "diet_cl_mmol_day": (110.0, "calibrated:chloride intake with NaCl and KCl", ""),
    "diet_mg_mmol_day": (4.0, "calibrated:absorbed dietary Mg (~1/3 of ~12 mmol/day intake)", ""),
    "gut_na_loss_frac": (0.03, "calibrated:~3% of Na intake lost in stool and sweat", ""),
    "insensible_ml_day": (850.0, "calibrated:insensible loss ~10-12 mL/kg/day", ""),
    "stool_water_ml_day": (100.0, "calibrated:normal stool water ~100-200 mL/day (textbook)", ""),
    "stool_k_frac": (0.1, "calibrated:~10% of K intake lost in stool", ""),
}

# Per litre (mmol, protein g, glucose g). Product compositions, not physiology: "structural".
IV_FLUIDS: dict[str, dict[str, float]] = {
    "ns": dict(na=154.0, k=0.0, cl=154.0, mg=0.0, protein=0.0, glucose=0.0),        # 0.9% NaCl
    "half_ns": dict(na=77.0, k=0.0, cl=77.0, mg=0.0, protein=0.0, glucose=0.0),     # 0.45% NaCl
    "hypertonic3": dict(na=513.0, k=0.0, cl=513.0, mg=0.0, protein=0.0, glucose=0.0),
    "lr": dict(na=130.0, k=4.0, cl=109.0, mg=0.0, protein=0.0, glucose=0.0),        # lactated Ringer's
    "hartmann": dict(na=131.0, k=5.0, cl=111.0, mg=0.0, protein=0.0, glucose=0.0),  # Hartmann's (lactate not modelled)
    "plasmalyte": dict(na=140.0, k=5.0, cl=98.0, mg=1.5, protein=0.0, glucose=0.0),
    "d5w": dict(na=0.0, k=0.0, cl=0.0, mg=0.0, protein=0.0, glucose=50.0),          # 5% dextrose
    # albumin: chloride content varies by manufacturer and is not modelled
    "albumin5": dict(na=145.0, k=0.0, cl=0.0, mg=0.0, protein=50.0, glucose=0.0),
    "albumin25": dict(na=145.0, k=0.0, cl=0.0, mg=0.0, protein=250.0, glucose=0.0),
}


def landis_pappenheimer(tp_gdl: float) -> float:
    """Colloid osmotic pressure (mmHg) from total protein (g/dL)."""
    c = max(tp_gdl, 0.0)
    return 2.1 * c + 0.16 * c * c + 0.009 * c ** 3


def nrh(a: float, cap: float, curv: float) -> float:
    """Non-rectangular hyperbola: smooth min(a, cap) with curvature curv (1 = sharp corner)."""
    if cap <= 0.0:
        return 0.0
    t = a + cap
    return (t - math.sqrt(max(t * t - 4.0 * curv * a * cap, 0.0))) / (2.0 * curv)


class FluidRenal(Module):
    name = "fluid_renal"

    def __init__(self, nephron_frac: float = 1.0, overrides: dict | None = None):
        super().__init__()
        self.nephron_frac = nephron_frac
        self.P = {k: v[0] for k, v in PARAMS.items()}
        if overrides:
            for k, v in overrides.items():
                if k not in self.P:
                    raise KeyError(k)
                self.P[k] = float(v)

    # ------------------------------------------------------------------ helpers
    def ecf(self) -> float:
        return self.s["v_plasma"] + self.s["v_isf"]

    def tbw(self) -> float:
        return self.ecf() + self.s["v_icf"]

    def body_water(self) -> float:
        """All water tracked by the module (TBW + lung interstitium + alveolar flooding)."""
        return self.tbw() + self.s["lung_isf"] + self.s["lung_alv"]

    def conc(self, key: str) -> float:
        return self.s[key] / self.ecf() * 1000.0

    def gfr_rel(self) -> float:
        """Current GFR relative to the healthy reference man's (gfr0_ml_min_173 at bsa_ref_m2); drug renal
        clearance scales with it (physio/drugs)."""
        gfr = self.s.get("L", {}).get("gfr", self.s["gfr_ref"] * self.nephron_frac)
        return max(gfr, 0.0) / (self.P["gfr0_ml_min_173"] * self.P["bsa_ref_m2"] / 1.73)

    def tp_plasma(self) -> float:
        return self.s["prot_p"] / self.s["v_plasma"] * 100.0

    def tp_isf(self) -> float:
        return self.s["prot_isf"] / self.s["v_isf"] * 100.0

    def _glucose(self, pt) -> float:
        return pt.signals.get("glucose_mmol", self.P["glucose_default"])

    # ------------------------------------------------------------------ init
    def init(self, pt) -> None:
        P, sp = self.P, pt.spec
        s = self.s
        s.clear()
        o = pt.last_obs
        male = sp.sex.upper().startswith("M")
        tbw = sp.weight_kg * (P["tbw_frac_male"] if male else P["tbw_frac_female"]) * 1000.0
        icf = tbw * P["icf_frac_tbw"]
        ecf = tbw - icf
        bv = pt.blood_volume()
        rbc = bv * sp.hct
        plasma = bv - rbc
        isf = ecf - plasma
        glu = self._glucose(pt)
        s.update(
            v_plasma=plasma, v_isf=isf, v_isf0=isf, v_icf=icf, v_rbc=rbc, weight0=sp.weight_kg, tbw0=tbw,
            na_ecf=P["na0"] * ecf / 1000.0, cl_ecf=P["cl0"] * ecf / 1000.0,
            k_ecf=P["k0"] * ecf / 1000.0, k_icf=P["k_icf_conc"] * icf / 1000.0,
            mg_ecf=P["mg0"] * ecf / 1000.0, mg_pool=P["mg_pool"],
            prot_p=P["tp_plasma0"] * 10.0 * plasma / 1000.0, prot_isf=P["tp_isf0"] * 10.0 * isf / 1000.0,
            lung_isf=P["lung_isf0"], lung_alv=0.0,
            pra=P["pra0"], ang2=P["ang2_0"], aldo=P["aldo0"], aldo_act=1.0, anp=P["anp0"],
            bnp=P["bnp0"], ntbnp=P["bnp0"] * P["ntbnp_ratio"], bnp_syn=1.0,
            m_rren=1.0, md=1.0, gut_w=0.0, lymph=P["lymph_rest_ml_min"], lung_lymph=P["lung_lymph_rest_ml_min"],
            # cumulative ledgers (mL, mmol, g)
            uo_cum=0.0, uosmol_cum=0.0, una_cum=0.0, uk_cum=0.0, ucl_cum=0.0, umg_cum=0.0, uglu_cum_g=0.0,
            w_in=0.0, w_out=0.0, na_in=0.0, na_out=0.0, k_in=0.0, k_out=0.0, cl_in=0.0, cl_out=0.0,
        )
        s["k_icf0"] = s["k_icf"]
        s["gut_w"] = (P["diet_water_ml_day"] / 1440.0) * P["gut_water_t_half"] / math.log(2.0)
        s["gut_w0"] = s["gut_w"]
        s["osm_icf"] = (2.0 * P["na0"] + glu) * icf / 1000.0  # fixed effective ICF osmoles (mOsm)
        # reference hemodynamics
        s["rbf0"] = o["renal_blood_flow_mlmin"]
        s["rpp0"] = o["map_mmhg"] - o["cvp_mmhg"]
        s["f_es0"] = o.get("f_es", 1.0) or 1.0
        s["lvedp0"] = o.get("lvedp_mmhg", 10.0)
        s["map0"] = o["map_mmhg"]
        s["cvp0"] = o["cvp_mmhg"]
        s["bv0"] = bv
        s["cop0"] = landis_pappenheimer(self.tp_plasma())
        age_drop = max(0.0, sp.age - 40.0) * P["gfr_age_slope"]
        s["gfr_ref"] = max(P["gfr0_ml_min_173"] * sp.bsa_m2 / 1.73 - age_drop, 10.0)
        # creatinine & urea generation; start at steady state
        gen = P["cr_gen_mg_kg_day_male"] if male else P["cr_gen_mg_kg_day_female"]
        s["cr_gen"] = gen * sp.weight_kg / 1440.0           # mg/min
        s["urea_gen"] = P["urea_gen_mmol_kg_day"] * sp.weight_kg / 1440.0   # mmol/min
        # systemic Starling equilibrium: capillary pressure fraction such that resting filtration
        # equals resting lymph flow
        pven = self._pven(o)
        pip = s["cop0"]
        pii = landis_pappenheimer(self.tp_isf())
        s["jc"] = P["glyx_jc_frac"] * P["lymph_rest_ml_min"]
        pig = landis_pappenheimer(self._c_glyx(P["lymph_rest_ml_min"], self.tp_plasma(), self.tp_isf()))
        pc_needed = P["lymph_rest_ml_min"] / P["kf_sys"] + P["pif0"] + P["sigma_sys"] * (pip - pig)
        s["pc_frac"] = (pc_needed - pven) / (o["map_mmhg"] - pven)
        if not 0.0 < s["pc_frac"] < 0.6:
            raise ValueError(f"capillary pressure fraction out of range: {s['pc_frac']:.3f}")
        s["lymph0"] = P["lymph_rest_ml_min"]
        self._calibrate_protein()
        # lung: resting perimicrovascular pressure such that filtration equals resting lung lymph
        pi_i_l = P["pi_if_lung_frac"] * pip
        s["pif_lung0"] = (o["p_pc_mmhg"] - P["sigma_lung"] * (pip - pi_i_l)
                          - P["lung_lymph_rest_ml_min"] / P["kf_lung"])
        s["lung_lymph0"] = P["lung_lymph_rest_ml_min"]
        # tubular set-points so that baseline excretion = intake
        gfr = s["gfr_ref"] * self.nephron_frac
        cr_conc = s["cr_gen"] / (gfr * (1 + P["cr_secretion"]) / 100.0)     # mg/dL in ECF (= plasma)
        s["cr"] = cr_conc * self.ecf() / 100.0                             # mg in ECF
        # two-compartment kinetics (waikar2009): made in cells, diffuses out with clearance Kie
        s["cr_icf"] = (cr_conc + s["cr_gen"] / (P["cr_kie_ml_min"] / 100.0)) * s["v_icf"] / 100.0
        bun_mmol = s["urea_gen"] / (gfr / 1000.0 * P["fe_urea0"])
        s["urea"] = bun_mmol * tbw / 1000.0
        self._calibrate_tubules(gfr)
        s["adh"] = self._adh_ss(pt, o)
        s["adh_eff"] = s["adh"]
        s["adh_base"] = s["adh"]
        frac = (s["uosm_target0"] - P["uosm_min"]) / (P["uosm_max"] - P["uosm_min"])
        frac = min(max(frac, 0.02), 0.98)
        x0 = max(s["adh"] - P["adh_offset"], 0.05)
        s["adh_k"] = x0 * (1.0 / frac - 1.0) ** (1.0 / P["adh_hill"])   # vasopressin above offset for half-maximal concentration
        s["L"] = {}
        self._kidney(pt, o, 0.0)

    def _calibrate_tubules(self, gfr: float) -> None:
        P, s = self.P, self.s
        f_na = gfr / 1000.0 * P["na0"]                                     # mmol/min
        d1 = f_na * (1.0 - P["phi_pt0"])
        d2 = d1 * (1.0 - P["phi_loh"])
        s["d2_0"] = d2
        r_dct = d2 * P["phi_dct0"]
        # saturable DCT: R = cap*D/(D+Km), slope at baseline = dct_slope
        km_d = d2 * P["dct_slope"] / (P["phi_dct0"] - P["dct_slope"])
        s["dct_km"] = km_d
        s["dct_cap"] = r_dct * (d2 + km_d) / d2
        d3 = d2 - r_dct
        u_na_target = P["diet_na_mmol_day"] * (1.0 - P["gut_na_loss_frac"]) / 1440.0
        r_cd = d3 - u_na_target
        if r_cd <= 0:
            raise ValueError("baseline Na delivery below intake; check GFR/fractions")
        phi_cd = r_cd / d3
        km_c = d3 * P["cd_slope"] / max(phi_cd - P["cd_slope"], 1e-3)
        s["cd_km"] = km_c
        s["cd_cap"] = r_cd * (d3 + km_c) / d3
        s["d3_0"] = d3
        # potassium: distal secretion so that urine K = intake - stool
        dk = gfr / 1000.0 * P["k0"] * P["fd_k"]
        u_k_target = P["diet_k_mmol_day"] * (1.0 - P["stool_k_frac"]) / 1440.0
        s["k_sec0"] = u_k_target - 0.3 * dk
        # chloride: urinary Cl tracks Na + K so that Cl intake is excreted
        u_cl_target = P["diet_cl_mmol_day"] * (1.0 - P["gut_na_loss_frac"]) / 1440.0
        s["cl_frac"] = u_cl_target / (u_na_target + u_k_target)
        # water: urine flow target = intake + metabolic - insensible - stool
        uo_target = (P["diet_water_ml_day"] + P["metabolic_water_ml_day"] - P["insensible_ml_day"]
                     - P["stool_water_ml_day"]) / 1440.0                       # mL/min
        bun_mmol = s["urea"] / (s["tbw0"] / 1000.0)
        f_glu = gfr / 1000.0 * P["glucose_default"]
        r2 = nrh(P["sglt2_frac"] * f_glu, P["tm2_mmol_min"] * self.nephron_frac, P["glu_curv"])
        e_osm = (2.0 * (u_na_target + u_k_target) + gfr / 1000.0 * bun_mmol * P["fe_urea0"]
                 + self._glucose_escape(max(f_glu - r2, 0.0)) + P["other_osm"])
        s["uosm_target0"] = e_osm / (uo_target / 1000.0)                      # mOsm/L needed
        # magnesium: FE so that urine Mg = absorbed intake at mg0
        s["fe_mg_base"] = (P["diet_mg_mmol_day"] / 1440.0) / (gfr / 1000.0 * 0.7 * P["mg0"])

    def _calibrate_protein(self) -> None:
        P, s = self.P, self.s
        cp = s["prot_p"] / s["v_plasma"]          # g/mL
        ci = s["prot_isf"] / s["v_isf"]
        jf = s["lymph0"]                           # mL/min, = filtration at rest
        # steady state: Jf*(1-sigma)*cp + PS*(cp-ci) = lymph*ci  -> PS (mL/min)
        s["ps_prot"] = max((jf * ci - jf * (1.0 - P["sigma_sys"]) * cp) / max(cp - ci, 1e-9), 0.0)

    # ------------------------------------------------------------------ Starling helpers
    def _pif(self) -> float:
        P, s = self.P, self.s
        knee = s["v_isf0"] + P["c_isf_low"] * (0.0 - P["pif0"])
        v = s["v_isf"]
        if v <= knee:
            return P["pif0"] + (v - s["v_isf0"]) / P["c_isf_low"]
        return (v - knee) / P["c_isf_high"]

    @staticmethod
    def _pven(o) -> float:
        q = (o["cerebral_flow_mlmin"], o["renal_blood_flow_mlmin"], o["splanchnic_flow_mlmin"],
             o["muscle_other_flow_mlmin"])
        p = (o["p_cer_mmhg"], o["p_ren_mmhg"], o["p_spl_mmhg"], o["p_oth_mmhg"])
        return sum(a * b for a, b in zip(p, q)) / max(sum(q), 1e-6)

    def _pc(self, o) -> float:
        pven = self._pven(o)
        return pven + self.s["pc_frac"] * (o["map_mmhg"] - pven)

    def _c_glyx(self, jv: float, cp: float, ci: float) -> float:
        """Protein concentration under the glycocalyx (g/dL): near the ultrafiltrate's when filtration sweeps
        back-diffusion away, approaching the interstitial value as filtration falls to zero (levick2010)."""
        c_uf = (1.0 - self.P["sigma_sys"]) * cp
        return c_uf + (ci - c_uf) * math.exp(-max(jv, 0.0) / self.s["jc"])

    def _sys_filtration(self, o) -> float:
        """Net systemic capillary filtration (mL/min) by the revised Starling principle."""
        P = self.P
        cp, ci = self.tp_plasma(), self.tp_isf()
        pip = landis_pappenheimer(cp)
        hyd = self._pc(o) - self._pif()
        kf, sg = P["kf_sys"], P["sigma_sys"]
        a0 = kf * (hyd - sg * (pip - landis_pappenheimer(ci)))   # with interstitial protein under the glycocalyx
        if a0 <= 0.0 or ci <= (1.0 - sg) * cp:
            return a0                                              # absorption is transient and sees interstitial fluid
        lo, hi = 0.0, a0                                           # root of jv = kf*(hyd - sg*(pip - pi_g(jv))) in (0, a0]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if mid - kf * (hyd - sg * (pip - landis_pappenheimer(self._c_glyx(mid, cp, ci)))) < 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _lung_pif(self) -> float:
        return self.s["pif_lung0"] + (self.s["lung_isf"] - self.P["lung_isf0"]) / self.P["c_lung_isf"]

    def _lung_filtration(self, o) -> float:
        P = self.P
        pip = landis_pappenheimer(self.tp_plasma())
        return P["kf_lung"] * ((o["p_pc_mmhg"] - self._lung_pif())
                               - P["sigma_lung"] * pip * (1.0 - P["pi_if_lung_frac"]))

    def _glucose_escape(self, e: float) -> float:
        """Glucose (mmol/min) escaping SGLT1, given delivery e past SGLT2: near zero at normal
        delivery, a rising fraction as delivery grows (SGLT1 saturation)."""
        P = self.P
        en, kn = e ** P["sglt1_n"], P["sglt1_k"] ** P["sglt1_n"]
        return e * en / (en + kn)

    def _adh_ss(self, pt, o) -> float:
        P, s = self.P, self.s
        eff_osm = 2.0 * self.conc("na_ecf") + self._glucose(pt)
        osm_part = max(P["adh_floor"], P["adh_slope"] * (eff_osm - P["adh_threshold"]))
        loss = (s["bv0"] - pt.blood_volume()) / s["bv0"]
        if loss > 0.05:
            vol = math.exp(P["adh_vol_k_loss"] * (loss - 0.05))
        elif loss < 0.0:
            vol = math.exp(P["adh_vol_k_gain"] * loss)
        else:
            vol = 1.0
        hyp = math.exp(P["adh_map_k"] * max(0.0, s["map0"] - o["map_mmhg"] - 10.0))
        return min(osm_part * vol * hyp, 500.0)

    # ------------------------------------------------------------------ step
    def step(self, pt, dt: float, o: dict) -> None:
        P, s = self.P, self.s
        sig = pt.signals
        dtm = dt / 60.0  # minutes
        # ---- intake ----------------------------------------------------------
        po_w = sig.get("po_water_ml_min", P["diet_water_ml_day"] / 1440.0)
        kg = math.log(2.0) / P["gut_water_t_half"]
        g_new = s["gut_w"] * math.exp(-kg * dtm) + po_w / kg * (1.0 - math.exp(-kg * dtm))
        absorbed = s["gut_w"] + po_w * dtm - g_new                         # mL over this step
        s["gut_w"] = g_new
        w_in = (absorbed / dtm if dtm > 0 else 0.0) \
            + sig.get("metabolic_water_ml_min", P["metabolic_water_ml_day"] / 1440.0) + sig.get("iv_water_ml_min", 0.0)
        absorb_na = 1.0 - P["gut_na_loss_frac"]
        na_in = sig.get("po_na_mmol_min", P["diet_na_mmol_day"] / 1440.0) * absorb_na + sig.get("iv_na_mmol_min", 0.0)
        cl_in = sig.get("po_cl_mmol_min", P["diet_cl_mmol_day"] / 1440.0) * absorb_na + sig.get("iv_cl_mmol_min", 0.0)
        k_in = (sig.get("po_k_mmol_min", P["diet_k_mmol_day"] / 1440.0) * (1.0 - P["stool_k_frac"])
                + sig.get("iv_k_mmol_min", 0.0))
        mg_in = sig.get("po_mg_mmol_min", P["diet_mg_mmol_day"] / 1440.0) + sig.get("iv_mg_mmol_min", 0.0)
        prot_in = sig.get("iv_protein_g_min", 0.0)
        for fname, comp in IV_FLUIDS.items():
            r = sig.get(f"iv_{fname}_ml_min", 0.0)
            if r:
                w_in += r
                na_in += r * comp["na"] / 1000.0
                k_in += r * comp["k"] / 1000.0
                cl_in += r * comp["cl"] / 1000.0
                mg_in += r * comp["mg"] / 1000.0
                prot_in += r * comp["protein"] / 1000.0
        kc = self.conc("k_ecf")
        k_gut = sig.get("gut_k_binding_mmol_min", 0.0) * kc / P["k0"]   # binders: colonic K secretion
        w_loss = (P["insensible_ml_day"] * sig.get("insensible_mult", 1.0) + P["stool_water_ml_day"]) / 1440.0
        s["v_plasma"] += (w_in - w_loss) * dtm
        s["na_ecf"] += na_in * dtm
        s["cl_ecf"] += cl_in * dtm
        s["k_ecf"] += (k_in - k_gut) * dtm
        s["mg_ecf"] += mg_in * dtm
        s["prot_p"] += prot_in * dtm
        s["w_in"] += w_in * dtm
        s["w_out"] += w_loss * dtm
        s["na_in"] += na_in * dtm
        s["cl_in"] += cl_in * dtm
        s["k_in"] += k_in * dtm
        s["k_out"] += k_gut * dtm
        # ---- systemic capillary exchange --------------------------------------
        jf = self._sys_filtration(o)
        pif = self._pif()
        if pif >= P["pif0"]:
            f = min(1.0 + P["lymph_gain_hi"] * (pif - P["pif0"]), P["lymph_max"])
        else:
            f = max(math.exp(P["lymph_k_lo"] * (pif - P["pif0"])), P["lymph_floor"])
        lymph = s["lymph0"] * f
        cp = s["prot_p"] / s["v_plasma"]
        ci = s["prot_isf"] / s["v_isf"]
        conv = jf * (1.0 - P["sigma_sys"]) * (cp if jf > 0 else ci)
        jprot = conv + s["ps_prot"] * (cp - ci) - lymph * ci        # g/min, plasma -> ISF
        s["lymph"] = lymph
        dv = (jf - lymph) * dtm
        s["v_plasma"] -= dv
        s["v_isf"] += dv
        s["prot_p"] -= jprot * dtm
        s["prot_isf"] += jprot * dtm
        # ---- lung ---------------------------------------------------------------
        jl = self._lung_filtration(o)
        lpif = self._lung_pif()
        llymph = s["lung_lymph0"] * min(max(1.0 + P["lung_lymph_gain"] * (lpif - s["pif_lung0"]), P["lymph_floor"]),
                                        P["lung_lymph_max"])
        excess = s["lung_isf"] - P["lung_isf0"] - P["flood_threshold"]
        flood = P["flood_rate"] * max(excess, 0.0)
        clear = P["alv_clear"] * s["lung_alv"]
        s["lung_lymph"] = llymph
        s["lung_isf"] += (jl - llymph - flood + clear) * dtm
        s["lung_alv"] += (flood - clear) * dtm
        s["v_plasma"] -= (jl - llymph) * dtm
        # ---- kidney ---------------------------------------------------------------
        self._kidney(pt, o, dtm)
        # ---- internal K balance -------------------------------------------------
        kc = self.conc("k_ecf")
        uptake = P["k_pump_flux0"] * (kc / P["k0"]) * sig.get("k_uptake_mult", 1.0)
        leak = P["k_pump_flux0"] * (s["k_icf"] / s["k_icf0"]) ** P["k_icf_exp"]
        s["k_ecf"] += (leak - uptake) * dtm
        s["k_icf"] += (uptake - leak) * dtm
        # ---- magnesium exchange with tissue -----------------------------------------
        mgc = self.conc("mg_ecf")
        flux = (s["mg_pool"] - P["mg_pool"] * mgc / P["mg0"]) / P["mg_exch_tau"]
        s["mg_ecf"] += flux * dtm
        s["mg_pool"] -= flux * dtm
        # ---- water: ICF/ECF osmotic equilibrium --------------------------------------
        glu = self._glucose(pt)
        e_ecf = 2.0 * s["na_ecf"] + glu * self.ecf() / 1000.0
        tbw = self.tbw()
        d_ecf = tbw * e_ecf / (e_ecf + s["osm_icf"]) - self.ecf()
        s["v_isf"] += d_ecf
        s["v_icf"] -= d_ecf
        # ---- hormones ------------------------------------------------------------------
        self._hormones(pt, o, dt)
        # ---- couple plasma volume to the circulation ---------------------------------------
        pt.add_blood_volume(s["v_plasma"] + s["v_rbc"] - pt.blood_volume())

    def _kidney(self, pt, o, dtm: float) -> None:
        P, s = self.P, self.s
        sig = pt.signals
        rpp = o["map_mmhg"] - o["cvp_mmhg"]
        np_eff = s["anp"] / P["anp0"]
        np_term = (np_eff - 1.0) / (np_eff + 1.0)          # -1..1, 0 at baseline
        ang_eff = s["ang2"] / P["ang2_0"] * (1.0 - sig.get("at1_block", 0.0))
        ang_support = min(ang_eff, 1.0)
        knee = P["rpp_knee"] + P["acei_knee_shift"] * (1.0 - ang_support)
        floor = P["rpp_floor"] + 0.5 * P["acei_knee_shift"] * (1.0 - ang_support)
        g = 1.0 if rpp >= knee else max(0.0, (rpp - floor) / (knee - floor))
        # renal blood flow autoregulation: afferent resistance controller on the CV renal bed
        cl = self.conc("cl_ecf")
        cl_vc = math.exp(-P["cl_renal_k"] * max(cl - P["cl0"], 0.0))      # hyperchloraemic afferent constriction
        rbf_target = s["rbf0"] * max(g, 0.05) * (1.0 + 0.001 * max(rpp - s["rpp0"], 0.0)) * cl_vc
        if dtm > 0:
            err = o["renal_blood_flow_mlmin"] / max(rbf_target, 1.0) - 1.0
            s["m_rren"] = min(max(s["m_rren"] * math.exp(err * min(dtm * 60.0 / P["autoreg_tau"], 0.5)), 0.3), 6.0)
            pt.set_effect("ren_ra", "renal_autoreg", s["m_rren"])
        cong = max(0.5, 1.0 - P["cong_slope"] * max(0.0, o["cvp_mmhg"] - P["cong_cvp"]))
        tgf = max(s["md"], 0.05) ** (-P["tgf_exp"])
        gfr = (s["gfr_ref"] * self.nephron_frac * g * cong * tgf
               * (1.0 - P["acei_gfr_drop"] * (1.0 - ang_support))
               * (1.0 + P["np_gfr_gain"] * np_term) * cl_vc * sig.get("gfr_mult", 1.0))
        gfr = max(gfr, 0.0)
        hct = s["v_rbc"] / (s["v_rbc"] + s["v_plasma"])
        rpf = o["renal_blood_flow_mlmin"] * (1.0 - hct)
        na = self.conc("na_ecf")
        k = self.conc("k_ecf")
        # ---- glucose (SGLT2 then SGLT1) ----
        glu = self._glucose(pt)
        f_glu = gfr / 1000.0 * glu                                   # mmol/min
        tm2 = P["tm2_mmol_min"] * self.nephron_frac
        r2_free = nrh(P["sglt2_frac"] * f_glu, tm2, P["glu_curv"])
        r2 = nrh(P["sglt2_frac"] * f_glu, tm2 * (1.0 - sig.get("sglt2", 0.0)), P["glu_curv"])
        u_glu = self._glucose_escape(max(f_glu - r2, 0.0))
        # ---- sodium ----
        f_na = gfr / 1000.0 * na
        symp = max(o.get("f_es", s["f_es0"]), 1e-3) / s["f_es0"]
        cop = landis_pappenheimer(self.tp_plasma())
        phi_pt = (P["phi_pt0"] * (1.0 - P["k_pn"] * (rpp - s["rpp0"]))
                  * (1.0 + P["k_ang_pt"] * (ang_eff - 1.0))
                  * (1.0 + P["k_symp_pt"] * (symp - 1.0))
                  * (1.0 + P["k_cop_pt"] * (cop - s["cop0"]))
                  * (1.0 - P["ca_pt_frac"] * sig.get("ca_inhib", 0.0)))
        if f_na > 0:
            phi_pt -= max(r2_free - r2, 0.0) / f_na       # Na co-transported with the blocked glucose (1:1)
        phi_pt = min(max(phi_pt, 0.2), 0.85)
        d1 = f_na * (1.0 - phi_pt)
        lb = sig.get("loop_block", 0.0)
        d2 = d1 - d1 * P["phi_loh"] * (1.0 - lb)
        md = max(d2 / s["d2_0"] * (1.0 - lb), 0.02)        # macula densa NaCl uptake (NKCC2)
        r_dct = s["dct_cap"] * d2 / (d2 + s["dct_km"]) * (1.0 - sig.get("dct_block", 0.0))
        d3 = d2 - r_dct
        aldo_eff = s["aldo_act"] * (1.0 - sig.get("mr_block", 0.0))
        cd_mult = (1.0 + P["aldo_cd_gain"] * (aldo_eff - 1.0) / (1.0 + abs(aldo_eff - 1.0))) \
            * (1.0 - P["np_cd_gain"] * np_term)
        r_cd = s["cd_cap"] * cd_mult * d3 / (d3 + s["cd_km"]) * (1.0 - sig.get("enac_block", 0.0))
        r_cd = min(r_cd, 0.98 * d3)
        u_na = max(d3 - r_cd, 0.0)
        # ---- potassium ----
        dk = gfr / 1000.0 * k * P["fd_k"] * (1.0 + P["fd_k_loop"] * lb)
        flow_term = max(d3 / s["d3_0"], 1e-3) ** P["k_sec_flow_exp"]
        k_sec = (s["k_sec0"] * max(aldo_eff, 0.05) ** P["k_sec_aldo_exp"] * flow_term
                 * (k / P["k0"]) ** P["k_sec_k_exp"] * (1.0 - sig.get("enac_block", 0.0)))
        u_k = max(0.3 * dk + k_sec, 0.0)
        # ---- chloride, magnesium ----
        u_cl = s["cl_frac"] * (u_na + u_k) * (cl / P["cl0"]) ** 2
        mgc = self.conc("mg_ecf")
        fe_mg = s["fe_mg_base"] * math.exp(P["fe_mg_k"] * (mgc - P["mg0"])) * (1.0 + P["fe_mg_loop"] * lb)
        u_mg = gfr / 1000.0 * 0.7 * mgc * min(fe_mg, 0.9)
        # ---- urea and urine flow ----
        bun_mmol = s["urea"] / (self.tbw() / 1000.0)
        adh = s["adh_eff"]          # renal (collecting-duct) vasopressin effect, incl. exogenous agonist
        adh_rel = max(adh, 0.05) / s["adh_base"]
        fe_urea = min(max(P["fe_urea0"] * adh_rel ** (-P["fe_urea_adh_exp"]) * (1.0 + 0.3 * lb), 0.2), 0.8)
        u_urea = gfr / 1000.0 * bun_mmol * fe_urea
        e_osm = 2.0 * (u_na + u_k) + u_urea + u_glu + P["other_osm"]
        medulla = 1.0 - P["loop_medulla"] * lb
        uo_max = P["uosm_max"] * medulla + 300.0 * (1.0 - medulla)
        uo_min = P["uosm_min"] * medulla + 250.0 * (1.0 - medulla)
        x = max(adh - P["adh_offset"], 0.0)
        xn = x ** P["adh_hill"]
        frac = xn / (xn + s["adh_k"] ** P["adh_hill"])
        uosm = uo_min + (uo_max - uo_min) * frac
        uflow = e_osm / uosm * 1000.0                    # mL/min
        # ---- creatinine ----
        cr_conc = s["cr"] / (self.ecf() / 100.0)          # mg/dL (plasma = ECF)
        cr_clear = gfr * (1.0 + P["cr_secretion"]) / 100.0 * cr_conc   # mg/min
        cr_out = P["cr_kie_ml_min"] / 100.0 * (s["cr_icf"] / (s["v_icf"] / 100.0) - cr_conc)   # mg/min cells -> ECF
        if dtm > 0:
            s["v_plasma"] -= uflow * dtm
            s["na_ecf"] -= u_na * dtm
            s["k_ecf"] -= u_k * dtm
            s["cl_ecf"] -= u_cl * dtm
            s["mg_ecf"] -= u_mg * dtm
            s["urea"] += (s["urea_gen"] - u_urea) * dtm
            s["cr"] += (cr_out - cr_clear) * dtm
            s["cr_icf"] += (s["cr_gen"] - cr_out) * dtm
            s["uo_cum"] += uflow * dtm
            s["uosmol_cum"] += e_osm * dtm
            s["una_cum"] += u_na * dtm
            s["uk_cum"] += u_k * dtm
            s["ucl_cum"] += u_cl * dtm
            s["umg_cum"] += u_mg * dtm
            s["uglu_cum_g"] += u_glu * 0.18 * dtm
            s["w_out"] += uflow * dtm
            s["na_out"] += u_na * dtm
            s["k_out"] += u_k * dtm
            s["cl_out"] += u_cl * dtm
        s["md"] = md
        s["L"] = dict(gfr=gfr, rpf=rpf, uflow=uflow, u_na=u_na, u_k=u_k, u_cl=u_cl, u_glu=u_glu, f_na=f_na,
                      rpp=rpp, uosm=uosm, d2=d2, d3=d3, f_k=gfr / 1000.0 * k, dk=dk, phi_pt=phi_pt, md=md, fe_urea=fe_urea)

    def _hormones(self, pt, o, dt: float) -> None:
        P, s = self.P, self.s
        sig = pt.signals
        L = s["L"]

        def relax(key, target, tau):
            s[key] += (target - s[key]) * min(dt / tau, 1.0)

        # ANP: atrial stretch; neprilysin inhibition slows its clearance
        nep = sig.get("neprilysin_inhib", 0.0)
        anp_ss = P["anp0"] * math.exp(P["anp_cvp_k"] * (o["cvp_mmhg"] - s["cvp0"])) / (1.0 - 0.5 * nep)
        relax("anp", min(anp_ss, 30.0 * P["anp0"]), P["anp_tau"])
        np_eff = s["anp"] / P["anp0"]
        # renin-angiotensin-aldosterone
        rpp = L.get("rpp", s["rpp0"])
        symp = max(o.get("f_es", s["f_es0"]), 1e-3) / s["f_es0"] * (1.0 - sig.get("beta1_block", 0.0))
        ang_prev = max(s["ang2"] / P["ang2_0"] * (1.0 - sig.get("at1_block", 0.0)), 1e-3)
        pra_ss = (P["pra0"] * math.exp(-P["renin_rpp_k"] * (rpp - s["rpp0"]))
                  * max(s["md"], 0.02) ** (-P["renin_md_exp"]) * max(symp, 0.05) ** P["renin_symp_exp"]
                  * ang_prev ** (-P["renin_fb_exp"]) * np_eff ** (-P["renin_np_exp"]))
        relax("pra", min(pra_ss, 50.0), P["renin_tau"])
        relax("ang2", P["ang2_0"] * s["pra"] / P["pra0"] * (1.0 - sig.get("ace_inhib", 0.0)), P["ang2_tau"])
        ang_eff = s["ang2"] / P["ang2_0"] * (1.0 - sig.get("at1_block", 0.0))
        k = self.conc("k_ecf")
        aldo_ss = (P["aldo0"] * max(ang_eff, 0.02) ** P["aldo_ang_exp"] * (k / P["k0"]) ** P["aldo_k_exp"]
                   * np_eff ** (-P["aldo_np_exp"]))
        relax("aldo", aldo_ss, P["aldo_tau"])
        relax("aldo_act", s["aldo"] / P["aldo0"], P["aldo_act_tau"])
        vaso = 1.0 + P["ang2_vaso"] * (2.0 * ang_eff / (1.0 + ang_eff) - 1.0)
        pt.set_effect("spl_ra", "ang2", vaso)
        pt.set_effect("oth_ra", "ang2", vaso)
        relax("adh", self._adh_ss(pt, o), P["adh_tau"])
        adh_tgt = s["adh"] + sig.get("adh_exogenous_pgml", 0.0)
        relax("adh_eff", adh_tgt, P["adh_renal_tau_on"] if adh_tgt > s["adh_eff"] else P["adh_renal_tau"])
        # natriuretic peptides (BNP from ventricular stretch, slow gene expression)
        lvedp = o.get("lvedp_mmhg", s["lvedp0"])
        relax("bnp_syn", math.exp(P["bnp_lvedp_k"] * (lvedp - s["lvedp0"])), P["bnp_syn_tau"])
        gfr_rel = max(L.get("gfr", s["gfr_ref"]) / s["gfr_ref"], 0.05)
        renal = 1.0 - P["np_renal_frac"] + P["np_renal_frac"] * gfr_rel
        kel = math.log(2.0) / P["bnp_half"] * (1.0 - 0.5 * nep) * renal
        kel_nt = math.log(2.0) / P["ntbnp_half"] * renal
        prod = P["bnp0"] * math.log(2.0) / P["bnp_half"] * s["bnp_syn"]
        s["bnp"] += (prod - kel * s["bnp"]) * dt
        prod_nt = P["bnp0"] * P["ntbnp_ratio"] * math.log(2.0) / P["ntbnp_half"] * s["bnp_syn"]
        s["ntbnp"] += (prod_nt - kel_nt * s["ntbnp"]) * dt

    # ------------------------------------------------------------------ outputs
    def outputs(self, pt) -> dict[str, float]:
        P, s = self.P, self.s
        L = s.get("L", {})
        glu = self._glucose(pt)
        na = self.conc("na_ecf")
        bun_mmol = s["urea"] / (self.tbw() / 1000.0)
        hct = s["v_rbc"] / (s["v_rbc"] + s["v_plasma"])
        gfr = L.get("gfr", float("nan"))
        rpf = L.get("rpf", float("nan"))
        weight = (s["weight0"] + (self.tbw() - s["tbw0"]) / 1000.0
                  + (s["lung_isf"] + s["lung_alv"] - P["lung_isf0"]) / 1000.0 + (s["gut_w"] - s["gut_w0"]) / 1000.0)
        tp = self.tp_plasma()
        return {
            "serum_na_mmol": na,
            "serum_k_mmol": self.conc("k_ecf"),
            "serum_cl_mmol": self.conc("cl_ecf"),
            "serum_mg_mmol": self.conc("mg_ecf"),
            "serum_creatinine_mgdl": s["cr"] / (self.ecf() / 100.0),
            "bun_mgdl": bun_mmol * 2.8,
            "plasma_osm_mosm": 2.0 * na + glu + bun_mmol,
            "gfr_mlmin": gfr,
            "rpf_mlmin": rpf,
            "filtration_fraction": gfr / rpf if rpf and rpf > 0 else float("nan"),
            "urine_output_mlh": L.get("uflow", float("nan")) * 60.0,
            "urine_osm_mosm": L.get("uosm", float("nan")),
            "urine_output_ml_cumulative": s["uo_cum"],
            "urine_osmoles_cumulative": s.get("uosmol_cum", 0.0),
            "urine_na_mmol_cumulative": s["una_cum"],
            "urine_k_mmol_cumulative": s["uk_cum"],
            "urine_cl_mmol_cumulative": s["ucl_cum"],
            "urine_glucose_g_day": L.get("u_glu", 0.0) * 0.18 * 1440.0,
            "urine_glucose_g_cumulative": s["uglu_cum_g"],
            "fena_pct": 100.0 * L.get("u_na", 0.0) / L["f_na"] if L.get("f_na") else float("nan"),
            "feurea_pct": 100.0 * L.get("fe_urea", float("nan")),
            "renin_activity": s["pra"],
            "angiotensin2_pgml": s["ang2"],
            "aldosterone_ngdl": s["aldo"],
            "adh_pgml": s["adh"],
            "anp_pgml": s["anp"],
            "bnp_pgml": s["bnp"],
            "ntprobnp_pgml": s["ntbnp"],
            "plasma_volume_ml": s["v_plasma"],
            "interstitial_volume_ml": s["v_isf"],
            "icf_volume_ml": s["v_icf"],
            "tbw_ml": self.tbw(),
            "evlw_ml_kg": (s["lung_isf"] + s["lung_alv"] + P["evlw_other0"]) / s["weight0"],
            "alveolar_flood_ml": s["lung_alv"],
            "body_weight_kg": weight,
            "plasma_oncotic_mmhg": landis_pappenheimer(tp),
            "total_protein_gdl": tp,
            "serum_albumin_gdl": tp * P["alb_frac"],
            "hct_pct": 100.0 * hct,
            "hb_gdl": 100.0 * hct / 3.0,
            "renal_autoreg_mult": s["m_rren"],
            "lymph_flow_mlh": s["lymph"] * 60.0,
        }

    # ------------------------------------------------------------------ events
    def bleed(self, pt, ml: float) -> None:
        """Remove whole blood (plasma and red cells at the current haematocrit)."""
        s = self.s
        hct = s["v_rbc"] / (s["v_rbc"] + s["v_plasma"])
        dpl = ml * (1.0 - hct)
        frac_ecf = dpl / self.ecf()
        for key, led in (("na_ecf", "na_out"), ("cl_ecf", "cl_out"), ("k_ecf", "k_out")):
            amt = s[key] * frac_ecf
            s[key] -= amt
            s[led] += amt
        s["mg_ecf"] -= s["mg_ecf"] * frac_ecf
        s["prot_p"] -= s["prot_p"] * dpl / s["v_plasma"]
        s["v_rbc"] -= ml * hct
        s["v_plasma"] -= dpl
        s["w_out"] += dpl
        pt.add_blood_volume(s["v_plasma"] + s["v_rbc"] - pt.blood_volume())

    def transfuse(self, pt, ml: float, hct: float = 0.6) -> None:
        """Packed red cells (hct ~0.55-0.65) or whole blood."""
        s = self.s
        s["v_rbc"] += ml * hct
        pl = ml * (1.0 - hct)
        s["v_plasma"] += pl
        s["prot_p"] += pl * 0.06            # ~6 g/dL protein in the plasma fraction
        s["na_ecf"] += pl * 0.140
        s["cl_ecf"] += pl * 0.104
        s["w_in"] += pl
        s["na_in"] += pl * 0.140
        s["cl_in"] += pl * 0.104
        pt.add_blood_volume(s["v_plasma"] + s["v_rbc"] - pt.blood_volume())
