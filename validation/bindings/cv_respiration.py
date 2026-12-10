"""Bindings for the right-ventricle and breathing targets (validation/targets/cv_respiration.yaml).

RV volumes are read from the settled full patient, like the LV CMR targets (cardiovascular.rest).

Breathing effects come from cv.respiration: quiet spontaneous breathing for 240 s on the reference
circulation. Each beat is placed at its phase in the breath (validation/experiments/cv.py, resp_variation),
and each binding uses its paper's own comparison: which breath-phase windows are compared, and against
which reference the change is expressed.
"""
from __future__ import annotations

from ..experiments.cv import resp_change
from ..registry import bind
from .cardiovascular import _SIZE, not_modelled, rest

RESP = "cv.respiration"


def resp(ctx) -> dict:
    return ctx.get(RESP)


# ------------------------------------------------------------------ right ventricle at rest (Petersen 2017)
for _tid, _key in {"cv.cmr.rvedv_male": "rvedv_ml", "cv.cmr.rvesv_male": "rvesv_ml",
                   "cv.cmr.rvef_male": "rvef_pct"}.items():
    bind(_tid, note=f"settled full patient: {_key}")(lambda ctx, t, _k=_key: rest(ctx)[_k])


@bind("cv.cmr.rvsv_male", note="settled full patient: RV end-diastolic minus end-systolic volume")
def _(ctx, t):
    o = rest(ctx)
    return o["rvedv_ml"] - o["rvesv_ml"]


@bind("cv.cmr.rv_lv_edv_ratio_male", note="settled full patient: RV / LV end-diastolic volume")
def _(ctx, t):
    o = rest(ctx)
    return o["rvedv_ml"] / o["lvedv_ml"]


for _tid in ("cv.cmr.rvedv_female", "cv.cmr.rvesv_female", "cv.cmr.rvsv_female", "cv.cmr.rvef_female"):
    bind(_tid)(not_modelled(_SIZE))


# ------------------------------------------------------------------ ventricular volumes over the breath (Claessen 2014)
# Beat at peak inspiration vs beat at peak expiration (end_insp / end_exp windows, beats placed at their
# end-diastole), each change relative to the mean of the two values, as the paper's statistics define it.
_CLAESSEN = "end-inspiration vs end-expiration beats (end-diastole phase), relative to the mean of the two"
for _tid, _q, _a, _b in (("cv.resp.rvedv_insp_change_pct", "rv_edv", "end_insp", "end_exp"),
                         ("cv.resp.rvsv_insp_change_pct", "rv_sv", "end_insp", "end_exp"),
                         ("cv.resp.lvedv_exp_change_pct", "lv_edv", "end_exp", "end_insp"),
                         ("cv.resp.lvsv_exp_change_pct", "lv_sv", "end_exp", "end_insp")):
    bind(_tid, note=f"{_q}: {_CLAESSEN}")(
        lambda ctx, t, _q=_q, _a=_a, _b=_b: resp_change(resp(ctx), _q, _a, _b, relative_to="mean"))


# ------------------------------------------------------------------ pulmonary-artery and caval flow (Weiss 2024, Appleton 1987)
@bind("cv.resp.mpa_flow_insp_change_pct",
      note="net pulmonary-artery flow per beat, whole inspiration vs end-expiration, relative to end-expiration")
def _(ctx, t):
    return resp_change(resp(ctx), "mpa_net", "insp", "end_exp")


@bind("cv.resp.ivc_flow_endinsp_change_pct",
      note="IVC flow entering the thorax above the hepatic veins (mean per beat), end-inspiration vs "
           "end-expiration, relative to end-expiration")
def _(ctx, t):
    return resp_change(resp(ctx), "ivc", "end_insp", "end_exp")


@bind("cv.resp.svc_vti_insp_exp_ratio",
      note="SVC forward volume per beat (velocity integral x a constant area), inspiration / expiration means")
def _(ctx, t):
    w = resp(ctx)["svc_fwd"]["win"]
    return w["insp"] / w["exp"]


@bind("cv.resp.thoracic_ivc_expiratory_dominance",
      note="IVC flow entering the thorax: expiratory mean above the inspiratory mean. Only the expiratory "
           "dominance is scored: the source's 'flow falls to zero between phases' conflicts with the "
           "-17% end-inspiratory fall in Weiss 2024 (cv.resp.ivc_flow_endinsp_change_pct)")
def _(ctx, t):
    o = resp(ctx)["ivc"]
    w = o["win"]
    return w["exp"] > w["insp"], (f"IVC mean flow expiration {w['exp']:.1f} vs inspiration {w['insp']:.1f} mL/s; "
                                  f"swing {o['pp_pct']:.0f}% of the mean, maximum at phase {o['phase_max']:.2f}")


bind("cv.resp.ivc_infrarenal_deep_insp_reversal")(not_modelled(
    "no abdominal IVC compartment: the abdominal IVC is a volume-less waterfall node, so it cannot briefly "
    "empty backwards toward the legs when the diaphragm descends, and leg venous valves are not modelled"))


# ------------------------------------------------------------------ valve inflow (Zoghbi 1990)
# First beats after the onset of inspiration vs after the onset of expiration (early_insp / early_exp windows;
# E placed at the time of its peak, VTI at mid-beat), relative to early expiration.
for _tid, _q in (("cv.resp.tricuspid_e_insp_change_pct", "tv_e"), ("cv.resp.tricuspid_vti_insp_change_pct", "tv_vti"),
                 ("cv.resp.mitral_e_insp_change_pct", "mv_e"), ("cv.resp.mitral_vti_insp_change_pct", "mv_vti")):
    bind(_tid, note=f"{_q}: early inspiration vs early expiration, relative to early expiration")(
        lambda ctx, t, _q=_q: resp_change(resp(ctx), _q, "early_insp", "early_exp"))
