"""Bindings for the right-ventricle and breathing targets (validation/targets/cv_respiration.yaml).

RV volumes are read from the settled full patient, like the LV CMR targets (cardiovascular.rest).

Breathing effects come from cv.respiration: quiet spontaneous breathing for 240 s on the reference
circulation. Each beat is placed at its phase in the breath (validation/experiments/cv.py, resp_variation).
Each target uses its own paper's comparison, as set out in resp_target_metrics: which breath-phase
windows are compared, and against which reference the change is expressed.
"""
from __future__ import annotations

from ..experiments.cv import resp_target_metrics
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


# ------------------------------------------------------------------ respiratory variation (one comparison per paper)
_NOTES = {
    "rvedv_insp_change_pct": "Claessen: end-inspiration vs end-expiration beats, relative to their mean",
    "rvsv_insp_change_pct": "Claessen: end-inspiration vs end-expiration beats, relative to their mean",
    "lvedv_exp_change_pct": "Claessen: end-expiration vs end-inspiration beats, relative to their mean",
    "lvsv_exp_change_pct": "Claessen: end-expiration vs end-inspiration beats, relative to their mean",
    "mpa_flow_insp_change_pct": "Weiss: net pulmonary-artery flow per beat, inspiration vs end-expiration",
    "ivc_flow_endinsp_change_pct": "Weiss: IVC flow above the hepatic veins, end-inspiration vs end-expiration",
    "svc_vti_insp_exp_ratio": "Appleton: SVC forward volume per beat, inspiration / expiration",
    "tricuspid_e_insp_change_pct": "Zoghbi: tricuspid E, early inspiration vs early expiration",
    "tricuspid_vti_insp_change_pct": "Zoghbi: tricuspid inflow volume per beat, early inspiration vs early expiration",
    "mitral_e_insp_change_pct": "Zoghbi: mitral E, early inspiration vs early expiration",
    "mitral_vti_insp_change_pct": "Zoghbi: mitral inflow volume per beat, early inspiration vs early expiration",
}
for _key, _note in _NOTES.items():
    bind(f"cv.resp.{_key}", note=_note)(lambda ctx, t, _k=_key: resp_target_metrics(resp(ctx))[_k])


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
