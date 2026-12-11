"""Sweep parameter overrides on the reference patient and report breathing variation (resp_variation)."""
import sys
from validation.experiments.cv import reference_sim, resp_variation

print(f"{'config':34s} pulsus | RV SV pp/phase/insp% | LV SV pp/phase/insp% | TV E pp/phase/insp% | MV E pp/phase/insp% | SVC insp% IVC insp% | RAP")
for arg in sys.argv[1:]:
    lab, _, kv = arg.partition(":")
    over = {k: float(v) for k, v in (p.split("=") for p in kv.split(",") if p)}
    s = reference_sim(1)
    for k, v in over.items():
        if k == "amp":
            s.set_param("pit_amp", v)
        elif k.endswith("_x"):
            s.set_param(k[:-2], s.get_param(k[:-2]) * v)
        else:
            s.set_param(k, v)
    s.settle(60.0)
    o = resp_variation(s, 120.0)
    f = lambda d: f"{d['pp_pct']:4.1f} {d['phase_max']:.2f} {d['insp_change_pct']:+5.1f}"  # noqa: E731
    rap = s.run(10.0)
    import numpy as np
    from validation.experiments.cv import observables
    print(f"{lab:34s} {o['pulsus_paradoxus_mmhg']:5.1f} | {f(o['rv_sv'])} | {f(o['lv_sv'])} | {f(o['tv_e'])} | {f(o['mv_e'])} | "
          f"{o['svc']['insp_change_pct']:+5.1f} {o['ivc']['insp_change_pct']:+5.1f} | {observables(rap)['rap_mean_mmhg']:.1f}", flush=True)
