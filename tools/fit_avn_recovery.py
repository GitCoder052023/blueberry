"""Least-squares fit of the AV-nodal recovery curve AH(r) = ah_min + alpha*exp(-r/tau), r = H1A2 >= theta,
to the verified human values in validation/params/avnode.yaml (no simulation needed):
  - Kadena 1991, single-pathway patients, drive cycle 700 ms: min A2H2 114 +/- 21, max 225 +/- 45 ms, and the
    A2H2 increment per ms of A1A2 shortening over the first / second half of the curve, 0.11 / 0.44
  - DuBrow 1975 adults: AV-nodal ERP 293 ms at drive cycle ~700 ms (sets theta = ERP - basic AH)
  - Leiria 2020: resting AH 97 +/- 34 ms in sinus rhythm (heart rate ~70, recovery r ~ RR - AH)
  - Kadena 1991: nodal ERP 297 +/- 40 ms at drive cycle 700 ms; Wenckebach pacing rate 174/min (per-patient
    SD about 16/min) in the same patients
  - strict normals (20 subjects, avnode.yaml *_strict_normals): AH 83 ms, nodal ERP 269 ms, Wenckebach rate 176.5/min
The model's Wenckebach cycle is the shortest steady 1:1 cycle, min over r >= theta of r + AH(r). A single
exponential without facilitation cannot meet the extrastimulus ERP and the incremental-pacing Wenckebach
cycle exactly together; the fit takes the compromise. Each residual is scaled by its SD (or an assumed one
where the source gives none)."""
import numpy as np
from scipy.optimize import least_squares

BCL = 0.700


def ah(r, m, a, tau):
    return m + a * np.exp(-r / tau)


def resid(z):
    m, a, tau, theta = z
    basic = ah(BCL - 0.114, m, a, tau)                  # basic-drive AH (A1H1) at BCL 700
    r_long, r_erp = BCL - 0.010 - basic, theta          # longest coupling tested ~ BCL - 10 ms
    erp_a1a2 = theta + basic                            # A1A2 at the nodal ERP
    r_mid = 0.5 * (r_long + r_erp)
    half = r_long - r_mid
    inc1 = (ah(r_mid, m, a, tau) - ah(r_long, m, a, tau)) / half
    inc2 = (ah(r_erp, m, a, tau) - ah(r_mid, m, a, tau)) / half
    rr_sinus = 60.0 / 70.0
    ah_sinus = ah(rr_sinus - 0.097, m, a, tau)
    rg = np.linspace(theta, 1.0, 2000)
    wcl = float(np.min(rg + ah(rg, m, a, tau)))
    return np.array([
        (erp_a1a2 - 0.297) / 0.040,
        (erp_a1a2 - 0.269) / 0.030,
        (ah_sinus - 0.083) / 0.020,
        (wcl - 60.0 / 174.0) / 0.032,
        (wcl - 60.0 / 176.5) / 0.035,
        (ah(r_long, m, a, tau) - 0.114) / 0.021,
        (ah(r_erp, m, a, tau) - 0.225) / 0.045,
        (inc1 - 0.11) / 0.06,
        (inc2 - 0.44) / 0.15,
        (erp_a1a2 - 0.293) / 0.030,                     # DuBrow gives SEM only; 30 ms assumed SD
        (ah_sinus - 0.097) / 0.034,
    ])


fit = least_squares(resid, x0=[0.09, 0.3, 0.12, 0.2], bounds=([0.04, 0.01, 0.02, 0.08], [0.15, 3.0, 0.5, 0.4]))
m, a, tau, theta = fit.x
print(f"ah_min {m:.4f} s, avn_alpha {a:.4f} s, avn_tau {tau:.4f} s, avn_theta {theta:.4f} s; cost {fit.cost:.3f}")
print("scaled residuals (ERP Kadena, ERP strict, AH strict, WCL Kadena, WCL strict, min A2H2, max A2H2, inc1, inc2, "
      "ERP DuBrow, AH Leiria):", np.round(fit.fun, 2))
rg = np.linspace(theta, 1.0, 2000)
print(f"Wenckebach cycle {1000 * np.min(rg + ah(rg, m, a, tau)):.0f} ms; ERP at BCL 700 "
      f"{1000 * (theta + ah(BCL - 0.114, m, a, tau)):.0f} ms")
for r in (theta, 0.25, 0.3, 0.4, 0.5, 0.6, 0.76):
    print(f"  r {r:.3f} s -> AH {1000 * ah(r, m, a, tau):6.1f} ms")
