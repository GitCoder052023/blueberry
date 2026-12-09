# Realism loop status

Machine-readable history lives in `validation/report/history.csv`; the latest full
report is `validation/report/scorecard.md` (regenerate with
`uv run python -m validation.scorecard`).

## Current round
- Round: 0 (framework built, no committed targets yet)
- Committed targets: 0 · drafts awaiting verification: see `validation/targets_draft/`
- Worst targets: n/a

## How a round works
1. `uv run python -m validation.scorecard` (add `--drafts` to preview unverified targets).
2. Pick the failing target with the largest importance x error.
3. Find the mechanism that causes the miss; fix the mechanism (never the target).
4. Re-run the full scorecard and `uv run pytest`; nothing else may get worse.
5. Commit with the score change in the message; update this file.

## Open mechanism gaps (from smoke scenarios, 2026-12-10)
- Pulsus paradoxus in tamponade stays ~2-3 mmHg (clinical: >10). Septum (Smith 2004) is now in
  but is stiff, so it adds little. A stiffer pericardium doesn't help either. The likely limiter:
  inspiration barely augments venous return (RVEDV swings ~3 mL/breath at rest; real
  tricuspid inflow rises ~15-60%). Candidates: great-vein compliance and venous resistance,
  pleural swing depth (dyspnoeic patients breathe deeper), the abdominal venous pump (k_abd,
  built but off until cited), and capillaries exposed to alveolar rather than pleural pressure.
  Calibrate against the cited tamponade and respiratory-variation targets when they arrive.
- Baroreflex heart-rate response to hypovolaemia looks weak (30% bleed: HR +7 bpm only).
- No cardiopulmonary (low-pressure) reflex.
- AF ventricular rate ~82 bpm with defaults (untreated AF is usually faster); no autonomic modulation of AV node.
- No gravity/tilt or LBNP; no transcapillary refill; no renal/fluid layer yet.
