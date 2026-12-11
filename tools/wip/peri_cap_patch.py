"""Patch: an effusion can only grow while pericardial pressure is below aortic pressure (no fluid source pushes
harder than the arterial system), so a huge effusion target ends in circulatory collapse instead of a numerical blow-up."""
ROOT = "/Users/hamdan/blueberry/"
f = ROOT + "physio/cv_core.py"
s = open(f).read()
old = '''        # effusion volume moves toward its target no faster than peri_rate (mL/s)
        dve = p[P_PERI_VEFF] - y[S_V_EFF]
        mx = p[P_PERI_RATE] * dt
        if dve > mx:
            dve = mx
        elif dve < -mx:
            dve = -mx
'''
new = '''        # effusion volume moves toward its target no faster than peri_rate (mL/s); it can only grow while the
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
'''
assert s.count(old) == 1
s = s.replace(old, new)
open(f, "w").write(s)
print("patched")
