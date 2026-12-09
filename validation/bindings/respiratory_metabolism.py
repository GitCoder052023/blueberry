"""Bindings for respiratory / metabolism targets (validation/targets/respiratory_metabolism.yaml).

Only haemoglobin is modelled so far (by the fluid layer, from red-cell and plasma volume). The
respiratory, acid-base, O2-transport, lactate, glucose-insulin and temperature targets stay
unbound until those layers exist.
"""
from __future__ import annotations

from ..registry import bind


@bind("metabolism.blood.hb_male", note="reference man (hct 0.43) after settling")
def _(ctx, t):
    return ctx.get("fluid.rest")["hb_gdl"]


@bind("metabolism.blood.hb_female", note="reference woman (hct 0.40) after settling")
def _(ctx, t):
    return ctx.get("fluid.rest", sex="F")["hb_gdl"]
