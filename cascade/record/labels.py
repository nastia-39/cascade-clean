"""What the settings of a run say at a glance: its scene and its method, as the dashboard and
the store's sorting show them.

The settings are those of ``fit.py``, under the names of its flags, with ``defaults``: the
default of every flag when the run was made.
"""

from __future__ import annotations

from typing import Any

__all__ = ["METHOD_KEYS", "SCENE_KEYS", "method_label", "scene_label", "varying"]

SCENE_KEYS = ("ks", "d", "n", "observation", "sigma", "amount", "affine", "equal_weights", "seed")
"""The settings that fix the truth and the data: two runs with the same values saw the same
scene."""
METHOD_KEYS: dict[str, str] = {
    "atoms": "Q",
    "levels": "levels",
    "no_scales": "no scales",
    "paths": "S",
    "width": "W",
    "sweeps": "levels apart, sweeps",
    "drawn": "paths drawn",
    "current": "one level fitted at a temperature",
    "budget": "levels held to their budget",
    "open": "two levels open, told by the point",
    "apart": "a level is apart beyond this part of t",
    "exact": "truth with exact budgets",
    "fan": "prefixes, each with all of the last level",
    "all_paths": "all paths",
    "prior": "γ",
    "dirichlet": "α",
    "caution": "c",
    "noise": "ε",
    "blocks": "blocks",
    "held": "metric of the data held",
    "held_out": "held-out data",
    "bare": "data not noised",
    "links": "links",
    "branch": "begun by hand from",
    "branches": "branches a fit",
    "rising": "stopped after rises of held-out −log p",
    "merge": "merge within",
    "stiff": "κ",
    "time": "τ",
    "steps": "steps",
    "settle": "settle",
    "rest": "rest",
    "least": "least",
    "most": "most",
    "hot": "hot",
    "step": "step",
    "stop": "stop",
    "patience": "patience",
    "noised": "noised",
    "sigma_unknown": "σ unknown",
    "walk_seed": "walk seed",
    "every": "every",
}
"""The settings of the fit, each with the short name its value is shown under."""
UNSHOWN = {"defaults", "L", "scales", "eval_n", "temperature"}
"""What a run records beside its flags: never a column of a comparison."""


def _num(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def scene_label(params: dict[str, Any]) -> str:
    """``L3·k4·d50·N2000·σ0.05·seed 0``: the truth and the data; empty for settings that
    are not a run's."""
    if not isinstance(params.get("n"), int):
        return ""
    ks = [int(k) for k in params.get("ks", [])]
    law = str(params.get("observation", "gaussian"))
    parts = [
        f"L{len(ks)}",
        "k" + (str(ks[0]) if len(set(ks)) == 1 else "x".join(map(str, ks))),
        f"d{params.get('d')}",
        f"N{params['n']}",
        f"σ{_num(params.get('sigma'))}"
        if law == "gaussian"
        else f"{law} a{_num(params.get('amount'))}",
    ]
    if params.get("affine"):
        parts.append("affine")
    if params.get("equal_weights"):
        parts.append("equal weights")
    parts.append(f"seed {params.get('seed', 0)}")
    return "·".join(parts)


def method_label(params: dict[str, Any]) -> str:
    """``Q8 · κ 0.5 · noised``: the atoms of a level of the fit, then the settings of the fit
    that differ from the defaults the run had; empty for settings that are not a run's."""
    if not isinstance(params.get("n"), int):
        return ""
    defaults: dict[str, Any] = params.get("defaults") or {}
    parts = [f"Q{params.get('atoms')}"]
    for key, short in METHOD_KEYS.items():
        value = params.get(key)
        if key == "atoms" or key not in params or _num(value) == _num(defaults.get(key)):
            continue
        parts.append(short if value is True else f"{short} {_num(value)}")
    return " · ".join(parts)


def varying(params: list[dict[str, Any]]) -> list[str]:
    """The settings whose values differ between these runs: the scene's first, then the
    fit's, then the rest by name.  The columns a comparison needs."""
    keys = {key for one in params for key in one} - UNSHOWN
    differ = [key for key in keys if len({_num(one.get(key)) for one in params}) > 1]
    order = {key: place for place, key in enumerate((*SCENE_KEYS, *METHOD_KEYS))}
    return sorted(differ, key=lambda key: (order.get(key, len(order)), key))
