"""Compare the position and size of corresponding projected details in fixed views."""
import argparse
import json
from math import hypot, isfinite
from pathlib import Path
from statistics import fmean

AXES = ("center", "width", "height")


def _box(row):
    if (not isinstance(row, list) or len(row) != 4 or
            not all(type(v) in (float, int) and isfinite(v) for v in row)):
        raise ValueError("Expected finite [left, top, right, bottom] coordinates")
    left, top, right, bottom = row
    if left >= right or top >= bottom:
        raise ValueError("Degenerate or inverted box")
    return (left + right) / 2, (top + bottom) / 2, right - left, bottom - top


def _distance(target, prediction):
    x, y, w, h = _box(target)
    i, j, a, b = _box(prediction)
    return hypot(x - i, y - j), abs(w - a), abs(h - b)


def _mean(values):
    return dict(zip(AXES, (fmean(col) for col in zip(*values))))


def compare(views, baseline="stock", tolerance=0.0):
    """Report each camera separately. No averaging across unlike pixel grids."""
    if not isinstance(views, dict) or not views:
        raise ValueError("Expected a nonempty views object")
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    variants = None
    result = {}
    for view, states in views.items():
        if not isinstance(states, dict) or baseline not in states or len(states) < 2:
            raise ValueError(f"{view}: expected baseline {baseline!r} and alternatives")
        if variants is None:
            variants = set(states)
        if set(states) != variants:
            raise ValueError(f"{view}: test the same variants in every view")
        base = states[baseline]
        ref = base.get("box_ref") if isinstance(base, dict) else None
        if not isinstance(ref, list) or not ref:
            raise ValueError(f"{view}: missing box_ref")
        errors = {}
        for variant, data in states.items():
            label = f"{view}/{variant}"
            if not isinstance(data, dict) or data.get("box_ref", ref) != ref:
                raise ValueError(f"{label}: the reference or correspondence changed")
            pred = data.get("box_pred")
            if not isinstance(pred, list) or len(pred) != len(ref):
                raise ValueError(f"{label}: expected {len(ref)} matching boxes")
            try:
                errors[variant] = [_distance(a, b) for a, b in zip(ref, pred)]
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
        original = _mean(errors[baseline])
        row = {}
        for name, distances in errors.items():
            mean = _mean(distances)
            delta = {k: mean[k] - original[k] for k in AXES}
            row[name] = {
                "mae_px": mean,
                "delta_px": delta,
                "worse": [k for k in AXES if delta[k] > tolerance],
                "better": [k for k in AXES if delta[k] < -tolerance],
                "worse_indices": {
                    k: [i for i, d in enumerate(distances)
                        if d[j] - errors[baseline][i][j] > tolerance]
                    for j, k in enumerate(AXES)
                },
            }
        result[view] = {"n": len(ref), "variants": row}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with views, variants, box_ref and box_pred")
    parser.add_argument("--baseline", default="stock")
    parser.add_argument("--tolerance-px", type=float, default=0.0,
                        help="Ignore changes at or below this magnitude when flagging differences")
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        result = compare(data.get("views"), args.baseline, args.tolerance_px)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OverflowError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
