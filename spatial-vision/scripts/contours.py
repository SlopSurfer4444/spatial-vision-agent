"""Compare projected silhouettes with fixed, named edges in registered photos."""
import argparse
import json
from math import isfinite
from pathlib import Path

import cv2 as cv
import numpy as np


def read_image(root, name, mask=False):
    if not isinstance(name, str) or not name:
        raise ValueError("Expected an image path")
    data = np.fromfile(root / name, dtype=np.uint8)
    image = cv.imdecode(data, cv.IMREAD_UNCHANGED if mask else cv.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode {name}")
    if not mask:
        return image
    if image.dtype != np.uint8 or (image.ndim == 3 and
            (image.shape[2] != 3 or not np.all(image == image[:, :, :1]))):
        raise ValueError(f"{name}: use an 8-bit grayscale silhouette without alpha")
    return (image if image.ndim == 2 else image[:, :, 0]) > 127


def target(photo, guide, snap):
    if not isinstance(guide, list) or len(guide) != 2 or guide[0] not in ("T", "B", "L", "R"):
        raise ValueError("Expected [side, points] with side T, B, L or R")
    side, points = guide
    rows = photo.transpose(1, 0, 2) if side in ("T", "B") else photo
    p = np.asarray(points)
    if (p.ndim != 2 or p.shape[1] != 2 or not len(p) or p.dtype.kind not in "iuf"
            or not np.isfinite(p).all()):
        raise ValueError("Expected finite [scanline, edge] pairs")
    x, y = p.astype(float).T
    if (np.any(x != np.floor(x)) or np.any(np.diff(x) <= 0) or x[0] < 0
            or x[-1] >= len(rows) or y.min() < -0.5 or y.max() > rows.shape[1] - 0.5):
        raise ValueError("Use increasing integer scanlines and in-frame edge coordinates")
    scan = np.arange(int(x[0]), int(x[-1]) + 1)
    guess = np.interp(scan, x, y)
    if not snap:
        return side, scan, guess, 0
    # Snap once on the reference only. Never chase a prediction.
    idx = np.trunc(guess).astype(int)[:, None] + np.arange(-5, 6)
    valid = (idx >= 0) & (idx + 1 < rows.shape[1])
    i = idx.clip(0, rows.shape[1] - 2)
    a = rows[scan[:, None], i].astype(float)
    b = rows[scan[:, None], i + 1]
    strength = np.linalg.norm(b - a, axis=2)
    weight = np.exp(-0.5 * ((idx + 0.5 - guess[:, None]) / 3.6) ** 2)
    score = np.where(valid, strength * weight, 0)
    good = score.max(axis=1) > 12
    edge = idx[np.arange(len(scan)), score.argmax(axis=1)] + 0.5
    return side, scan, np.where(good, edge, guess), int(good.sum())


def residual(mask, target_edge):
    side, scan, ref, _ = target_edge
    rows = (mask.T if side in ("T", "B") else mask)[scan]
    if not rows.any(axis=1).all():
        missing = scan[~rows.any(axis=1)]
        raise ValueError(f"Missing foreground on {len(missing)} scanlines, first {missing[0]}")
    if side in ("T", "L"):
        pos = rows.argmax(axis=1) - 0.5
    else:
        pos = rows.shape[1] - 0.5 - rows[:, ::-1].argmax(axis=1)
    return pos - ref


def stats(d, base, tolerance):
    mae = float(np.mean(abs(d)))
    change = mae - float(np.mean(abs(base)))
    return dict(n=len(d), mae_px=mae, p95_px=float(np.percentile(abs(d), 95)),
                delta_px=change, worse=change > tolerance)


def compare(views, root, baseline="stock", tolerance=0.0, snap=True):
    if not isinstance(views, dict) or not views or not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Provide nonempty views and a finite nonnegative tolerance")
    report = {}
    names = None
    for view, spec in views.items():
        try:
            if not isinstance(spec, dict):
                raise ValueError("Expected a view object")
            variants, guides = spec.get("variants"), spec.get("guides")
            if not isinstance(variants, dict) or baseline not in variants or len(variants) < 2:
                raise ValueError(f"Expected {baseline!r} and alternatives")
            if names is None:
                names = set(variants)
            if set(variants) != names or not isinstance(guides, dict) or not guides:
                raise ValueError("Use the same variants in every view and supply named guides")
            if not isinstance(variants[baseline], dict):
                raise ValueError("Expected a baseline object")
            photo = read_image(root, spec.get("photo"))
            if min(photo.shape[:2]) < 2:
                raise ValueError("Reference too small")
            fixed = {k: target(photo, g, snap) for k, g in guides.items()}
            errors = {}
            for name, state in variants.items():
                if not isinstance(state, dict) or not state.get("camera") or not state.get("pose"):
                    raise ValueError(f"{name}: supply camera and pose identifiers")
                for key in ("camera", "pose"):
                    if state[key] != variants[baseline].get(key):
                        raise ValueError(f"{name}: {key} changed")
                mask = read_image(root, state.get("mask"), mask=True)
                if mask.shape != photo.shape[:2]:
                    raise ValueError(f"{name}: mask and reference grids differ")
                errors[name] = {}
                for label, edge in fixed.items():
                    try:
                        errors[name][label] = residual(mask, edge)
                    except ValueError as exc:
                        raise ValueError(f"{name}/{label}: {exc}") from exc
            base = errors[baseline]
            ref = np.concatenate(list(base.values()))
            scores = {}
            for name, edges in errors.items():
                scores[name] = stats(np.concatenate(list(edges.values())), ref, tolerance)
                scores[name]["edges"] = {
                    k: dict(**stats(d, base[k], tolerance), bias_px=float(d.mean()),
                            snapped=fixed[k][3]) for k, d in edges.items()
                }
                scores[name]["regressions"] = [k for k, r in scores[name]["edges"].items() if r["worse"]]
            report[view] = dict(size_wh=list(photo.shape[1::-1]), variants=scores)
        except (ValueError, OSError, cv.error) as exc:
            raise ValueError(f"{view}: {exc}") from exc
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with views, photo, guides and variants")
    parser.add_argument("--baseline", default="stock")
    parser.add_argument("--tolerance-px", type=float, default=0.0)
    parser.add_argument("--no-snap", action="store_true", help="Keep the exact interpolated guides")
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        report = compare(data.get("views"), args.input.parent, args.baseline,
                         args.tolerance_px, not args.no_snap)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
