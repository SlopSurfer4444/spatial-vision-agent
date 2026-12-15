"""One bounded Blender shape-key correction. Reference regions use top-left pixels."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np


def edge(gray, view):
    """First signed edge, looking from the paint into a dark region."""
    x0, y0, x1, y1 = view["rect"]
    if not (0 <= x0 < x1 <= gray.shape[1] and 0 <= y0 < y1 <= gray.shape[0]):
        raise ValueError("Invalid reference rectangle")
    a = gray[y0:y1, x0:x1]
    direction = view["from"]
    if direction not in ("left", "right", "top", "bottom"):
        raise ValueError("Invalid scan direction")
    if direction in ("top", "bottom"):
        a = a.T
    if direction in ("bottom", "right"):
        a = a[:, ::-1]
    if a.shape[1] < 7 or a.shape[0] < 3:
        raise ValueError("Region too small")
    drop = a[:, :-2] - a[:, 2:]
    peaks = ((drop[:, 1:-1] >= drop[:, :-2]) & (drop[:, 1:-1] > drop[:, 2:])
             & (drop[:, 1:-1] >= view.get("contrast", .07)))
    return np.where(peaks.any(axis=1), peaks.argmax(axis=1) + 2, np.nan)


def error(reference, candidate, view):
    valid = np.isfinite(reference)
    if valid.mean() < .9:
        raise ValueError("Weak reference edge. Review scan direction, region and contrast.")
    # Keep a fixed support. Never reward a candidate for losing a difficult line.
    missing = ~np.isfinite(candidate[valid])
    if missing.mean() > .1:
        return None
    rect = view["rect"]
    j = 0 if view["from"] in ("left", "right") else 1
    delta = abs(candidate[valid] - reference[valid])
    return float(np.mean(np.where(missing, rect[j+2] - rect[j], delta)))


def optimize(evaluate, start, low, high, step, rounds, tolerance, gain):
    """Two-sided coordinate search. The first view drives the fit, all others veto."""
    if not (low <= start <= high and low < high and 0 < step <= high-low
            and 1 <= rounds <= 30 and tolerance >= 0 and gain > 0):
        raise ValueError("Invalid limits or starting value")
    history = []

    def sample(x):
        scores = list(evaluate(x, len(history)))
        if len(scores) < 2:
            raise ValueError("Need a driver view and at least one control")
        history.append(dict(value=x, errors_px=scores, accepted=False))
        return history[-1]

    best = sample(start)
    if any(v is None or not math.isfinite(v) for v in best["errors_px"]):
        raise ValueError("Baseline must have a visible edge in every view")
    best["accepted"] = True
    baseline = best["errors_px"]
    seen = {round(start, 9)}
    for _ in range(rounds):
        center = best["value"]
        choices = []
        for x in (max(low, center-step), min(high, center+step)):
            if round(x, 9) in seen:
                continue
            seen.add(round(x, 9))
            trial = sample(x)
            cur, prev = trial["errors_px"], best["errors_px"]
            if len(cur) != len(prev):
                raise ValueError("Changed view set")
            if any(v is None or not math.isfinite(v) for v in cur):
                trial["reason"] = "missing"
            elif any(v > min(v0, v1)+tolerance for v, v0, v1 in zip(cur[1:], baseline[1:], prev[1:])):
                trial["reason"] = "control"
            elif cur[0] > prev[0]-gain:
                trial["reason"] = "gain"
            else:
                choices.append(trial)
        if choices:
            best = min(choices, key=lambda a: (a["errors_px"][0], sum(a["errors_px"][1:])))
            best["accepted"] = True
        else:
            step /= 2
        if best["errors_px"][0] == 0:
            break
    return best, history


def demo(out):
    import bpy
    if bpy.data.filepath:
        raise ValueError("Use --factory-startup for the synthetic demo")
    scene = bpy.data.scenes.new("Seam fit")
    bpy.context.window.scene = scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.resolution_x, scene.render.resolution_y = 320, 144
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    mesh = bpy.data.meshes.new("Panels")
    xs = [-.30, -.028, -.020, .30]
    mesh.from_pydata([(x, y, 0) for x in xs for y in (-.15, .15)], [],
                     [(i, i+2, i+3, i+1) for i in (0, 2, 4)])
    obj = bpy.data.objects.new("Panels", mesh)
    scene.collection.objects.link(obj)
    for gray in (.65, .006):
        mat = bpy.data.materials.new(str(gray))
        mat.use_nodes = True
        nt = mat.node_tree
        lamp = nt.nodes.new("ShaderNodeEmission")
        lamp.inputs[0].default_value = (gray, gray, gray, 1)
        nt.links.new(lamp.outputs[0], next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL').inputs[0])
        mesh.materials.append(mat)
    mesh.polygons[1].material_index = 1
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="Offset")
    for i in range(2, 6):
        key.data[i].co.x += .048
    key.value = .625
    views = []
    for i, x in enumerate([0., .7]):
        data = bpy.data.cameras.new(f"Camera {i}")
        data.type, data.ortho_scale = "ORTHO", .32
        cam = bpy.data.objects.new(f"Inspect {i}", data)
        scene.collection.objects.link(cam)
        cam.location = (x, 0, 1)
        cam.rotation_euler = (0., math.atan(x), 0.)
        path = out / f"ref-{i}.png"
        render(scene, cam, path)
        views.append(dict(camera=cam.name, reference=path.name, rect=[110, 30, 210, 115], **{"from": "left"}))
    key.value = 0
    config = dict(object=obj.name, key=key.name, step=.5, rounds=6, views=views)
    (out/"example.json").write_text(json.dumps(config, indent=2))
    return config


def render(scene, camera, path):
    import bpy
    scene.camera = camera
    scene.render.filepath = str(path)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.use_file_extension = True
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True, scene=scene.name)


def load(path):
    import bpy
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = image.size
        rgba = np.empty(h*w*4, np.float32)
        image.pixels.foreach_get(rgba)
        return rgba.reshape(h, w, 4)[::-1, :, :3] @ np.array([.2126, .7152, .0722])
    finally:
        bpy.data.images.remove(image)


def main(argv):
    import bpy
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--config", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = demo(out) if a.demo else json.loads(a.config.read_text(encoding="utf-8-sig"))
    folder = out if a.demo else a.config.resolve().parent
    s = bpy.context.scene
    if s.render.use_border or s.render.use_multiview:
        raise ValueError("Use full single-view renders")
    views = cfg["views"]
    if len(set(v["camera"] for v in views)) < 2:
        raise ValueError("Two distinct cameras required")
    key = s.objects[cfg["object"]].data.shape_keys.key_blocks[cfg["key"]]
    if key.mute or key == key.id_data.reference_key or not key.id_data.use_relative:
        raise ValueError("Use an active, relative, non-Basis shape key")
    refs = [load(folder/v["reference"]) for v in views]
    traces = [edge(im, v) for im, v in zip(refs, views)]
    start = key.value
    original = s.camera, s.render.filepath, s.render.image_settings.file_format, s.render.image_settings.color_mode, s.render.use_file_extension

    def evaluate(x, index):
        key.value = x
        scores = []
        for k, view in enumerate(views):
            path = out / f"{index}-{k}.png"
            render(s, s.objects[view["camera"]], path)
            if abs(key.value-x) > 1e-5:
                raise ValueError("Shape key overridden by animation, driver or limits")
            image = load(path)
            if image.shape != refs[k].shape:
                raise ValueError("Reference and render resolution differ")
            scores.append(error(traces[k], edge(image, view), view))
        return scores

    try:
        low, high = cfg.get("bounds", [0., 1.])
        if low < key.slider_min or high > key.slider_max:
            raise ValueError("Outside key slider limits")
        best, history = optimize(evaluate, start, low, high, cfg["step"], cfg.get("rounds", 6),
                                 cfg.get("tolerance_px", 0), cfg.get("min_gain_px", .1))
        verified = evaluate(best["value"], "best")
        if any(v is None or abs(v-w) > .05 for v, w in zip(verified, best["errors_px"])):
            raise ValueError("Winner was not reproducible. Check render noise and drivers.")
        if a.demo:
            assert abs(best["value"]-.625) < .001 and all(v < .1 for v in verified)
        report = dict(config=cfg, best=best, verified_px=verified, trials=history)
        (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print("BEST", best, flush=True)
    finally:
        key.value = start
        s.camera, s.render.filepath, s.render.image_settings.file_format, s.render.image_settings.color_mode, s.render.use_file_extension = original
    key.value = best["value"]
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(out/"best.blend"), copy=True, relative_remap=True)
    key.value = start


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--")+1:])
