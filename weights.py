"""Download pinned model files to a local tree, or validate them offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request

MODELS = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))


def check(path, expected):
    if path.stat().st_size != expected["size"]:
        raise ValueError(f"Wrong size: {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected["sha256"]:
        raise ValueError(f"Wrong SHA256: {path}")


def fetch(root, model, offline):
    directory = root / "weights" / model["id"]
    for name, info in model["files"].items():
        target = directory / name
        if not target.is_file() and not offline:
            directory.mkdir(parents=True, exist_ok=True)
            url = f'https://huggingface.co/{model["id"]}/resolve/{model["revision"]}/{name}'
            temp = target.with_name(name + ".part")
            print("Downloading", url, flush=True)
            with urllib.request.urlopen(url, timeout=180) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024**2)
            check(temp, info)
            temp.rename(target)
        else:
            check(target, info)
        print("SHA256 OK", target, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=os.getenv("SPATIAL_VISION_ROOT", Path.home() / "spatial-vision"))
    cli.add_argument("--models", nargs="+", choices=MODELS, default=["ml", "dl"])
    cli.add_argument("--check", action="store_true", help="Never access network")
    args = cli.parse_args()
    for key in args.models:
        fetch(args.root, MODELS[key], args.check)
