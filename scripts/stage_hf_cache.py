"""Copy a run's models to the compute node's local disk before the notebook starts.

See docs/compute.md §2. The notebook reloads each model from the Hugging Face cache at every
(round, agent) step. On the cluster the cache lives on the shared NFS home, so a run with R rounds
reads each model R times over the network. This script builds a cache on the node's local disk
($TMPDIR, erased at the end of the job):

- for each model of the run's preset, the files of the snapshot that `refs/main` points to are
  copied as plain files (symlinks to the shared blob store resolved), with the same `refs/main`: the
  notebook loads the same snapshot and its configuration hash is unchanged;
- every other entry of the source cache (datasets, other models) is symlinked, not copied.

Usage (from scripts/run_notebook.sbatch):
    python scripts/stage_hf_cache.py --src "$HF_HOME" --dst "$TMPDIR/hf_home" -- <papermill options>

It prints one line on stdout: the HF_HOME to use. If staging is not possible (mock mode, not enough
space, copy error) it prints the source HF_HOME, so the job falls back to the shared cache.
Messages go to stderr.
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
import time
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "debate_phase1_cluster.ipynb"
SPACE_MARGIN = 1.10  # free space required: 110 % of the bytes to copy


def log(msg: str) -> None:
    print(f"[stage] {msg}", file=sys.stderr, flush=True)


def notebook_literals(path: Path, names: set[str]) -> dict[str, object]:
    """Values of module-level assignments `NAME = <literal>` in the notebook's code cells."""
    found: dict[str, object] = {}
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
                continue
            if isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in names and name not in found:
                    try:
                        found[name] = ast.literal_eval(node.value)
                    except ValueError:
                        pass
    return found


def papermill_params(args: list[str]) -> dict[str, str]:
    """Parameters given as `-p NAME VALUE` (also `--parameters`, `-r`, `--parameters_raw`)."""
    out: dict[str, str] = {}
    k = 0
    while k < len(args):
        if args[k] in ("-p", "--parameters", "-r", "--parameters_raw") and k + 2 < len(args):
            out[args[k + 1]] = args[k + 2].strip("'\"")
            k += 3
        else:
            k += 1
    return out


def snapshot_files(repo: Path) -> tuple[str, list[Path]]:
    """Snapshot id that `refs/main` points to and its files (symlinks resolved by `is_file`)."""
    sha = (repo / "refs" / "main").read_text().strip()
    snap = repo / "snapshots" / sha
    if not snap.is_dir():
        raise RuntimeError(f"{repo.name}: snapshot {sha} missing")
    return sha, sorted(f for f in snap.rglob("*") if f.is_file())


def stage(src: Path, dst: Path, models: list[str]) -> Path:
    """Copy the files of each model's current snapshot as plain files (the blobs they link to may
    live anywhere on the shared cache), then symlink every other entry of the source cache."""
    src_hub, dst_hub = src / "hub", dst / "hub"
    repos = [src_hub / f"models--{m.replace('/', '--')}" for m in models]
    missing = [r.name for r in repos if not (r / "refs" / "main").exists()]
    if missing:
        raise RuntimeError(f"not in the source cache: {missing}")
    plan = {r: snapshot_files(r) for r in repos}
    need = sum(f.stat().st_size for _, files in plan.values() for f in files)
    dst_hub.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dst_hub).free
    log(f"{len(repos)} models, {need / 1e9:.1f} GB to copy, {free / 1e9:.1f} GB free on {dst_hub}")
    if free < need * SPACE_MARGIN:
        raise RuntimeError(
            f"not enough local space ({free / 1e9:.1f} GB free, "
            f"{need * SPACE_MARGIN / 1e9:.1f} GB needed)"
        )
    t0 = time.time()
    copied = 0
    for repo, (sha, files) in plan.items():
        out = dst_hub / repo.name
        (out / "refs").mkdir(parents=True)
        (out / "refs" / "main").write_text(sha)
        snap = repo / "snapshots" / sha
        for f in files:
            target = out / "snapshots" / sha / f.relative_to(snap)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)  # follows symlinks; no permission metadata (NFS ACLs)
            if target.stat().st_size != f.stat().st_size:
                raise RuntimeError(f"size mismatch after copying {f}")
            copied += target.stat().st_size
    if copied != need:
        raise RuntimeError(f"copied {copied} bytes, expected {need}")
    for entry in src_hub.iterdir():  # datasets and every other repository stay on the shared cache
        target = dst_hub / entry.name
        if not target.exists():
            target.symlink_to(entry)
    for entry in src.iterdir():  # other top-level folders of HF_HOME (e.g. xet)
        target = dst / entry.name
        if not target.exists():
            target.symlink_to(entry)
    log(f"copied {copied / 1e9:.1f} GB in {time.time() - t0:.0f} s")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True, help="source HF_HOME (shared cache)")
    ap.add_argument(
        "--dst", type=Path, required=True, help="new HF_HOME on local disk (must not exist)"
    )
    ap.add_argument(
        "papermill_args", nargs=argparse.REMAINDER, help="the run's papermill options, after --"
    )
    a = ap.parse_args()
    pm = a.papermill_args[1:] if a.papermill_args[:1] == ["--"] else a.papermill_args
    src = a.src.resolve()
    try:
        defaults = notebook_literals(NOTEBOOK, {"MODE", "PRESET", "PRESETS"})
        params = papermill_params(pm)
        mode = params.get("MODE", defaults.get("MODE"))
        preset = params.get("PRESET", defaults.get("PRESET"))
        if mode != "hf":
            raise RuntimeError(f"MODE {mode!r}: no model to stage")
        presets = defaults.get("PRESETS")
        if not isinstance(presets, dict) or preset not in presets:
            raise RuntimeError(f"preset {preset!r} not found in the notebook")
        if a.dst.exists():
            raise RuntimeError(f"{a.dst} already exists")
        print(stage(src, a.dst, list(presets[preset])))
    except Exception as e:  # any failure: fall back to the shared cache; the run is unaffected
        log(f"staging skipped: {e}; using {src}")
        if a.dst.exists():
            shutil.rmtree(a.dst, ignore_errors=True)
        print(src)


if __name__ == "__main__":
    main()
