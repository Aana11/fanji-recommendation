"""Model Pack Activation, Verification, Hot-Reload, and Atomic Rollback CLI.

Directory layout under `--state-dir` (e.g. /var/lib/fanji-rec-core):
  models/<model_version>/   Immutable verified Core30ModelPack directories
  current -> models/<ver>   Active symlink consumed by fanji-rec-core.service
  previous -> models/<ver>  Rollback target symlink
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Optional

from ..catalog import Catalog
from ..pack import Core30ServingEngine, verify_pack_integrity


def _atomic_symlink(link_path: Path, target: Path) -> None:
    if os.name == "nt":
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(target, target_is_directory=target.is_dir())
        return
    tmp = link_path.with_name(f".{link_path.name}.tmp.{os.getpid()}")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(target)
    os.replace(tmp, link_path)


def _trigger_reload(service_name: Optional[str]) -> str:
    if not service_name:
        return "skipped"
    try:
        res = subprocess.run(
            ["systemctl", "reload", service_name],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return "reloaded" if res.returncode == 0 else f"reload_failed({res.returncode}): {res.stderr.strip()}"
    except Exception as exc:
        return f"reload_error: {exc}"


def cmd_list(state_dir: Path) -> dict:
    models_dir = state_dir / "models"
    cur_link = state_dir / "current"
    prev_link = state_dir / "previous"
    cur_ver = cur_link.resolve().name if cur_link.exists() else None
    prev_ver = prev_link.resolve().name if prev_link.exists() else None
    items = []
    if models_dir.exists():
        for d in sorted(models_dir.iterdir()):
            mpath = d / "pack_manifest.json"
            if d.is_dir() and mpath.exists():
                m = json.loads(mpath.read_text(encoding="utf-8"))
                items.append({
                    "modelVersion": m.get("model_version", d.name),
                    "datasetVersion": m.get("dataset_version", ""),
                    "createdAtUtc": m.get("created_at_utc", ""),
                    "packFormat": m.get("hyperparams", {}).get("pack_format", "core30-fp16-v1"),
                    "qualityGatePassed": bool(m.get("quality_gate_passed", False)),
                    "isCurrent": d.name == cur_ver,
                    "isPrevious": d.name == prev_ver,
                })
    return {"current": cur_ver, "previous": prev_ver, "installed": items}


def cmd_activate(state_dir: Path, version: str, catalog_dir: Path, service_name: Optional[str]) -> dict:
    target = (state_dir / "models" / version).resolve()
    if not target.is_dir():
        raise FileNotFoundError(f"Model version directory not found: {target}")

    # Strict pre-activation gate: SHA-256 + pure-NumPy dry load + smoke inference
    catalog = Catalog.load(catalog_dir)
    vinfo = verify_pack_integrity(target, catalog=catalog, allow_async_catalog=True)
    engine = Core30ServingEngine(target, catalog=catalog, verify_sha=True, allow_async_catalog=True)
    recs, info = engine.recommend_one([(int(engine.ed_active[0]), 2, 9.0)], top_k=5, algorithm="pareto")
    if not recs:
        raise RuntimeError("Dry-run smoke recommendation returned empty list; aborting activation")

    cur_link = state_dir / "current"
    prev_link = state_dir / "previous"
    old_target = cur_link.resolve() if cur_link.exists() else None
    if old_target is not None and old_target != target:
        _atomic_symlink(prev_link, old_target)
    _atomic_symlink(cur_link, target)

    reload_status = _trigger_reload(service_name)
    return {
        "activated": version,
        "previous": old_target.name if (old_target and old_target != target) else (prev_link.resolve().name if prev_link.exists() else None),
        "packMb": vinfo["total_mb"],
        "loadTimeSec": round(engine.load_time_sec, 3),
        "smokeLatencyMs": info["latency_ms"],
        "compatibility": engine.compatibility_report,
        "serviceReload": reload_status,
    }


def cmd_rollback(state_dir: Path, catalog_dir: Path, service_name: Optional[str]) -> dict:
    prev_link = state_dir / "previous"
    if not prev_link.exists():
        raise RuntimeError("No previous model version symlink available for rollback")
    prev_version = prev_link.resolve().name
    return cmd_activate(state_dir, prev_version, catalog_dir, service_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fanji Core 3.0 Model Pack Activation & Rollback Control")
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--catalog-dir", type=Path, default=Path("/srv/bangumi-recommendation/v1"))
    parser.add_argument("--service", type=str, default="", help="Optional systemd unit name to reload via SIGHUP")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list")
    p_act = sub.add_parser("activate")
    p_act.add_argument("version", type=str)
    sub.add_parser("rollback")

    args = parser.parse_args()
    svc = args.service or None
    if args.cmd == "list":
        res = cmd_list(args.state_dir)
    elif args.cmd == "activate":
        res = cmd_activate(args.state_dir, args.version, args.catalog_dir, svc)
    elif args.cmd == "rollback":
        res = cmd_rollback(args.state_dir, args.catalog_dir, svc)
    else:
        raise ValueError(args.cmd)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
