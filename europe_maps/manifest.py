#!/usr/bin/env python3
"""
Atomic Incremental Manifest Merger, Latest-Run Rollback Guard & Old-Run Pruning
for the Europe Synoptic Gallery.
"""

import datetime as dt
import fcntl
import json
import logging
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("europe_maps")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _merge_step_list(existing: list[dict[str, Any]], incoming: list[dict[str, Any]], sort_key: str = "fhr") -> list[dict[str, Any]]:
    by_key = {item[sort_key]: item for item in existing}
    for item in incoming:
        by_key[item[sort_key]] = item
    return [by_key[k] for k in sorted(by_key.keys())]


def _payload_has_maps(payload: dict[str, Any]) -> bool:
    for v_sections in payload.get("views", {}).values():
        if not isinstance(v_sections, dict):
            continue
        for section_data in v_sections.values():
            if isinstance(section_data, list) and section_data:
                return True
            if isinstance(section_data, dict) and "thresholds" in section_data:
                if any(isinstance(lst, list) and lst for lst in section_data["thresholds"].values()):
                    return True
    return False


def write_manifests(
    out_root: Path,
    run_tag: str,
    model_payload: dict[str, Any],
    update_latest: bool = True,
    force_latest: bool = False,
) -> None:
    """
    Atomically merge `model_payload` into `<out_root>/<run_tag>/manifest.json` under an exclusive
    file lock and update `<out_root>/latest_<model>.json` with rollback protection.
    """
    model_name = model_payload["model"]
    if not _payload_has_maps(model_payload):
        logger.info("Skipped manifest update for %s (%s): payload contains no maps.", model_name, run_tag)
        return

    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    lock_path = out_root / ".europe_manifest.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            manifest: dict[str, Any] | None = None
            if manifest_path.exists():
                try:
                    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        manifest = loaded
                except (json.JSONDecodeError, OSError, ValueError) as exc:
                    logger.warning("Existing %s unreadable (%s); rewriting fresh manifest for %s.", manifest_path, exc, run_tag)

            if manifest is None or manifest.get("run_tag") != run_tag:
                manifest = {"run_tag": run_tag, "generated_utc": "", "models": {}}

            prev_model = manifest.get("models", {}).get(model_name)
            if prev_model and prev_model.get("run_tag") == run_tag:
                merged_views = prev_model.get("views", {})
                for vname, v_sections in model_payload["views"].items():
                    dst_view = merged_views.setdefault(vname, {})
                    for slug, section_data in v_sections.items():
                        if isinstance(section_data, dict) and "thresholds" in section_data:
                            dst_prob = dst_view.setdefault(slug, {"thresholds": {}})
                            dst_thrs = dst_prob.setdefault("thresholds", {})
                            for thr_slug, thr_list in section_data["thresholds"].items():
                                existing_thr = dst_thrs.get(thr_slug, [])
                                probe_items = thr_list or existing_thr
                                sort_key = "end_fhr" if any("end_fhr" in x for x in probe_items) else "fhr"
                                dst_thrs[thr_slug] = _merge_step_list(existing_thr, thr_list, sort_key=sort_key)
                        elif isinstance(section_data, list):
                            existing_list = dst_view.get(slug, [])
                            if isinstance(existing_list, list):
                                dst_view[slug] = _merge_step_list(existing_list, section_data, sort_key="fhr")
                            else:
                                dst_view[slug] = section_data
                merged_payload = {
                    "model": model_name,
                    "run_tag": run_tag,
                    "init_utc": model_payload["init_utc"],
                    "max_fhr": max(int(prev_model.get("max_fhr", 0)), int(model_payload["max_fhr"])),
                    "views": merged_views,
                }
            else:
                merged_payload = model_payload

            manifest["generated_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            manifest.setdefault("models", {})[model_name] = merged_payload
            _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False))

            latest_ptr = out_root / f"latest_{model_name}.json"
            if not update_latest:
                logger.info("Updated manifest: %s (skipped %s per --no-update-latest)", manifest_path, latest_ptr.name)
                return

            should_update_latest = True
            if not force_latest and latest_ptr.exists():
                try:
                    prev_latest = json.loads(latest_ptr.read_text(encoding="utf-8"))
                    prev_tag = str(prev_latest.get("run_tag", ""))
                    if prev_tag and run_tag < prev_tag:
                        should_update_latest = False
                        logger.info(
                            "Skipped updating %s because existing run_tag (%s) is newer than %s (pass --force-latest to override).",
                            latest_ptr, prev_tag, run_tag,
                        )
                except Exception as exc:
                    logger.warning("Existing %s unreadable (%s); overwriting with %s.", latest_ptr, exc, run_tag)

            if should_update_latest:
                _atomic_write_text(latest_ptr, json.dumps(merged_payload, indent=2, ensure_ascii=False))
                logger.info("Updated manifests: %s & %s", manifest_path, latest_ptr)
            else:
                logger.info("Updated manifest: %s", manifest_path)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def prune_old_runs(out_root: Path, keep_runs: int) -> None:
    """Prune oldest `YYYYMMDD_CCz` run directories under `out_root` and `out_root/cache`, keeping newest `keep_runs`."""
    if keep_runs < 1:
        return
    out_root.mkdir(parents=True, exist_ok=True)
    lock_path = out_root / ".europe_manifest.lock"
    run_pat = re.compile(r"^\d{8}_(00|06|12|18)z$")
    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            for parent in (out_root, out_root / "cache"):
                if not parent.is_dir():
                    continue
                run_dirs = sorted([d for d in parent.iterdir() if d.is_dir() and run_pat.match(d.name)], key=lambda d: d.name)
                if len(run_dirs) > keep_runs:
                    for old_dir in run_dirs[:-keep_runs]:
                        logger.info("Pruning old Europe gallery directory: %s", old_dir)
                        shutil.rmtree(old_dir, ignore_errors=True)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
