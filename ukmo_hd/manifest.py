#!/usr/bin/env python3
"""
Atomic Incremental Manifest Writer & Latest-Run Rollback Guard
for the UKMO Global 10 km HD Gallery.
"""

import datetime as dt
import fcntl
import json
import logging
import os
from pathlib import Path
from typing import Any

from .palettes import ALL_SLUGS

logger = logging.getLogger("ukmo_hd")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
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


def _merge_items(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_fhr = {item["fhr"]: item for item in existing}
    for item in incoming:
        by_fhr[item["fhr"]] = item
    return [by_fhr[f] for f in sorted(by_fhr.keys())]


def write_ukmo_manifest(
    out_root: Path,
    run_tag: str,
    payload: dict[str, Any],
    update_latest: bool = True,
    force_latest: bool = False,
) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    run_dir = out_root / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    lock_path = out_root / ".ukmo_manifest.lock"

    with open(lock_path, "a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError, ValueError) as exc:
                    logger.warning("Existing %s unreadable (%s); rewriting fresh manifest for %s.", manifest_path, exc, run_tag)
                    manifest = None
                if isinstance(manifest, dict) and manifest.get("run_tag") == run_tag:
                    prev_model = manifest.get("models", {}).get("ukmo_hd", {})
                    prev_views = prev_model.get("views", {})
                    for vname, vdata in payload["views"].items():
                        dst = prev_views.setdefault(vname, {})
                        for slug, items in vdata.items():
                            dst[slug] = _merge_items(dst.get(slug, []), items)
                        ordered = {s: dst[s] for s in ALL_SLUGS if s in dst}
                        for s, v in dst.items():
                            if s not in ordered:
                                ordered[s] = v
                        prev_views[vname] = ordered
                    payload["views"] = prev_views
                    for key in ("europe_max_fhr", "euro_atlantic_max_fhr", "greece_max_fhr", "north_greece_max_fhr"):
                        payload[key] = max(int(payload.get(key, 0) or 0), int(prev_model.get(key, 0) or 0))

            out_doc = {
                "run_tag": run_tag,
                "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "models": {"ukmo_hd": payload},
            }
            _atomic_write_text(manifest_path, json.dumps(out_doc, indent=2, ensure_ascii=False))

            latest_ptr = out_root / "latest_ukmo_hd.json"
            if not update_latest:
                logger.info("Updated UKMO HD manifest: %s (skipped latest_ukmo_hd.json per --no-update-latest)", manifest_path)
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
                _atomic_write_text(latest_ptr, json.dumps(payload, indent=2, ensure_ascii=False))
                logger.info("Updated UKMO HD manifests: %s & %s", manifest_path, latest_ptr)
            else:
                logger.info("Updated UKMO HD manifest: %s", manifest_path)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
