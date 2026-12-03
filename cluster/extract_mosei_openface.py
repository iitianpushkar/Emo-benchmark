#!/usr/bin/env python3
"""Extract numeric OpenFace 2.0 features from cached CMU-MOSEI frames."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cluster.mosei_cache_subset import resolve_cache_frames  # noqa: E402
from cluster.mosei_decoded_cache import identity, load_cached  # noqa: E402
from cluster.predecode_mosei import finished_tasks  # noqa: E402

SPLITS = ("train", "valid", "test")
AUS = ("AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10",
       "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU25", "AU26", "AU45")
POSE = ("pose_Tx", "pose_Ty", "pose_Tz", "pose_Rx", "pose_Ry", "pose_Rz")
GAZE = ("gaze_0_x", "gaze_0_y", "gaze_0_z", "gaze_1_x", "gaze_1_y", "gaze_1_z",
        "gaze_angle_x", "gaze_angle_y")
LANDMARKS = tuple(f"{axis}_{i}" for axis in ("x", "y", "X", "Y", "Z") for i in range(68))
FIELDS = ("sample_id", "split", "video_id", "clip_id", "source_video_path", "sampled_frame",
          "source_frame_index", "timestamp_seconds", "face_id", "face_count_in_frame",
          "speaker_status", "detection_status", "confidence", "success",
          *(f"{au}_r" for au in AUS), *(f"{au}_c" for au in AUS), *LANDMARKS, *POSE, *GAZE)


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sample_key(sample_id: str) -> str:
    return hashlib.sha256(sample_id.encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_index(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "video_id", "clip_id", "video_path"}
        if not required <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: missing {sorted(required - set(reader.fieldnames or ()))}")
        rows = list(reader)
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate sample IDs")
    return rows


def frame_times(video_metadata: dict, count: int) -> list[tuple[int, float]]:
    """Use original decoded-frame indices and source FPS, never OpenFace's synthetic clock."""
    fps = float(video_metadata["fps"])
    indices = list(video_metadata["frames_indices"])
    if not math.isfinite(fps) or fps <= 0 or len(indices) != count:
        raise ValueError("Cached video metadata lacks valid source frame indices/FPS")
    result = []
    for index in indices:
        number = int(index)
        if number != index or number < 0:
            raise ValueError("Invalid source frame index")
        result.append((number, number / fps))
    return result


def number(value: str | None) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def parse_openface(raw_csv: Path, source: dict, times: list[tuple[int, float]],
                   min_confidence: float) -> tuple[list[dict], Counter]:
    with raw_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        headers = {key.strip(): key for key in reader.fieldnames or ()}
        if not {"frame", "confidence", "success"} <= headers.keys():
            raise ValueError(f"OpenFace CSV missing required columns: {raw_csv}")
        for label, columns in (("AU", [f"{au}_r" for au in AUS] + [f"{au}_c" for au in AUS]),
                               ("landmark", LANDMARKS), ("pose", POSE), ("gaze", GAZE)):
            if not set(columns) & headers.keys():
                raise ValueError(f"OpenFace CSV contains no {label} columns: {raw_csv}")
        raw_rows = [{key.strip(): value for key, value in row.items() if key is not None}
                    for row in reader]
    per_frame = Counter()
    for raw in raw_rows:
        frame_value = number(raw.get("frame"))
        if frame_value is None or not frame_value.is_integer() or not 1 <= frame_value <= len(times):
            raise ValueError(f"OpenFace frame outside cached sequence: {frame_value}")
        per_frame[int(frame_value)] += 1
    output = []
    counts = Counter()
    for frame in range(1, len(times) + 1):
        source_frame, timestamp = times[frame - 1]
        base = {"sample_id": source["sample_id"], "split": source["split"],
                "video_id": source["video_id"], "clip_id": source["clip_id"],
                "source_video_path": source["video_path"], "sampled_frame": frame,
                "source_frame_index": source_frame, "timestamp_seconds": timestamp,
                "face_count_in_frame": per_frame[frame], "speaker_status": "unassigned"}
        frame_rows = [raw for raw in raw_rows if int(float(raw["frame"])) == frame]
        if not frame_rows:
            output.append({**base, "detection_status": "no_face"})
            counts["no_face"] += 1
        for raw in frame_rows:
            confidence = number(raw.get("confidence"))
            success = number(raw.get("success"))
            good = success == 1 and confidence is not None and confidence >= min_confidence
            status = "valid" if good else "low_confidence_or_failed"
            record = {**base, "face_id": raw.get("face_id"), "confidence": confidence,
                      "success": success, "detection_status": status}
            if good:
                for key in (*LANDMARKS, *POSE, *GAZE, *(f"{au}_r" for au in AUS),
                            *(f"{au}_c" for au in AUS)):
                    record[key] = number(raw.get(key))
            output.append(record)
            counts[status] += 1
    return output, counts


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoded-cache-dir", type=Path, required=True)
    parser.add_argument("--openface-bin", type=Path, required=True,
                        help="OpenFace 2.0 FaceLandmarkVidMulti executable")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--min-confidence", type=float, default=0.7)
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--workers", type=int, default=6,
                        help="Concurrent OpenFace processes (default: 6 for a 12-CPU job)")
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if (not 0 <= args.min_confidence <= 1 or args.timeout_seconds <= 0 or args.workers <= 0 or
            args.limit_per_split is not None and args.limit_per_split <= 0):
        parser.error("Invalid confidence threshold, timeout, or limit")
    binary = args.openface_bin.expanduser().resolve()
    if not binary.is_file():
        parser.error(f"OpenFace executable does not exist: {binary}")
    cache_dir = resolve_cache_frames(args.decoded_cache_dir)
    cache_root = cache_dir.parent
    protocol = json.loads((REPO_ROOT / "cluster" / "mosei_video_protocol.json").read_text())
    indexes = {split: read_index(cache_root / "indexes" / f"mosei_{split}_index.csv")
               for split in args.splits}
    config = {"schema": 1, "openface_bin": str(binary), "openface_sha256": file_sha256(binary),
              "cache_dir": str(cache_dir), "min_confidence": args.min_confidence,
              "timeout_seconds": args.timeout_seconds,
              "splits": args.splits, "limit_per_split": args.limit_per_split,
              "frame_protocol": {key: protocol[key] for key in ("fps", "min_frames", "max_frames", "frame_size")}}
    if args.verify_only:
        print(json.dumps({"config": config, "workers": args.workers,
                          "indexed": {key: len(value) for key, value in indexes.items()}}, indent=2))
        return 0

    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(1)

    output_dir = args.output_dir.expanduser().resolve()
    config_path = output_dir / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Output configuration changed: {config_path}")
    atomic_json(config_path, config)

    def process_sample(item: tuple[str, dict]) -> tuple[str, str, str, dict]:
        split, row = item
        sample_id = row["sample_id"]
        key = sample_key(sample_id)
        raw_path = output_dir / "raw" / split / f"{key}.csv"
        structured_path = output_dir / "structured" / split / f"{key}.csv"
        state_path = output_dir / "status" / split / f"{key}.json"
        expected = None
        try:
            expected = identity(sample_id, Path(row["video_path"]), protocol)
            if state_path.exists():
                old = json.loads(state_path.read_text())
                if old.get("cache_identity") != expected:
                    raise ValueError(f"Cached identity changed for {sample_id}")
                if old.get("status") == "complete" and raw_path.exists() and structured_path.exists():
                    return split, sample_id, "complete", old.get("detection_counts", {})
                if old.get("status") == "error" and not args.retry_errors:
                    return split, sample_id, "error", {}
            cached = load_cached(cache_dir, expected)
            if cached is None:
                raise FileNotFoundError(f"Cached frames unavailable: {sample_id}")
            frames, metadata = cached[1][0]
            times = frame_times(metadata, len(frames))
            with tempfile.TemporaryDirectory(prefix="mosei_openface_") as folder:
                temporary = Path(folder)
                images = temporary / "images"
                results = temporary / "results"
                images.mkdir()
                results.mkdir()
                for index, frame in enumerate(frames, 1):
                    image = frame.detach().cpu().numpy()
                    if image.shape[0] != 3:
                        raise ValueError("Cached frame is not CHW RGB")
                    image = np.transpose(image, (1, 2, 0))
                    image = np.clip(image * 255 if np.issubdtype(image.dtype, np.floating) and image.max() <= 1 else image,
                                    0, 255).astype(np.uint8)
                    Image.fromarray(image, "RGB").save(images / f"frame_{index:06d}.png")
                command = [str(binary), "-fdir", str(images), "-out_dir", str(results),
                           "-of", "sample", "-2Dfp", "-3Dfp", "-pose", "-aus", "-gaze"]
                child_env = os.environ.copy()
                child_env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                  "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
                process = subprocess.run(command, cwd=binary.parent, capture_output=True,
                                         text=True, timeout=args.timeout_seconds, env=child_env)
                if process.returncode != 0:
                    raise RuntimeError(f"OpenFace exited {process.returncode}: {process.stderr[-2000:]}")
                csv_files = list(results.glob("*.csv"))
                if len(csv_files) != 1:
                    raise RuntimeError(f"Expected one OpenFace CSV, found {len(csv_files)}")
                source = {**row, "split": split}
                records, counts = parse_openface(csv_files[0], source, times, args.min_confidence)
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(csv_files[0], raw_path.with_suffix(".csv.tmp"))
                raw_path.with_suffix(".csv.tmp").replace(raw_path)
                write_csv(structured_path, records)
            atomic_json(state_path, {"sample_id": sample_id, "split": split, "status": "complete",
                                     "cache_identity": expected, "sampled_frames": len(frames),
                                     "record_count": len(records), "detection_counts": dict(counts),
                                     "raw_csv": str(raw_path), "structured_csv": str(structured_path)})
            return split, sample_id, "complete", dict(counts)
        except Exception as exc:
            atomic_json(state_path, {"sample_id": sample_id, "split": split, "status": "error",
                                     "cache_identity": expected,
                                     "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
            return split, sample_id, "error", {"error": str(exc)}

    work = [(split, row) for split, indexed in indexes.items()
            for row in (indexed[:args.limit_per_split] if args.limit_per_split else indexed)]
    totals = Counter()
    print(f"Processing {len(work)} clips with {args.workers} OpenFace worker(s); "
          f"allocated CPUs={os.environ.get('SLURM_CPUS_PER_TASK', 'unknown')}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for finished, (_, future) in enumerate(
                finished_tasks(list(enumerate(work)), executor, process_sample, args.workers), 1):
            split, sample_id, status, details = future.result()
            totals[status] += 1
            print(f"[{finished}/{len(work)}] {split} {sample_id}: {status} {details}", flush=True)
            if finished % 25 == 0:
                atomic_json(output_dir / "summary.json", {"config": config, "workers": args.workers,
                                                          "processed": finished, "total": len(work),
                                                          "sample_counts": dict(totals)})
    atomic_json(output_dir / "summary.json", {"config": config, "workers": args.workers,
                                              "processed": len(work), "total": len(work),
                                              "sample_counts": dict(totals)})
    manifest = output_dir / "manifest.csv"
    temporary = manifest.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("sample_id", "split", "status", "raw_csv", "structured_csv", "sampled_frames", "record_count"))
        writer.writeheader()
        for split, indexed in indexes.items():
            rows = indexed[:args.limit_per_split] if args.limit_per_split else indexed
            for row in rows:
                state = json.loads((output_dir / "status" / split / f"{sample_key(row['sample_id'])}.json").read_text())
                writer.writerow({key: state.get(key, "") for key in writer.fieldnames})
    temporary.replace(manifest)
    return 0 if totals["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
