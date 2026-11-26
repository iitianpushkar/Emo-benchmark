#!/usr/bin/env python3
"""Train text-only Qwen2.5-VL-7B embedding MLPs on full-baseline cohorts.

Run from codes/Emo-benchmark with --root ../.. and --dataset mosei or meld.
The full baseline must already have completed with every selected clip embedded.
No frames are loaded and the vision encoder is never called for this run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from cluster.live_log import activate_live_log  # noqa: E402
from cluster.run_mosei_qwen2_5vl7b_baseline import HIDDEN_SIZE, MODEL_ID, run, sha256  # noqa: E402
from cluster.verify_qwen_environment import require_cuda_gpu, verify_qwen_environment  # noqa: E402
from scripts.data.prepare_meld import LABELS as MELD_LABELS  # noqa: E402
from scripts.data.prepare_mosei import EMOTIONS as MOSEI_LABELS  # noqa: E402

BASELINES = {
    "mosei": "qwen2_5_vl_7b_mosei_multilabel_emotion_prompt_cache_success",
    "meld": "qwen2_5_vl_7b_meld_emotion_prompt_cache_success",
}
SPLITS = {"mosei": ("train", "valid", "test"),
          "meld": ("train", "dev", "test")}
PROMPT_VERSION = "utterance_only_emotion_mlp_v1"


def prompt_for(dataset: str, utterance: str) -> str:
    if dataset == "mosei":
        return (
            "Task: identify which of these emotions are present in the speaker: "
            "happy, sad, anger, surprise, disgust, fear. More than one emotion "
            "may be present, or none. Use the utterance wording as evidence.\n"
            f"Utterance: {utterance}"
        )
    if dataset == "meld":
        return (
            "Task: infer the speaker's overall emotion from the utterance "
            "as exactly one of: anger, disgust, fear, joy, neutral, sadness, surprise.\n"
            f"Utterance: {utterance}\n"
            "Use the utterance wording as evidence."
        )
    raise ValueError(dataset)


def read_cohort(baseline: Path, dataset: str) -> tuple[dict[str, list[dict]], dict]:
    summary_path = baseline / "summary.json"
    summary = json.loads(summary_path.read_text())
    if not summary.get("coverage_complete"):
        raise ValueError(f"Full baseline has incomplete clip coverage: {summary_path}")
    if summary.get("model_id") != MODEL_ID:
        raise ValueError(f"Unexpected full-baseline model in {summary_path}")
    expected_prompt = ("emotion_multilabel_task" if dataset == "mosei"
                       else "meld_emotion_task")
    if summary.get("prompt_style") != expected_prompt:
        raise ValueError(f"Unexpected full-baseline prompt style in {summary_path}")
    indexes = {}
    seen = set()
    for split in SPLITS[dataset]:
        index = baseline / "indexes" / f"{dataset}_{split}_index.csv"
        with index.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            raise ValueError(f"Empty baseline cohort: {index}")
        required = {"sample_id", "utterance"}
        required |= ({f"{name}_label" for name in MOSEI_LABELS} if dataset == "mosei"
                     else {"emotion_id"})
        missing = required - set(rows[0])
        if missing:
            raise ValueError(f"{index}: missing columns {sorted(missing)}")
        for row in rows:
            sample_id = row["sample_id"]
            if not sample_id or sample_id in seen:
                raise ValueError(f"Duplicate/empty baseline sample ID: {sample_id!r}")
            seen.add(sample_id)
            if dataset == "meld" and not 0 <= int(row["emotion_id"]) < len(MELD_LABELS):
                raise ValueError(f"Invalid MELD label: {sample_id}")
            if dataset == "mosei" and any(row[f"{name}_label"] not in {"0", "1"}
                                           for name in MOSEI_LABELS):
                raise ValueError(f"Invalid MOSEI label: {sample_id}")
        indexes[split] = rows
    return indexes, summary


def atomic_torch_save(path: Path, payload: dict, torch) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def chunk_valid(payload: dict, rows: list[dict], config_hash: str,
                *, complete: bool = False) -> bool:
    ids = [row["sample_id"] for row in rows]
    saved = [str(value) for value in payload.get("sample_ids", [])]
    features = payload.get("embeddings")
    count = len(saved)
    return (payload.get("config_hash") == config_hash
            and saved == ids[:count]
            and (not complete or count == len(ids))
            and features is not None
            and hasattr(features, "shape")
            and tuple(features.shape) == (count, HIDDEN_SIZE)
            and len(payload.get("metadata", [])) == count
            and len(payload.get("labels", [])) == count)


def encode_one(model, processor, row: dict, dataset: str, torch):
    prompt = prompt_for(dataset, row["utterance"])
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    chat = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    inputs = processor(text=[chat], return_tensors="pt").to(model.device)
    if any(key in inputs for key in ("pixel_values", "pixel_values_videos", "video_grid_thw")):
        raise ValueError("Text-only preprocessing produced visual inputs")
    if int(inputs["input_ids"].eq(model.config.video_token_id).sum()):
        raise ValueError("Text-only prompt produced video tokens")
    with torch.inference_mode():
        output = model.model(**inputs, use_cache=False, return_dict=True)
        feature = output.last_hidden_state[0, -1].float().cpu()
    if tuple(feature.shape) != (HIDDEN_SIZE,) or not bool(torch.isfinite(feature).all()):
        raise ValueError(f"Invalid embedding for {row['sample_id']}")
    return feature


def extract_chunk(path: Path, rows: list[dict], dataset: str, config_hash: str,
                  model, processor, save_every: int, log_every: int, torch) -> None:
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not chunk_valid(payload, rows, config_hash):
            raise ValueError(f"Saved chunk does not match this run: {path}")
    else:
        payload = {"embeddings": torch.empty((0, HIDDEN_SIZE), dtype=torch.float32),
                   "labels": [], "sample_ids": [], "metadata": [],
                   "errors": [], "config_hash": config_hash}
    if chunk_valid(payload, rows, config_hash, complete=True):
        print(f"Reusing {len(rows)} embeddings: {path}", flush=True)
        return
    vectors = list(payload["embeddings"].unbind(0))
    start = len(vectors)
    print(f"Extracting {path.name}: resuming at {start}/{len(rows)}", flush=True)
    try:
        for offset in range(start, len(rows)):
            row = rows[offset]
            vectors.append(encode_one(model, processor, row, dataset, torch))
            payload["sample_ids"].append(row["sample_id"])
            payload["labels"].append(int(row["emotion_id"]) if dataset == "meld" else 0)
            payload["metadata"].append({"sample_id": row["sample_id"],
                                        "utterance": row["utterance"],
                                        "video_file": row.get("video_path", "")})
            done = offset + 1
            if done % log_every == 0 or done == len(rows):
                print(f"  {path.name}: {done}/{len(rows)} {row['sample_id']}", flush=True)
            if done % save_every == 0 or done == len(rows):
                payload["embeddings"] = torch.stack(vectors)
                atomic_torch_save(path, payload, torch)
                print(f"  checkpoint {path.name}: {done}/{len(rows)}", flush=True)
    except BaseException:
        if len(vectors) > start:
            payload["embeddings"] = torch.stack(vectors)
            atomic_torch_save(path, payload, torch)
        raise


def merge_split(path: Path, chunks: list[tuple[Path, list[dict]]], dataset: str,
                config_hash: str, torch) -> list[str]:
    payloads = []
    for chunk_path, rows in chunks:
        payload = torch.load(chunk_path, map_location="cpu", weights_only=False)
        if not chunk_valid(payload, rows, config_hash, complete=True):
            raise ValueError(f"Incomplete chunk: {chunk_path}")
        payloads.append(payload)
    ids = [sample_id for payload in payloads for sample_id in payload["sample_ids"]]
    expected = [row["sample_id"] for _, rows in chunks for row in rows]
    if ids != expected:
        raise ValueError(f"Chunk merge order mismatch: {path}")
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        features = saved.get("embeddings")
        if (saved.get("config_hash") == config_hash and saved.get("sample_ids") == ids
                and features is not None
                and tuple(features.shape) == (len(ids), HIDDEN_SIZE)
                and bool(torch.isfinite(features).all())):
            print(f"Reusing merged embeddings: {path}", flush=True)
            return ids
    merged = {"embeddings": torch.cat([p["embeddings"] for p in payloads]),
              "labels": torch.tensor([value for p in payloads for value in p["labels"]],
                                     dtype=torch.long),
              "sample_ids": ids,
              "metadata": [value for p in payloads for value in p["metadata"]],
              "label_names": list(MELD_LABELS) if dataset == "meld" else list(MOSEI_LABELS),
              "errors": [], "config_hash": config_hash}
    atomic_torch_save(path, merged, torch)
    print(f"Merged {len(ids)} {dataset} embeddings: {path}", flush=True)
    return ids


def predictions_match(path: Path, expected_ids: list[str]) -> bool:
    if not path.is_file():
        return False
    with path.open(newline="", encoding="utf-8") as handle:
        ids = [row["sample_id"] for row in csv.DictReader(handle)]
    return ids == expected_ids


def comparison_rows(dataset: str, baseline_summary: dict, mlp_result: dict) -> list[dict]:
    rows = []
    if dataset == "mosei":
        for split in ("validation", "test"):
            for metric in ("macro_f1", "micro_f1", "subset_accuracy",
                           "mean_weighted_accuracy"):
                full = baseline_summary["performance"][split][metric]
                text = mlp_result[split][metric]
                rows.append({"split": split, "metric": metric, "full_baseline": full,
                             "utterance_only": text, "utterance_minus_full": text - full})
    else:
        full_row = baseline_summary["metrics_by_ratio"][0]
        for split, report_key in (("dev", "best_dev"), ("test", "test")):
            for metric in ("accuracy", "macro_f1", "weighted_f1"):
                full = full_row[f"{split}_{metric}_mean"]
                text = statistics.mean(report[report_key][metric]
                                       for report in mlp_result["metrics_by_seed"])
                rows.append({"split": split, "metric": metric, "full_baseline": full,
                             "utterance_only": text, "utterance_minus_full": text - full})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(BASELINES), required=True)
    parser.add_argument("--root", type=Path, default=REPO.parents[1])
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if min(args.chunk_size, args.save_every, args.log_every) <= 0:
        parser.error("Chunk, save, and log intervals must be positive")
    root = args.root.expanduser().resolve()
    dataset = args.dataset
    baseline = (args.baseline_dir or root / "results" / BASELINES[dataset]).expanduser().resolve()
    model_dir = (args.model_dir or root / "models" / "qwen").expanduser().resolve()
    output = (args.output_dir or root / "results" /
              f"qwen2_5_vl_7b_{dataset}_utterance_only_mlp_baseline_matched").expanduser().resolve()
    rows_by_split, baseline_summary = read_cohort(baseline, dataset)
    counts = {split: len(rows) for split, rows in rows_by_split.items()}
    print(f"{dataset.upper()} full-baseline matched train/dev/test cohort: {counts}", flush=True)
    baseline_config = json.loads((baseline / "run_config.json").read_text())
    model_sha = sha256(model_dir / "config.json")
    model_index_sha = sha256(model_dir / "model.safetensors.index.json")
    if (baseline_config.get("model_config_sha256") != model_sha
            or baseline_config.get("model_index_sha256") != model_index_sha):
        raise ValueError("Qwen weights/config differ from the full baseline")
    index_hashes = {split: sha256(baseline / "indexes" / f"{dataset}_{split}_index.csv")
                    for split in SPLITS[dataset]}
    identity = {"dataset": dataset, "model_id": MODEL_ID, "model_dir": str(model_dir),
                "model_config_sha256": model_sha, "model_index_sha256": model_index_sha,
                "baseline_dir": str(baseline), "baseline_indexes_sha256": index_hashes,
                "prompt_version": PROMPT_VERSION, "chunk_size": args.chunk_size,
                "pooling": "last decoder hidden state", "feature_dtype": "float32"}
    config_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if args.verify_only:
        print(json.dumps({"identity": identity, "counts": counts,
                          "output_dir": str(output)}, indent=2), flush=True)
        return 0
    activate_live_log(output / "run.log")
    verify_qwen_environment()
    import torch
    import transformers
    if transformers.__version__ != "4.57.1":
        raise RuntimeError("This experiment requires transformers==4.57.1")
    gpu = require_cuda_gpu(torch)
    config_path = output / "run_config.json"
    if config_path.is_file() and json.loads(config_path.read_text()).get("identity") != identity:
        raise ValueError(f"Run inputs changed; use a new --output-dir: {config_path}")
    config_path.write_text(json.dumps({"identity": identity, "gpu": gpu,
                                       "started_utc": datetime.now(timezone.utc).isoformat()},
                                      indent=2) + "\n")
    work = {}
    for split, rows in rows_by_split.items():
        work[split] = [(output / "chunks" / split / f"{split}_{start:05d}_{min(start + args.chunk_size, len(rows)):05d}.pt",
                        rows[start:start + args.chunk_size])
                       for start in range(0, len(rows), args.chunk_size)]
    pending = []
    for split in SPLITS[dataset]:
        for path, rows in work[split]:
            if path.is_file():
                payload = torch.load(path, map_location="cpu", weights_only=False)
                if not chunk_valid(payload, rows, config_hash):
                    raise ValueError(f"Saved chunk does not match this run: {path}")
                if chunk_valid(payload, rows, config_hash, complete=True):
                    continue
            pending.append((path, rows))
    print(f"Embedding chunks: {sum(map(len, work.values()))} total, {len(pending)} pending", flush=True)
    if pending:
        os.environ["HF_HUB_OFFLINE"] = "1"
        print(f"Loading Qwen2.5-VL-7B for text-only extraction from {model_dir}", flush=True)
        model = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, device_map={"": 0},
            local_files_only=True, attn_implementation="sdpa").eval()
        processor = transformers.AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        for path, rows in pending:
            extract_chunk(path, rows, dataset, config_hash, model, processor,
                          args.save_every, args.log_every, torch)
        del model, processor
        torch.cuda.empty_cache()
    ids_by_split = {}
    for split in SPLITS[dataset]:
        ids_by_split[split] = merge_split(output / "embeddings" / f"{dataset}_{split}.pt",
                                         work[split], dataset, config_hash, torch)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if dataset == "mosei":
        mlp_dir = output / "outputs"
        metrics_path = mlp_dir / "metrics.json"
        if not (metrics_path.is_file()
                and predictions_match(mlp_dir / "validation_predictions.csv", ids_by_split["valid"])
                and predictions_match(mlp_dir / "test_predictions.csv", ids_by_split["test"])):
            command = [sys.executable, "-u", str(REPO / "scripts/classification/mosei_mlp.py"), "train"]
            for split in SPLITS[dataset]:
                command += [f"--{split}-pt", str(output / "embeddings" / f"mosei_{split}.pt"),
                            f"--{split}-index", str(baseline / "indexes" / f"mosei_{split}_index.csv")]
            command += ["--output-dir", str(mlp_dir), "--device", "cuda"]
            run(command, env)
        if not predictions_match(mlp_dir / "test_predictions.csv", ids_by_split["test"]):
            raise RuntimeError("MOSEI MLP test predictions do not match the baseline cohort")
        result = json.loads(metrics_path.read_text())
        primary_metric = "mean_weighted_accuracy"
    else:
        reports = []
        for seed in (42, 43, 44):
            mlp_dir = output / "mlp" / f"seed_{seed}"
            metrics_path = mlp_dir / "metrics.json"
            if not (metrics_path.is_file()
                    and predictions_match(mlp_dir / "dev_predictions.csv", ids_by_split["dev"])
                    and predictions_match(mlp_dir / "test_predictions.csv", ids_by_split["test"])):
                run([sys.executable, "-u", str(REPO / "scripts/classification/train_mlp.py"),
                     "--train-pt", str(output / "embeddings/meld_train.pt"),
                     "--dev-pt", str(output / "embeddings/meld_dev.pt"),
                     "--test-pt", str(output / "embeddings/meld_test.pt"),
                     "--output-dir", str(mlp_dir), "--seed", str(seed), "--device", "cuda"], env)
            if not predictions_match(mlp_dir / "test_predictions.csv", ids_by_split["test"]):
                raise RuntimeError(f"MELD MLP test predictions do not match baseline cohort: {seed}")
            reports.append(json.loads(metrics_path.read_text()))
        accuracies = [report["test"]["accuracy"] for report in reports]
        test_metric = statistics.mean(accuracies)
        result = {"seeds": [42, 43, 44], "metrics_by_seed": reports,
                  "test_accuracy_mean": test_metric,
                  "test_accuracy_sd": statistics.stdev(accuracies)}
        primary_metric = "accuracy"
    comparisons = comparison_rows(dataset, baseline_summary, result)
    comparison = next(row for row in comparisons
                      if row["split"] == "test" and row["metric"] == primary_metric)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    summary = {"dataset": dataset, "model_id": MODEL_ID,
               "condition": "utterance_only_no_visual_inputs_or_video_tokens",
               "baseline_dir": str(baseline), "cohort_counts": counts,
               "matched_baseline_indexes_sha256": index_hashes,
               "prompt_version": PROMPT_VERSION, "mlp": result,
               "comparison": comparison, "comparison_metrics": comparisons}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "completed_utc.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n")
    print(f"Utterance-only MLP complete: {json.dumps(comparison)}", flush=True)
    print(f"Summary: {output / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
