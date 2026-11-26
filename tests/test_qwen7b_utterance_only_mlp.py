"""Local checks for the baseline-matched text-only MLP launcher."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from cluster.run_qwen7b_utterance_only_mlp import (
    HIDDEN_SIZE, chunk_valid, comparison_rows, encode_one, prompt_for, read_cohort,
)


class FakeBatch(dict):
    def to(self, _device):
        return self


class FakeProcessor:
    def __init__(self):
        self.messages = None

    def apply_chat_template(self, messages, **_kwargs):
        self.messages = messages
        return messages[0]["content"][0]["text"]

    def __call__(self, *, text, return_tensors):
        assert len(text) == 1 and return_tensors == "pt"
        return FakeBatch(input_ids=torch.tensor([[1, 2, 3]]))


class FakeModel:
    device = "cpu"
    config = SimpleNamespace(video_token_id=999)

    def __init__(self):
        self.called = False

    def model(self, **kwargs):
        self.called = True
        assert set(kwargs) == {"input_ids", "use_cache", "return_dict"}
        return SimpleNamespace(last_hidden_state=torch.ones(1, 3, HIDDEN_SIZE))


class UtteranceOnlyMlpTests(unittest.TestCase):
    def test_text_only_embedding_has_no_visual_inputs(self):
        model, processor = FakeModel(), FakeProcessor()
        vector = encode_one(model, processor, {"sample_id": "clip-1", "utterance": "I am happy"},
                            "mosei", torch)
        self.assertTrue(model.called)
        self.assertEqual(tuple(vector.shape), (HIDDEN_SIZE,))
        self.assertEqual(processor.messages[0]["content"][0]["type"], "text")
        self.assertIn("More than one emotion", prompt_for("mosei", "test"))
        self.assertIn("exactly one", prompt_for("meld", "test"))

    def test_chunk_resume_requires_ordered_prefix_and_identity(self):
        rows = [{"sample_id": "a"}, {"sample_id": "b"}]
        payload = {"config_hash": "hash", "sample_ids": ["a"],
                   "embeddings": torch.ones(1, HIDDEN_SIZE), "labels": [0], "metadata": [{}]}
        self.assertTrue(chunk_valid(payload, rows, "hash"))
        self.assertFalse(chunk_valid(payload, rows, "hash", complete=True))
        self.assertFalse(chunk_valid(payload, rows, "other"))
        payload["sample_ids"] = ["b"]
        self.assertFalse(chunk_valid(payload, rows, "hash"))

    def test_cohort_requires_complete_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline = Path(folder)
            (baseline / "summary.json").write_text(json.dumps({
                "coverage_complete": False, "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
                "prompt_style": "emotion_multilabel_task"}))
            with self.assertRaisesRegex(ValueError, "incomplete clip coverage"):
                read_cohort(baseline, "mosei")

    def test_cohort_reads_exact_mosei_indexes(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline = Path(folder)
            (baseline / "indexes").mkdir()
            (baseline / "summary.json").write_text(json.dumps({
                "coverage_complete": True, "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
                "prompt_style": "emotion_multilabel_task"}))
            for split in ("train", "valid", "test"):
                with (baseline / "indexes" / f"mosei_{split}_index.csv").open(
                    "w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["sample_id", "utterance",
                        "happy_label", "sad_label", "anger_label", "surprise_label",
                        "disgust_label", "fear_label"])
                    writer.writeheader()
                    writer.writerow({"sample_id": split, "utterance": "Hello",
                                     **{f"{name}_label": "0" for name in
                                        ("happy", "sad", "anger", "surprise", "disgust", "fear")}})
            rows, _ = read_cohort(baseline, "mosei")
            self.assertEqual({key: len(value) for key, value in rows.items()},
                             {"train": 1, "valid": 1, "test": 1})

    def test_mosei_metric_comparison(self):
        metrics = {key: 0.6 for key in ("macro_f1", "micro_f1", "subset_accuracy",
                                          "mean_weighted_accuracy")}
        baseline = {"performance": {"validation": metrics, "test": metrics}}
        text_metrics = {key: 0.7 for key in metrics}
        text = {"validation": text_metrics, "test": text_metrics}
        rows = comparison_rows("mosei", baseline, text)
        self.assertEqual(len(rows), 8)
        self.assertAlmostEqual(rows[-1]["utterance_minus_full"], 0.1)

    def test_meld_metric_comparison_averages_seeds(self):
        metric_names = ("accuracy", "macro_f1", "weighted_f1")
        baseline_row = {f"{split}_{metric}_mean": 0.5 for split in ("dev", "test")
                        for metric in metric_names}
        report = {"best_dev": {metric: 0.6 for metric in metric_names},
                  "test": {metric: 0.6 for metric in metric_names}}
        rows = comparison_rows("meld", {"metrics_by_ratio": [baseline_row]},
                               {"metrics_by_seed": [report, report, report]})
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(rows[-1]["utterance_minus_full"], 0.1)


if __name__ == "__main__":
    unittest.main()
