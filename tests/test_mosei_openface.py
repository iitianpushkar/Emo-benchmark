import csv
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from cluster import extract_mosei_openface as extractor
from cluster.extract_mosei_openface import frame_times, parse_openface


class OpenFaceTests(unittest.TestCase):
    def test_uses_source_frame_timestamps(self):
        self.assertEqual(frame_times({"fps": 30, "frames_indices": [0, 15, 30]}, 3),
                         [(0, 0.0), (15, 0.5), (30, 1.0)])

    def test_multiple_faces_and_missing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["frame", "face_id", "confidence", "success", "AU01_r", "x_0", "pose_Tx", "gaze_0_x"])
                writer.writeheader()
                writer.writerows([
                    {"frame": 1, "face_id": 0, "confidence": .9, "success": 1, "AU01_r": 2.5, "x_0": 10},
                    {"frame": 1, "face_id": 1, "confidence": .2, "success": 1, "AU01_r": 4, "x_0": 20},
                ])
            source = {"sample_id": "v[0]", "split": "train", "video_id": "v",
                      "clip_id": "0", "video_path": "/video.mp4"}
            records, counts = parse_openface(path, source, [(0, 0.0), (15, .5)], .7)
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0]["AU01_r"], 2.5)
            self.assertNotIn("AU01_r", records[1])
            self.assertEqual(records[2]["detection_status"], "no_face")
            self.assertEqual(records[2]["timestamp_seconds"], .5)
            self.assertEqual(counts["low_confidence_or_failed"], 1)

    def test_parallel_workers_complete_separate_samples(self):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            (cache / "frames").mkdir(parents=True)
            (cache / "indexes").mkdir()
            (cache / "successful_decodes.csv").write_text("split,sample_id,cache_path\n")
            binary = root / "FaceLandmarkVidMulti"
            binary.write_bytes(b"test binary")
            videos = []
            with (cache / "indexes" / "mosei_train_index.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sample_id", "video_id", "clip_id", "video_path"])
                writer.writeheader()
                for clip in range(2):
                    video = root / f"{clip}.mp4"
                    video.write_bytes(b"video")
                    videos.append(video)
                    writer.writerow({"sample_id": f"v[{clip}]", "video_id": "v",
                                     "clip_id": clip, "video_path": str(video)})
            barrier = threading.Barrier(2, timeout=5)
            child_threads = []

            def fake_run(command, **kwargs):
                child_threads.append(kwargs["env"]["OMP_NUM_THREADS"])
                barrier.wait()
                result_dir = Path(command[command.index("-out_dir") + 1])
                (result_dir / "sample.csv").write_text(
                    "frame,face_id,confidence,success,AU01_r,x_0,pose_Tx,gaze_0_x\n"
                    "1,0,0.9,1,2.5,10,1,0.1\n")
                return types.SimpleNamespace(returncode=0, stderr="")

            class FakeImage:
                @staticmethod
                def fromarray(*_args):
                    return types.SimpleNamespace(save=lambda path: Path(path).write_bytes(b"png"))

            cached = (None, [(torch.zeros((1, 3, 2, 2)),
                              {"fps": 30, "frames_indices": [0]})], {})
            argv = ["extract_mosei_openface.py", "--decoded-cache-dir", str(cache),
                    "--openface-bin", str(binary), "--output-dir", str(root / "output"),
                    "--splits", "train", "--workers", "2"]
            with (patch.object(sys, "argv", argv),
                  patch.dict(sys.modules, {"PIL": types.SimpleNamespace(Image=FakeImage)}),
                  patch.object(extractor, "identity", side_effect=lambda sample_id, *_: {"sample_id": sample_id}),
                  patch.object(extractor, "load_cached", return_value=cached),
                  patch.object(extractor.subprocess, "run", side_effect=fake_run)):
                self.assertEqual(extractor.main(), 0)
            self.assertEqual(child_threads, ["1", "1"])
            with (root / "output" / "manifest.csv").open(newline="") as handle:
                self.assertEqual({row["sample_id"] for row in csv.DictReader(handle)}, {"v[0]", "v[1]"})
            summary = json.loads((root / "output" / "summary.json").read_text())
            self.assertEqual(summary["sample_counts"], {"complete": 2})


if __name__ == "__main__":
    unittest.main()
