import csv
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
