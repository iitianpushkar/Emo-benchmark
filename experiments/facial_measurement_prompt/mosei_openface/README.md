# CMU-MOSEI OpenFace 2.0 feature extraction

This stage reads the existing MOSEI sampled-frame cache and runs OpenFace 2.0
`FaceLandmarkVidMulti` on each clip's sampled frames. It saves the untouched
OpenFace CSV separately for every sample, plus a structured CSV with MOSEI
sample/video IDs, original source-frame timestamp, all available AU intensity
and presence columns, landmarks, pose, gaze, and detection confidence.

OpenFace's multi-face ID is retained but is not assumed to identify the speaker
or remain stable across the entire clip. All faces are kept. Failed and
low-confidence detections have empty feature columns, and frames with no face
receive an explicit `no_face` row. The pipeline performs no emotion prediction,
speaker guessing, or AU verbalization.

From the repository root on the cluster, with OpenFace 2.0 installed:

```bash
python cluster/extract_mosei_openface.py \
  --decoded-cache-dir ../../datasets/mosei/decoded_qwen_6fps_224_v1 \
  --openface-bin /path/to/OpenFace/build/bin/FaceLandmarkVidMulti \
  --output-dir ../../results/mosei_openface --verify-only

python -u cluster/extract_mosei_openface.py \
  --decoded-cache-dir ../../datasets/mosei/decoded_qwen_6fps_224_v1 \
  --openface-bin /path/to/OpenFace/build/bin/FaceLandmarkVidMulti \
  --output-dir ../../results/mosei_openface
```

Use `--limit-per-split 2` with a separate output directory for a smoke test.
The output contains `raw/<split>/<sample-hash>.csv`,
`structured/<split>/<sample-hash>.csv`, and `status/<split>/<sample-hash>.json`.
`manifest.csv` maps each original `sample_id` to its files. The status file
also records the source-cache identity.
Completed samples are reused on restart; `--retry-errors` retries failures.
The command exits nonzero while errors remain. Frame timestamps come from the
cached decoder's original frame indices and source FPS, rather than the clock
OpenFace assigns to the sampled image sequence.

OpenFace documents that its multi-face AU estimates can be less accurate than
single-face video estimates; retain the confidence and success fields when
analyzing them. The available AU columns depend on the installed OpenFace model;
missing columns remain empty rather than being imputed.
