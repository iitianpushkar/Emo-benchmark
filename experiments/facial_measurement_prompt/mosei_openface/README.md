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

## Install OpenFace on the cluster

On a login or transfer node, load the cluster's GCC and OpenCV modules and
ensure CMake, OpenBLAS, and dlib are available. Build OpenFace in a shared
directory visible from compute nodes. From the repository root:

```bash
mkdir -p ../../tools
git clone https://github.com/TadasBaltrusaitis/OpenFace.git ../../tools/OpenFace
cd ../../tools/OpenFace
bash ./download_models.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
test -x build/bin/FaceLandmarkVidMulti
```

OpenFace is a C++ executable with separate model files;
`pip install -r requirements.txt` installs the Python side but does not
build OpenFace. See the [official Unix installation guide](https://github.com/TadasBaltrusaitis/OpenFace/wiki/Unix-Installation)
if the cluster modules or build dependencies need adjustment.

## Run extraction

Return to the repository root on the cluster, with the same modules loaded.
The examples below use the executable built above:

```bash
OPENFACE_BIN="$(realpath ../../tools/OpenFace/build/bin/FaceLandmarkVidMulti)"

python cluster/extract_mosei_openface.py \
  --decoded-cache-dir ../../datasets/mosei/decoded_qwen_6fps_224_v1 \
  --openface-bin "$OPENFACE_BIN" \
  --output-dir ../../results/mosei_openface --verify-only

python -u cluster/extract_mosei_openface.py \
  --decoded-cache-dir ../../datasets/mosei/decoded_qwen_6fps_224_v1 \
  --openface-bin "$OPENFACE_BIN" \
  --output-dir ../../results/mosei_openface \
  --workers 6
```

For a Slurm allocation with `--cpus-per-task=12`, start with six workers.
Each worker takes the next available clip and runs a separate OpenFace process
with its internal math threads limited to one. The main process alone writes
`summary.json` and `manifest.csv`. `--workers` can be changed on restart
without invalidating completed clips; use one job writing to an output
directory at a time.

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
