# Ping-pong ball: two models, trained and compiled on one RunPod pod

Written 2026-12-13, before the run. Replanned the same day: one model per
dataset, no mixed set. It applies `docs/autorun-runpod-e2e.md` and
`docs/tennis-ball-hef-oneshot.md`. Every past failure from those two files is
listed below with how this run avoids it, followed by what is new.

## The two runs

| Run | Dataset | Train / val | What it shows |
|---|---|---|---|
| A | `pingpong-1` (Roboflow ping-pong-detection v3) | 22,931 / 951 | Many images, mostly close-ups and video frames |
| B | `pingpong-2` (Roboflow pingpong-2 v3) | 2,703 / 322 | Few images, more floor views like the robot's |

Both: yolo11n, 640, 60 epochs, one class `ball`, seed 0, batch 16, patience 0.

Each model is scored on **both** test sets, so we learn which one carries over
to the other kind of picture. Neither test set is ever trained on.

| Test set | Images | Balls | Stock COCO yolo11n mAP50 | Recall at conf 0.25 |
|---|---|---|---|---|
| `data/pingpong-1-test` | 956 | 2,399 | 0.35 | 0.15 |
| `data/pingpong-2-test` | 112 | 202 | 0.44 | 0.21 |

COCO baselines measured 2026-12-13 on the Mac (`--classes 32`, sports ball).

## What the run produces

- `artifacts/pingpong-1-640/` and `artifacts/pingpong-2-640/`, each with `best.pt`,
  `run.json` and `bench_int8_hailo_model/best.hef` plus `nms_config.json`.
- A 2×2 table: each model on each test set, float model on the pod.
- Later, on the Pi: speed and live misses and false alarms for each HEF.

## Budget

| Step | Time | Basis |
|---|---|---|
| Setup and upload | 30 to 60 min | the upload is the unknown (see U1) |
| Train B (2,703 images) | about 15 min | estimate, about 10 s/epoch plus validation |
| Train A (22,931 images) | about 80 min | estimate: 25.2 s/epoch for 8,891 images at 640 on a 4090 (arg-bolts), scaled |
| Two HEF compiles | about 70 min | measured about 35 min each for yolo11n on a 4090 pod |
| Scoring | about 10 min | four evals |
| **Total** | **about 3.7 h** | RTX 4090 community $0.34/hr: about $1.30. Secure $0.89/hr: about $3.30 |

Balance on 2026-12-13 was $0.35. Top up $10 first. A pod stops when the balance
reaches zero.

## Past failures and how this run avoids them

| # | What went wrong before | Fix in this run |
|---|---|---|
| P1 | The card you want is often not in stock, and `get-capacity` reported cards as unavailable that then created fine | Try `create-pod` over a list (4090, L40, A40, A6000, 3090; community then secure) and keep the first that lands. Restate the price before creating if it is not the 4090 community |
| P2 | `Permission denied` on SSH | Use `~/.ssh/id_ed25519_runpod`, not `id_ed25519`. Read the IP and port from `get-pod` after the runtime is up (30 to 40 s) |
| P3 | Uploads from the Mac to an EU pod ran at about 0.5 Mbps | Prefer a US data center. Probe with 20 MB before sending the datasets (U1) |
| P4 | The Hailo compiler file (500 MB) cannot be uploaded over a slow link | The pod fetches it from the Drive mirror with `gdown`, never `curl` (curl saves Google's warning page instead of the file) |
| P5 | Wrong or truncated compiler file found 10 h in | `sha256sum` must print `f539ebb5997149ec68ca443a547196a03d28c624fbb072fdcd22a7d37fad9fb1` before training starts |
| P6 | The compile needs Python 3.10 and `sudo`, missing on some images | Ubuntu 22.04 template. `apt-get install -y sudo python3.10 python3.10-venv rsync locales`, then `python3.10 -V` before training |
| P7 | Ubuntu 24.04 templates have no Python 3.10 | Same check. On 24.04, add the deadsnakes PPA, or take a 22.04 template |
| P8 | `pip install -e .` failed without `README.md`, after 500 MB of installs | Ship `README.md` with the code |
| P9 | The compile died at its last stage on an invalid locale | `hailo-compile.sh` sets `LANG=C.UTF-8`. Confirm `locale` prints no errors before compiling |
| P10 | `KeyError: 'USER'` in the compile | The script defaults it to `root`. If it appears anyway: `export USER=root` |
| P11 | The disk filled during the compiler install, hours in | 80 GB volume. Count: data 1.8 GB, `.venv` about 15, compiler venv about 10, two runs about 4 |
| P12 | uv copied about 15 GB file by file between two disks | `export UV_CACHE_DIR=/workspace/.uv-cache`, on the same disk as the code |
| P13 | `HEF_GPU=1` can quietly fall back to the CPU (26 to 86 min instead of minutes) | Read the `list_physical_devices('GPU')` line in the compile log. An empty list means CPU; report it |
| P14 | Compile size not equal to training size: the robot letterboxes with no error | `HEF_IMGSZ=640` for both |
| P15 | A compile at `HEF_CONF=0.001` scored 0.0000 mAP50 at 640 (arg-bolts; 0.7715 at 0.0001) | `HEF_CONF=0.0001` for the first builds. One model's measurement, not a law: check each HEF returns boxes on the Pi |
| P16 | A clean compile once produced a HEF that detected nothing (`bfcccc7`) | The pod has no Hailo chip. A HEF counts as working only after the Pi run (step 11) |
| P17 | Losing results when the pod is terminated | Work in `/workspace`. `rsync` both run and artifact folders back, check them on the Mac, then terminate |

## New for this replan

| # | Issue | What to do |
|---|---|---|
| N1 | **Run B's calibration set is too small at the usual fraction.** The compile calibrates on the first `HEF_FRACTION` of the training images. 0.1 of 2,703 is 270, under Hailo's 1,024-image floor | Run B: `HEF_FRACTION=0.4` (1,081 images). Run A: 0.1 (2,293 images) |
| N2 | **Run A calibrates on near-duplicates.** Its sorted head is mostly neighbouring video frames, each in 3 augmented copies | Accept: it matches A's own pictures. The arg-bolts test found a shuffled set did worse. Revisit only if A's HEF loses far more than its float model |
| N3 | **Run B may overfit.** 2,703 images, 60 epochs, patience 0 | `best.pt` is picked by B's own val score, so late overfitting does not ship. Compare B's score on its own test set with its val score |
| N4 | **Both exports are stretched to 640×640.** Balls in training are often ellipses. The robot letterboxes its 1280×720 frame | Accept for these models. Our own floor photos fix it later |
| N5 | **Almost no empty frames**: 100 of 22,931 (A) and 87 of 2,703 (B) | Score false alarms with `fodcv-eval --background <dir of empty Pi frames>`. Add empty-floor robot frames next time |
| N6 | **Every train image appears 3 times** (Roboflow augmentation), so val shares scenes with train and its mAP flatters | Report the test-set scores only. Roboflow augments only the train split |
| N7 | **Our cv-poc changes are not on GitHub** (dataset entries, `--classes`, `extra_dirs`) | Ship a code tarball (`src`, `pyproject.toml`, `uv.lock`, `README.md`, `hailo-compile/`, `docs/`). Or commit and push first, after the user says yes |
| N8 | **Dataset paths point at the Mac** | Ship the *prepared* `data/pingpong-1`, `data/pingpong-2`, `data/pingpong-1-test`, `data/pingpong-2-test`. Training and calibration read only `data/`. `pingpong-mix` is not shipped |
| N9 | **`exist_ok=True`**: a second run with the same `--name` overwrites the first | Names `pingpong-1-n-640` and `pingpong-2-n-640` |
| N10 | **Two jobs on one GPU** | Run everything in sequence. The compiler (TensorFlow) takes all GPU memory, so a training run beside it would crash |
| N11 | **yolo26n scored better zero-shot** | Stay on yolo11n: its Hailo compile path is proven |
| N12 | **The pod can stop mid-run** (community cloud) | Resume: `uv run yolo train resume model=runs/<name>/weights/last.pt`. Keep everything on `/workspace` |
| N13 | **`cache=ram`**: A is about 28 GB decoded | No cache for A. B fits (about 3 GB): `--set cache=ram` for B |
| N14 | **The Pi is offline** (`raspberrypi.local` did not resolve on 2026-12-13) | The pod work does not need it. The HEFs wait on the Mac |
| N15 | **The robot ignores a `ball` class today** | On deploy, add `taxonomy: {ball: PICK}` to the detector in `robot.yaml`, and ship `run.json` with `{"0": "ball"}` |

## The sequence

1. **Mac: pack.** Code tarball (N7). Data tarball of the four folders in N8
   (about 1.8 GB). One stream each, not thousands of files.
2. **Mac: create the pod** (P1), after the user's go with the price: RTX 4090,
   Ubuntu 22.04 PyTorch template, 80 GB volume at `/workspace`, US if possible.
3. **Pod: tools and checks.** `apt-get install` (P6), `python3.10 -V`,
   `locale` (P9), install uv, `UV_CACHE_DIR` (P12), fetch the compiler file
   with gdown and check its sha256 (P4, P5), `nvidia-smi`.
4. **Upload.** Probe 20 MB first (U1). Then code, then data, with
   `rsync --partial` in a retry loop.
5. **Pod: install and test.** `uv sync --extra research --extra export`,
   `uv run pytest -q`, and `torch.cuda.is_available()` must print `True`.
6. **Pod: train B first.** It takes about 15 min, so a broken setup shows up cheaply.
   `uv run fodcv-train --dataset pingpong-2 --name pingpong-2-n-640 --set imgsz=640 --set epochs=60 --set batch=16 --set seed=0 --set patience=0 --set cache=ram`
7. **Pod: train A**, detached with `nohup`:
   `uv run fodcv-train --dataset pingpong-1 --name pingpong-1-n-640 --set imgsz=640 --set epochs=60 --set batch=16 --set seed=0 --set patience=0`.
   Report the first epoch's time. If it is above 2 min, stop and re-plan.
8. **Pod: score and package**, for each `X` in 1 and 2:
   `uv run fodcv-eval runs/pingpong-X-n-640/weights/best.pt --eval data/pingpong-1-test --imgsz 640`,
   the same with `data/pingpong-2-test`, then
   `uv run fodcv-migrate --from runs/pingpong-X-n-640 --run pingpong-X-640 --dataset pingpong-X`.
9. **Pod: compile, one at a time** (N10):
   `HEF_RUN=pingpong-2-640 HEF_DATASET=pingpong-2 HEF_IMGSZ=640 HEF_CONF=0.0001 HEF_FRACTION=0.4 HEF_GPU=1 bash hailo-compile/hailo-compile.sh`, then
   `HEF_RUN=pingpong-1-640 HEF_DATASET=pingpong-1 HEF_IMGSZ=640 HEF_CONF=0.0001 HEF_FRACTION=0.1 HEF_GPU=1 bash hailo-compile/hailo-compile.sh`.
   Watch for `DFC ok`, the GPU line (P13), QAT 4/4, then the `.hef` path.
10. **Mac: pull back** both `runs/` and both `artifacts/` folders, check each
    `best.hef` and `run.json` exists, then terminate the pod and list what
    was created and what it cost.
11. **Pi, when it is back:** deploy each HEF in turn (N15), `fod-bench --hef ...`
    for speed, `fod camera` with balls on our floor, count misses and false alarms.
    Keep the better one.

## Upload risk (U1)

About 1.8 GB. At the 0.5 Mbps seen to an EU pod it would take about 8 hours. A
US pod earlier moved 85 MB in seconds. If the 20 MB probe takes over a minute,
stop the pod (keep the volume) and get the data there another way:

- the user puts the two Roboflow zips on Google Drive and the pod fetches them
  with `gdown`, or
- the user pastes Roboflow's own download command on the pod themselves. It
  carries the account key, so it never goes through this chat or a file.

Either way the pod then runs `fodcv-prepare` for each dataset, after
`PINGPONG_DATA` in `datasets.py` is pointed at the pod's folder, and rebuilds
`pingpong-1-test` from the zip's `test/` split.
