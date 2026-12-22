# FOD Robot CV — PoC

De-risk the CV toolchain for the FOD Robot thesis (FOD Robot PRD v3, Notion) before investing in real data collection or Pi 5 hardware: prove the libraries install and run, the dataset is gettable/remappable, a train→eval loop completes, and export works.

**Results live in [`RESULT.md`](RESULT.md)** — benchmarks, accuracy, the live-camera findings, and the decisions they produced. This file is setup and how to run, only.

## Layout

```
src/fodcv/          the package. runtime/ is what the robot imports, research/ is
                    Mac-only,
                    bench/ measures, the top level is shared.
src/fodcv/cli/      one module per command: argparse, then the call into the
                    package module that does the work. Wired to console scripts
                    in pyproject.toml -- see Commands below. camera_hailo and
                    robot_stub run on the Pi with the *system* interpreter, not
                    the venv; the rest need the research extra and say so.
tests/
data/<dataset-id>/  a prepared dataset. Mac-side, gitignored, rebuildable.
runs/               Ultralytics' scratch: checkpoints, plots, benchmark CSVs.
artifacts/<run-id>/ the deploy unit: weights, exports, manifest, eval split.
                    One rsync moves everything the Pi needs.
```

Two ids, same shape. A **run-id** names one trained model, a **dataset-id** names one prepared dataset. Both default to a constant in `src/fodcv/paths.py` — today `CURRENT_RUN = arg-bolts-4-n-640` and `CURRENT_DATASET = arg-bolts-4`, the shipping model and the data it was trained on — and both are overridable per command with `--run` / `--dataset`, so nothing grows a required argument. **They move as a pair**, because `--dataset` is what INT8 calibrates from and what the benchmark scores against; `artifacts/<run-id>/run.json` records which goes with which.

## Setup

```
uv sync --extra research --extra export --extra bench   # Mac: everything
uv sync --extra research --extra bench                  # Pi: benchmark runtimes
```

The Mac-only converters (`nncf`, `pnnx`, `onnxslim`) are in the `export` extra because they do not install on aarch64 at all.

`ultralytics` is in the **`research`** extra, not the base dependencies, so that base is `numpy` + `opencv-python` — see [The robot's interface](#the-robots-interface). Every command above the benchmark needs it, so add `--extra research` to anything that is not the robot.

```
uv run pytest
```

Covers the pure logic only — the matrix, the manifest, path/run/dataset resolution, the dataset registry and its validation, the tracker and its hysteresis, the VOC→YOLO box maths, the split determinism, the run/dataset class guard, the camera geometry helpers, and the PMIC parser — plus the robot-side install contract, run in a subprocess with the
research stack blocked. No hardware, no model loads, ~15 s.

The robot-side subset also runs in GitHub Actions on every PR and push to `main`
(`.github/workflows/test.yml`): base dependencies only, then the built wheel imported on
Python 3.11, the Pi's interpreter. The research files skip themselves there via
`tests/conftest.py`.

Run order:

```
uv run fodcv-prepare --dataset fod-a-3k     # download, convert -> data/fod-a-3k/
uv run fodcv-smoke                          # stock yolo11n.pt sanity check
uv run fodcv-train --dataset fod-a-3k       # fine-tune (MPS) -> runs/train_fod-a-3k
uv run fodcv-migrate --from runs/train_fod-a-3k --run poc-v2-480 --dataset fod-a-3k
uv run fodcv-export --run poc-v2-480 --imgsz 480   # runtime artifacts (Mac only)
```

`fodcv-migrate` publishes a training run: it lifts `best.pt` and any already-built exports out of Ultralytics' `runs/` scratch into `artifacts/<run-id>/`, copies the val split in beside them, and writes a `run.json` recording which dataset the run came from.

### Environment gotchas

Each of these cost a debugging session. None is a code bug.

- **`uv` has no `pip`.** Ultralytics auto-installs a missing export dependency by shelling out to `pip`, which does not exist in a `uv`-managed venv — so it fails silently and the export reports a runtime error instead. Install every converter up front: `uv add pnnx nncf ncnn openvino mnn`. This trap recurs for every new export format.
- **LiteRT cannot share this lockfile**, and so is not in the `export` extra at all. Ultralytics needs `litert-torch>=0.9.0`, which pins `typing-extensions<4.13` through `xdsl`, while `onnx>=1.22` requires `>=4.15`. Genuinely unsatisfiable, not a pin to loosen. `research/export.py:export_litert` runs only that cell in a throwaway `uv run --isolated --no-project` subprocess — the same thing Ultralytics itself does. Inference is unaffected.
- **`nncf` downgrades numpy.** Harmless here; MPS still works.
- **macOS camera permission**: `cv2.VideoCapture` needs Privacy & Security → Camera granted to the hosting terminal app, or capture silently fails to open.

### Adding a dataset

Datasets are declared in `src/fodcv/research/datasets.py`, one entry per id:

```
uv run fodcv-prepare --list                      # what is registered, what is built
uv run fodcv-prepare --dataset arena-v1          # build it
uv run fodcv-prepare --dataset fod-a-3k --force  # rebuild an existing one
```

Two source kinds, because the two datasets that matter have nothing in common:

- **`VocSource`** — a Pascal VOC zip on Google Drive, downloaded and converted. FOD-A: 31 categories collapse to the 4-class PoC scheme via `class_map`. `fod-a` and `fod-a-3k` are the same source at different `subset_size`.
- **`YoloSource`** — an export from a labelling tool that is already YOLO. Nothing to download, nothing to convert; it is copied in and validated (every image has a label, every class id used is declared). PRD v3 §10's ~2,000–2,500 arena images arrive this way, so `arena-v1` ships as a commented-out template.

Preparing writes only to `data/<dataset-id>/` and refuses to overwrite an existing dataset without `--force`, so a second dataset cannot delete the first.

**Before registering the arena dataset, read PRD v3 §10 step 5 (grouped split) and the note above `arena-v1`.** `split()` is a plain per-image shuffle, which is wrong for anything video-derived — see RESULT.md on scene grouping, where FOD-A demonstrates the failure at 74%.

## Commands

Every command is a console script installed by `uv sync`. Names map one-to-one onto `src/fodcv/cli/`, declared in `pyproject.toml` under `[project.scripts]`.

| Command | Module | What it does |
|---|---|---|
| `fodcv-prepare` | `cli/prepare_dataset.py` | Builds `data/<dataset-id>/` from its registry entry: download + VOC→YOLO conversion, or validate an already-YOLO export. `--list` shows what is registered. |
| `fodcv-smoke` | `cli/smoke_test.py` | Runs stock `yolo11n.pt` on sample images to confirm the install works end to end. |
| `fodcv-train` | `cli/train.py` | Fine-tunes `--model` (default `yolo11n.pt`) on `--dataset` → `runs/train_<dataset>/`, or `--name` when sweeping. CUDA/MPS/CPU auto-detected. `--set key=value` passes any Ultralytics train argument through (`--set epochs=60 --set imgsz=480 --set seed=1`), which is the only way viewpoint knobs are set — see `scripts/train_plan.sh` phase C. |
| `fodcv-eval` | `cli/eval.py` | Scores one or more `best.pt` on a holdout (`--eval <dir>`): class-agnostic mAP50 / mAP50-95 and recall at the deploy `--conf`. `--classes 32` keeps only COCO's sports ball, to score a stock model as a baseline. |
| `fodcv-migrate` | `cli/migrate_artifacts.py` | Publishes a training run: lifts `best.pt` + existing exports out of `runs/` into `artifacts/<run-id>/`, rewrites `exports.json` to relative paths, copies the val split into `eval/`, writes `run.json`. |
| `fodcv-export` | `cli/export.py` | Builds every Pi runtime artifact (ONNX/OpenVINO/NCNN/LiteRT/MNN × fp32/fp16/int8), reloads each, and writes `exports.json`. **Runs on the Mac, not the Pi.** `--conf` sets the score threshold compiled into a Hailo `.hef`; ignored by every other format, which take `conf=` at call time. |
| `fodcv-bench` | `cli/bench_pi.py` | Runtime/precision benchmark, run **on the Pi 5**. Median + p95 latency, FPS, size and mAP per `{model} × {format} × {precision}`, plus the board conditions published benchmarks omit. `--soak N` runs sustained load instead of the matrix; `--no-val` skips mAP. |
| `fodcv-hailo-camera` | `cli/camera_hailo.py` | Live Camera Module 3 → Hailo detection with a preview HUD, geometry readout and timing table. Run **on the Pi**, system interpreter. |
| `fodcv-robot-stub` | `cli/robot_stub.py` | The robot's FR-4 loop with prints instead of motors. Run **on the Pi** to prove the seam. |

### Sweeping

`scripts/train_plan.sh` is the training plan and its runner in one file: the
question each run answers sits next to the command that produces it. Ordered by
payoff, resumable (a run with a `best.pt` is skipped), phase-selectable.

```
bash scripts/train_plan.sh            # every phase, in order
bash scripts/train_plan.sh A B        # just those
EPOCHS=30 bash scripts/train_plan.sh  # cheaper pass
```

It produces candidates, it does not rank them. Every mAP it prints is against
the training dataset's own val split, which for FOD-A is near-duplicate
contaminated -- see RESULT.md §7, and score on the scene-clean holdout instead.

`fodcv-hailo-camera` and `fodcv-robot-stub` are console scripts like the rest, but run on the Pi with the **system** interpreter (see below).

## The robot's interface

The robot lives in its own repo, installs this one and imports one class:

```python
from fodcv.runtime.vision import Vision

with Vision(hef=".../best.hef", lookahead=(0.5, 1.0)) as vision:
    while sweeping:
        if vision.age > 0.5:
            halt("vision stalled")
        set_speed(V_SLOW if vision.zone_blocked() else V_FAST)
        drive_step()
```

**[`docs/INTEGRATION.md`](docs/INTEGRATION.md) is the handoff document** — install, the
release bundle, the stable-vs-diagnostic field contract, failure modes, hysteresis
retuning for M-12, and where the latency budget in RESULT.md §6 stops being ours. Read
that, not this section.

Three things worth knowing from here:

`zone_blocked()` is the whole product. Collection is passive — PRD FR-11 has no gripper
and no targeting, so nothing steers toward an object and the adaptive-speed loop does not need
FR-15's homography (only FR-17 does). The robot needs one boolean per frame: is a confirmed detection in the strip of
floor it is about to drive over. `latest()` returns `Target(id, state, action, cls, conf,
box, centroid)` for logging and the telemetry heatmap, not for the main path.

**`state` and `action` are two fields on purpose.** `state` is `IGNORE`/`CAUTION`/`CONFIRM`
— confidence smoothed over frames by the hysteresis in `runtime/policy.py`. `action` is
`PICK`/`REPORT`/`IGNORE`, from `policy.ACTIONS`, keyed by class. A CAUTION screw and a
CAUTION shard both mean "slow down"; only the class says which one the magnet can lift.
`cls` itself is diagnostic only — FR-3 collapses the taxonomy to one class and the names go
away, so nothing downstream may branch on it.

**Capture runs on its own daemon thread.** The robot's loop is never blocked by a 20 ms
frame grab, and a multi-second routine does not leave a backlog of stale frames behind it.
`age` is how old the current targets are; the robot decides what is too old. A thread
failure is stored and re-raised from the next `latest()` or `zone_blocked()` — a dead
camera must not read as "no debris, keep patrolling".

Install it into the Pi's **system** interpreter, which is where picamera2 and
`hailo_platform` live, from the wheel on the release:

```
sudo python3.11 -m pip install --break-system-packages --no-deps \
  https://github.com/Bthcorn/fod-robot-cv-poc/releases/download/v0.3.0/fod_vision-0.3.0-py3-none-any.whl
```

That is why base dependencies are `numpy` + `opencv-python` only and `requires-python` is
`>=3.11`. Both are already on the Pi via apt, which is what `--no-deps` protects: pip does
not recognise apt's cv2 as `opencv-python` and would stack a PyPI OpenCV and a newer numpy
on top of the ones every number was measured with. With the flag the install is the wheel
alone — and no torch. Nothing under `runtime/` imports `ultralytics` or
`yaml`; `fodcv/cli/camera_hailo.py` imports `Vision` like any other consumer, which is what
keeps the interface exercised by the tool that produced every number in `RESULT.md`.

### Cutting a release

The `.hef` is gitignored, so a release is the one place code and model meet: one tag
carries the wheel, the model bundle and their checksums, and "which model is on the
board" has an answer. From a clean `main`, with `gh` logged in:

```
NOTES=artifacts/arg-bolts-4-n-640/SHIPPING_640_conf0001_2026-09-06/README.txt \
  bash scripts/release.sh 0.3.0
```

The script bumps the version, runs the tests, builds the wheel, tars whatever
`paths.DEPLOY_HEF` points at (so the bundle cannot drift from the code) plus the
alternates in the script's `BUNDLES` list, proves each extracted bundle loads through
the wheel in a clean Python 3.11, and only then tags,
pushes and creates the GitHub release. Bundle layout and the Pi-side install are in
[`docs/INTEGRATION.md`](docs/INTEGRATION.md) §1–§2 — the one place they are written down.
GitHub Packages has no PyPI registry, so a Release asset is the publish target; `uv publish`
would only be needed for PyPI, which nothing here consumes.

Then on the board: `bash scripts/pi-smoke.sh v0.3.0` — installs from the release and asserts
the contract, the timing floor and a clean `detail()` record. Paste its last lines into the
release notes; it is the only check that sees HailoRT and the camera.

**Not `bench_int8_hailo_model/`.** That directory in this run holds the conf 0.001
build, which scores 0.0000 mAP50 -- RESULT.md §13. `DEPLOY_HEF` names the 0.0001
variant explicitly, and the script ships whatever it names.

## Export on the Mac, benchmark on the Pi

Not a convenience — a constraint. `litert-converter` ships **no aarch64 Linux wheel**, so `format=litert` is buildable only on Linux x86_64 and macOS, *never on the Pi itself*. Since PRD v3 AC-3 judges the deployed runtime against the CPU alternatives and FR-1 keeps TFLite among them, exporting on the Pi would have silently deleted a required comparison runtime from the results. Inference is fine on the Pi — `ai-edge-litert` publishes aarch64 wheels with the XNNPACK runtime.

So `export.py` builds every artifact on the Mac and writes `artifacts/<run-id>/exports.json`; `bench_pi.py` reads that manifest and reuses the artifacts, exporting locally only when one is missing.

```
uv run fodcv-export --run poc-v2-480 --imgsz 480 --precisions fp32 fp16 int8
rsync -a artifacts/poc-v2-480/ ai@raspberrypi.local:fod-robot-cv-poc/artifacts/poc-v2-480/
```

**Export every precision you intend to benchmark, and re-rsync after every export.** An artifact missing from the board is not silent, but it does cost a sweep: the Pi falls back to local export, which has no `pnnx` (NCNN FP16), no `onnx` (MNN/ONNX), and deliberately no INT8 calibration set — so those cells fail rather than producing a flattering number. Each row's `artifact` column records `reused` vs `exported`; anything but `reused` on the Pi means the rsync missed.

Manifest paths are stored **relative to `exports.json`**, and the shipped `eval/data.yaml` omits `path:` so Ultralytics resolves the splits against the yaml's own directory. The run directory therefore works at whatever absolute path it lands on. (`path: .` would *not* work — "." exists, so Ultralytics keeps it and resolves against the current working directory.) `artifacts/<run-id>/eval/` also carries the val split, so the Pi scores mAP without a copy of `data/`, and the eval set is pinned to the run it belongs to.

### Compiling the Hailo `.hef`

Buildable neither on the Pi nor on the Mac: the Dataflow Compiler is x86-64 Linux only, with no aarch64 or macOS build. So it runs where the training already does — a rented pod, WSL2, or any Linux box. Parameters go through the environment.

```
HEF_RUN=arg-bolts-4-n-640 HEF_DATASET=arg-bolts-4 HEF_IMGSZ=640 \
  bash hailo-compile/hailo-compile.sh
```

Every `HEF_*` variable is optional: unset, it falls through to the Python-side default (`paths.CURRENT_RUN`, `matrix.IMGSZ`, `matrix.FMT_EXTRA_ARGS`), so there is one place a default lives. `HEF_GPU=1` runs the quantization-aware fine-tuning step on an NVIDIA card — the slow part — and needs a real CUDA driver, which on Windows means the NVIDIA **WSL**-CUDA driver on the host, nothing inside WSL. Read the `tf.config.list_physical_devices('GPU')` line the script prints: an empty list is a silent CPU fallback, which succeeds but costs 26–86 min on that step.

From Windows, `hailo-compile/hailo-compile.ps1` passes the same variables into the default WSL distro and runs the script there. Requires WSL2 with Ubuntu 22.04.

The Dataflow Compiler wheel is not on PyPI and Hailo's Developer Zone is login-gated, so nothing can fetch it automatically. Point `HEF_WHEEL` at a downloaded wheel, or drop it in `~/.cache/hailo-compile/` or `~/Downloads/` and the script finds it. Set `HEF_WHEEL_URL` to your own mirror instead and it downloads once, cached in `~/.cache/hailo-compile/`, verified against `HEF_WHEEL_SHA256` — which defaults to the sha256 of the 3.34.0 wheel these results were built with. A mismatch aborts before install. No mirror URL is committed: the DFC is proprietary and this repo is public.

End-to-end runbook for a rented box, dataset through `.hef`: [`docs/autorun-runpod-e2e.md`](docs/autorun-runpod-e2e.md).

Compile time scales with the calibration set — quantization-aware fine-tuning runs four epochs over it. 510 images ≈ 26 min CPU-only; 2,550 ≈ 86 min. `HEF_GPU=1` is what those numbers are worth paying to avoid.

`--conf` is compiled into the `.hef` and on the Pi acts as a **floor** that inference can only filter above. The matrix default is 0.0001, low enough to keep a benchmark row's tail and comparable to the host-NMS backends. It is not the filter its name implies — at 640 a 0.001 floor scores 0.0000 mAP50 on the same weights (RESULT.md §13) — so do not raise it for a deploy build; filter host-side with `--conf` instead. Verify the result on the board with `hailortcli parse-hef <best.hef>` — it prints the architecture, the score threshold and the class count.

## Run protocol on the Pi

```
uv run fodcv-bench --run poc-v2-480 --dataset fod-a-3k --imgsz 480 \
  --formats ncnn litert mnn onnx openvino hailo --precisions fp32 fp16 int8 \
  --threads 4 --cooldown 120 --temp-target 66
```

Variants: `taskset -c 0-1 ... --threads 2 --no-val` for the two-core CPU-contention measurement, and `--formats hailo --precisions int8 --soak 600 --no-val` for sustained load. Results land in `runs/bench_pi/results.csv` + `conditions.txt` — **copy both to a descriptive name before the next run overwrites them.**

Active Cooler on for everything. `taskset` is needed as well as `--threads` because `OMP_NUM_THREADS` reaches ONNX/OpenVINO/NCNN but not the LiteRT interpreter; pinning cores constrains all backends identically.

**Five things must be right or the ranking is fiction.** All five were learned the hard way.

1. **`--cooldown 120 --temp-target 66`.** Without it, cells run back-to-back on a warming board and position in the loop outweighs runtime. The first Pi run went 61 → 80 °C and the drift control fired at **+20.3%**.
2. **Governor pinned to `performance`.** The Pi 5 defaults to `ondemand`, idling the A76 at 1.5–1.6 GHz against a 2.4 GHz max. **`cpupower` is not installed on this board** — write the sysfs nodes directly, and note it resets on reboot:
   ```
   for c in /sys/devices/system/cpu/cpu[0-3]/cpufreq/scaling_governor; do
     echo performance | sudo tee $c >/dev/null; done
   ```
3. **No desktop session.** It silently taxes every number and nothing in `conditions.txt` catches it — the governor is right, `throttled` is `0x0`, drift is in band, and the numbers are still wrong. `sudo systemctl stop lightdm` (restart with `start`), or check `ps -eo pcpu,comm --sort=-pcpu` first.
4. **A CPU format first in `--formats`.** The drift control re-runs the *first* ok cell; with `hailo` leading it reported −11% twice, which is the accelerator's own warm-up rather than the board's drift.
5. **`uv` is not on `PATH` in a non-interactive `ssh`.** Use `~/.local/bin/uv`, or the whole command dies with `uv: command not found` after the redirect has already swallowed it.

Every row records `threads`, `temp_start_c`, `temp_end_c`, `throttled`, `power_w` and the preprocess/inference/postprocess split; `conditions.txt` records governor, clock, affinity, dataset, imgsz and drift. **Check `conditions.txt` before trusting any sweep** — a run failing any of the above gets re-run, not footnoted.

### Live camera on the Pi

```
fodcv-hailo-camera --preview --frames 0 --zoom 1.0
```

Run with the **system** interpreter, not the project venv: `python3-picamera2` is an apt package built against Python 3.11 and the venv is 3.12 — a different C ABI, so `import libcamera` fails there no matter what pip does. System 3.11 already carries picamera2, libcamera, `hailo_platform` and cv2. There is no torch or ultralytics in it; the `.hef` does NMS on-chip, so postprocess is a coordinate transform.

`--preview` needs `DISPLAY=:0`, which conflicts with rule 3 above — preview and benchmarking are different sessions. Keys: `q` quit, `+`/`-` sensor zoom, `[`/`]` confidence, `r` rotate, `f` refocus, `u` toggle the `unknown` class. `--focus` takes `auto` (default) or a distance in metres; the startup block prints the measured focus distance and the object size that sits at training scale there.

## Ping-pong ball models (SP2, 2026-12)

The robot now picks table tennis balls. Two models, one per public Roboflow export, never mixed, trained and compiled on one RunPod RTX 4090 (about $1.73 in all). The runbook, its budget and every failure met on the pod are in [`docs/pingpong-runpod-plan.md`](docs/pingpong-runpod-plan.md).

| Run | Trained on | mAP50 on pingpong-1-test | mAP50 on pingpong-2-test |
|---|---|---|---|
| stock `yolo11n.pt`, `--classes 32` | COCO | 0.346 | 0.44 |
| `pingpong-1-640` | pingpong-1, 22,931 images | **0.977** (recall 0.968) | **0.992** (recall 0.990) |
| `pingpong-2-640` | pingpong-2, 2,703 images | 0.858 (recall 0.854) | 0.978 (recall 0.980) |

Both: yolo11n, 640 px, 60 epochs, seed 0. Each has `artifacts/<run>/bench_int8_hailo_model/best.hef` (compiled with `HEF_CONF=0.0001`) and `run.json` with classes `{"0": "ball"}`. pingpong-1 wins on both test sets, so deploy it first. These are public photos: neither number says anything about our floor until scored on frames from the robot's camera, and the Pi timing is not measured yet.

```
uv run fodcv-prepare --dataset pingpong-1
uv run fodcv-train --dataset pingpong-1 --name pingpong-1-n-640 --set imgsz=640 --set epochs=60 --set batch=64 --set seed=0 --set patience=0
uv run fodcv-eval runs/pingpong-1-n-640/weights/best.pt --eval data/pingpong-1-test --imgsz 640
uv run fodcv-migrate --from runs/pingpong-1-n-640 --run pingpong-1-640 --dataset pingpong-1
HEF_RUN=pingpong-1-640 HEF_DATASET=pingpong-1 HEF_IMGSZ=640 HEF_CONF=0.0001 HEF_FRACTION=0.1 bash hailo-compile/hailo-compile.sh
```

## Out of scope

- Real dataset collection and hardware integration — still need the arena per PRD v3 §10.
- ~~**imgsz sweep.**~~ Resolved: 480 over 640 (see RESULT.md). FR-2 wants amending to `imgsz=480`.
- Benchmarking accelerators *other than* the Hailo-8 — the rest are neither on hand nor budgeted.
- End-to-end capture→serial latency (M-3): needs `picamera2` + the ESP32 in the loop. This benchmark supplies the *inference* term of that budget, not the total.
