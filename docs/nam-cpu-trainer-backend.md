# nam-cpu-trainer Backend

NAM-BOT can train with [nam-cpu-trainer](https://github.com/mikeoliphant/nam-cpu-trainer),
Mike Oliphant's single-executable native trainer, instead of the Conda/Python
neural-amp-modeler environment. The native engine trains on the CPU (SIMD,
all cores) or on a Vulkan GPU, needs **no Conda, Python or PyTorch**, and
produces standard `.nam` models.

Everything in NAM-BOT works the same on both engines: the job queue, presets,
auto latency alignment, live validation-ESR charts, convergence early stopping,
mid-run model export, `.nam` metadata tagging, and HTML/image reports.

## Selecting the engine

1. Open **Settings → Backend**.
2. Set **Training Engine** to **nam-cpu-trainer (native CPU / Vulkan GPU)**.
3. Point **nam-cpu-trainer Executable Path** at the trainer. **Auto-detect**
   looks on `PATH` and in the standard install locations; **Browse** opens a
   file picker; **Download & Install** fetches the latest official release
   automatically (see below). Leave it empty to keep using whatever
   Auto-detect finds.
4. Press **Test / Verify Binary**. NAM-BOT runs `nam-cpu-trainer --version`
   and its GPU-vs-CPU check, and reports the version plus whether Vulkan GPU
   training is available. Independently of that button, Settings also reads
   the installed version quietly (a `--version` probe only) and shows it next
   to the latest GitHub release, highlighting when **Download & Install**
   would update your trainer.
5. Choose a **Compute Device** (Auto / Vulkan GPU / CPU) and optionally a
   **CPU Threads** limit, then press **Validate Backend**.
6. On nam-cpu-trainer **0.5.0 or newer**, press **Tune for this computer**
   once after installing or updating (see below).

On a fresh install, NAM-BOT defaults to the nam-cpu-trainer engine when it
finds the binary on the system. Existing installations keep the Conda engine
until you switch.

NAM-BOT needs nam-cpu-trainer **0.4.0 or newer** (it uses the
`--train-section` / `--validation-section` options). Older binaries are
rejected by backend validation with an upgrade suggestion.

## Automatic download (Download & Install)

The **Download & Install** button in Settings fetches the newest published
[nam-cpu-trainer release](https://github.com/mikeoliphant/nam-cpu-trainer/releases)
for your system straight from GitHub:

- **Windows x64**: the `win-x64v3.zip` archive (unpacked with the system
  `tar`, falling back to PowerShell's `Expand-Archive`).
- **Linux x64**: the `linux-x64v3.tgz` archive.
- **macOS (Apple Silicon)**: the `mac-arm64.tgz` archive. Intel Macs have no
  prebuilt upstream release; build from source instead.

The archive lands in NAM-BOT's own cache folder
(`<app data>/backend-cache/nam-cpu-trainer/<version>/`), the binary is made
executable, verified with `--version`, and the executable path setting is
pointed at it — no further clicks. Progress (download percentage, unpacking,
verification) is shown live in Settings, and previously downloaded versions
are cleaned up so only the newest stays. Clicking the button again reuses the
already-installed version without re-downloading.

nam-cpu-trainer is GPL-3.0-licensed software by Mike Oliphant. Because NAM-BOT
(MIT) only downloads it to your machine on demand and never bundles or
redistributes it, the two programs remain separate works — the same arrangement
as installing it yourself from the releases page.

## Tuning for your computer (Tune for this computer)

nam-cpu-trainer 0.5.0+ can measure which device trains each model size fastest (v0.6.0's default sweep covers the 3- and 8-channel sizes)
on your exact hardware: about 20 seconds of CPU and GPU timings whose results
are saved to `tuning.json` in the trainer's settings folder. With the Compute
Device set to **Auto**, later training runs read those results and pick the
fastest device per model size automatically.

Press **Tune for this computer** in Settings → Backend to run it. NAM-BOT
streams the tuning report live, then summarizes the fastest device per size
(for example `3 ch: GPU, 8 ch: GPU, 16 ch: CPU`). Run it once after installing
or updating the trainer, after a GPU driver update, or whenever you change the
CPU Threads setting — stale results are ignored by the trainer. Tuning is
refused while a training job is running, so the timings are measured on an
idle computer. If a training run starts without tuning results, its log shows
the trainer's warning with a reminder to run it.

## Performance and CPU threads

nam-cpu-trainer parallelizes training with one worker thread per CPU core, each pinned to its own **physical** core, and overlaps validation on the remaining threads. By default it uses every physical core, which is usually the fastest choice for this SIMD-heavy workload.

- **Hyper-threading (SMT) rarely helps here.** A 14-core / 28-thread CPU trains 14 threads by default — the extra logical cores share the same SIMD units and caches, so raising the count to 28 seldom speeds training up and can slow it down.
- **Leave CPU Threads empty for maximum speed.** Set a number only to keep cores free for other work (a DAW, a browser) while training, or to experiment on your own machine — try your physical-core count and a couple of values below it and compare the live speed shown on the job card or the per-epoch seconds printed in the run's terminal log.
- **A Vulkan GPU can beat the CPU** on larger model sizes. With **Tune for this computer** results saved and Compute Device on **Auto**, each model size trains on whichever was measured faster, and the CPU still handles validation.
- **Speed and ETA are live while training.** NAM-BOT turns the per-epoch timing the trainer prints (`Epoch 12: 1.05s ...`) into a rolling seconds-per-epoch estimate and a time-to-finish estimate on the job card. Auto-convergence runs label the estimate as the time to the safety cap, because convergence can stop the run sooner.

Speedups to the training math itself (wider SIMD dispatch, different batch layouts, thread-count tuning sweeps in `--tune`) belong to the [nam-cpu-trainer project](https://github.com/mikeoliphant/nam-cpu-trainer); NAM-BOT passes your choices through with `--threads` and shows the results.

## How jobs map onto the trainer

NAM-BOT's queue manager still owns the run; the native engine is a drop-in
trainer process:

- **Audio**: the capture pair is validated (mono; 48 kHz on trainers before v0.6.0, the capture's own rate on v0.6.0+) and sample-aligned
  in NAM-BOT itself before training — no Python involved. The aligned files
  (`aligned_input.wav` / `aligned_output.wav`) are written to the job's
  workspace and passed to the trainer as they are: no `--delay` flag is
  passed, which works on every release (v0.4.0 has no such option; v0.5.0's
  default leaves pre-aligned files untouched).
- **Presets**: A2 packed presets train every supported channel size packed
  into one model (`-c 3,8` by default, exactly like the official A2 file);
  the **A2 Lite** preset trains only the 3-channel tier for much faster
  runs; selecting a single submodel on a multi-tier preset trains a plain
  single model. WaveNet (A1)
  presets map to the trainer's nearest supported channel width. LSTM presets
  are not supported by this engine and fail with a clear message — use the
  Conda engine for those.
- **Loss**: `fitMrstft` presets map to the trainer's default
  `mse:1,mrstft:<weight>` loss; otherwise plain `mse`. The best epoch is
  always chosen by validation ESR.
- **Epochs and stopping**: fixed-epoch jobs pass their target per model size.
  Convergence mode (Fast/Balanced/Obsessive) uses NAM-BOT's own convergence
  monitor — the same fixed rules as the Conda engine — and stops the trainer
  at a safe boundary once every model size has settled. On nam-cpu-trainer
  0.5.0+ each model size also stops itself early through `--patience`
  (60/100/200 epochs without a new best validation ESR for
  Fast/Balanced/Obsessive), so a size that has settled does not keep training
  to the safety cap; the epoch limit you set is only the cap, not the target.
- **Sections**: the capture's last 9 s (standard input file) or 10 s is held
  out for validation, matching the Conda engine's split.
- **Device**: the Compute Device setting maps to `--gpu` / `--cpu` / automatic
  selection; CPU Threads maps to `--threads`.

## Artifacts and parity

A native run writes the same files the app expects from a Conda run:

| Artifact | Meaning |
| --- | --- |
| `<output>/<timestamp>/model.nam` | The trained model, renamed by NAM-BOT like any final model |
| `<output>/<timestamp>/packed_best.json` | Best validation ESR and best epoch per model size |
| `<workspace>/esr-history.jsonl` | Live validation-ESR history for the charts |
| `<workspace>/training-controls/` | Live export / finish protocol |
| `<workspace>/final-report-evidence.json` | Report statistics |
| `<workspace>/data.json`, `model.json`, `learning.json`, `stopping-policy.json` | Records of what was run |

Two behavioral differences are inherent to the native trainer and are
announced in the run log when they happen:

- **Model sizes train one after another** (smallest first), so a packed A2
  model's submodels finish at different times instead of together.
- **Mid-run export finishes the run**: nam-cpu-trainer only writes its model
  file when training ends, so "Save model now" stops training at the end of
  the current epoch (keeping the best epoch) and publishes that model.

## Unsupported preset features

The native engine has no equivalent for LSTM architectures, batch size, chunk
length (ny), weight decay, or A1 pre-emphasis MR-STFT; those preset values are
ignored (recorded in the run's `learning.json`). A2 channel sizes beyond the
trainer's supported widths (1, 2, 3, 4, 8, 16 — e.g. the 12- and 20-channel
experimental tiers) are skipped with a warning, and the run trains the
remaining sizes.

## Diagnostics

With the native engine selected, the Conda/Python/NAM checks in Settings and
Diagnostics become informational ("not required") and never block queueing.
Backend validation instead checks that the trainer binary exists, is
executable, and answers `--version`. The accelerator diagnostic runs the
trainer's own GPU check, and the launch diagnostic verifies the binary, its
`--version` response, and that the workspace folder is writable.
