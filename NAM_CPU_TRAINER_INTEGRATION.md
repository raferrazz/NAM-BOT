# nam-cpu-trainer Integration Notes

Implementation notes for the nam-cpu-trainer training engine added to NAM-BOT.
User-facing documentation lives in [docs/nam-cpu-trainer-backend.md](docs/nam-cpu-trainer-backend.md).

## New modules

| Path | Purpose |
| --- | --- |
| `src/main/audio/wav.ts` | Pure Node WAV parse/write: 8/16/24/32-bit PCM + 32/64-bit IEEE float, canonical RIFF output, capture validation (mono; 48 kHz before trainer v0.6.0, any shared rate on v0.6.0+), sample-accurate alignment planning |
| `src/main/audio/latencyAnalysis.ts` | Pure Node latency analysis replacing the Python `nam.train.core._analyze_latency` probe: input version detection (v1/v2/v3), blip response search, recommended delay = measured − 1 (floored at 0), the same warning set |
| `src/main/backend/namCpuTrainer/cliMapper.ts` | Preset/job/settings → argv translation (see flag table below) |
| `src/main/backend/namCpuTrainer/progressParser.ts` | Line parser for the trainer's console output (epoch lines, packed submodel headers, device lines, completion and stop notices), plus a `\r`/`\n` chunk splitter |
| `src/main/backend/namCpuTrainer/convergenceMonitor.ts` | TypeScript port of the Python ConvergenceMonitor (`src/main/backend/convergence-script.ts`), adapted to the trainer's sequential per-model training; writes the same `convergence.json` shape |
| `src/main/backend/namCpuTrainer/binary.ts` | Binary discovery (PATH + standard install locations), `--version` / `--gpu-check` verification, minimum-version gate (0.4.0+), launch-time cached version probe (async `getNamCpuTrainerVersion` at job launch, enables `--patience` on v0.5.0+ and any-rate captures on v0.6.0+), backend validation, accelerator and launch diagnostics for the native engine |
| `src/main/backend/namCpuTrainer/tune.ts` | `--tune` runner: spawns `nam-cpu-trainer --tune` (v0.5.0+), streams its output line by line, parses the tuning report (per-size "Fastest:" choices, CPU/GPU/thread info, `tuning.json` save path; CPU-only machines get no "Fastest:" lines, so announced sizes default to CPU) |
| `src/main/backend/namCpuTrainer/backendSetup.ts` | Automatic "Download & Install": GitHub release lookup, platform asset selection (win-x64v3.zip / linux-x64v3.tgz / mac-arm64.tgz), streamed download with progress, system-`tar` extraction (PowerShell fallback on Windows), binary verification and old-version pruning |
| `src/main/backend/namCpuTrainer/jobPreparation.ts` | WAV validation + aligned pair generation in the workspace, timestamped run-directory creation, data/model/learning/stopping-policy JSON records |
| `src/main/backend/namCpuTrainer/runner.ts` | Process runner: spawn, stdout/stderr → terminal + parser, `esr-history.jsonl`, `packed_best.json`, `training-controls` protocol (ready/finish/export), `final-report-evidence.json`, `model.nam` placement, `--stop-file` graceful stop, cross-platform tree kill |

## Modified modules

| Path | Change |
| --- | --- |
| `src/main/types/index.ts` | `TrainingBackendKind`, `NamCpuTrainerComputeDevice`, four new `AppSettings` fields, binary check/discovery result types, new diagnostics issue codes |
| `src/main/persistence/settingsStore.ts` | Settings normalization for the new fields; first-run default to the native engine when the binary is discovered |
| `src/shared/backend-settings.ts` | Backend settings key includes the new engine fields (diagnostics invalidation) |
| `src/shared/training.ts` | `JobRuntimeState.trainerBackend` |
| `src/main/jobs/queueManager.ts` | `runJob` branches per engine (native preparation + `runNamCpuTrainer`), `assertTrainingRequirements` native path, TS latency analysis branch, `applyNativeTrainerProgress`, checkpoint summary accepts `packed_best.json` without `.ckpt` files, live-export gate for native runs, runtime normalization of `trainerBackend` |
| `src/main/backend/adapter.ts` | `validateBackend`, `inspectAcceleratorDiagnostics`, `inspectTrainingLaunchDiagnostics` delegate to the native checks when the engine is selected |
| `src/main/ipc/settings.ts` + `src/preload/index.ts` | `settings:discoverNamCpuTrainer`, `settings:verifyNamCpuTrainer`, `settings:chooseNamCpuTrainerPath`, `settings:getNamCpuTrainerReleaseInfo`, `settings:downloadNamCpuTrainer` (+ `settings:namCpuTrainerDownloadProgress` / `settings:namCpuTrainerInstalled` events), `settings:runNamCpuTrainerTune` (+ `settings:namCpuTrainerTuneOutput` live lines; blocked while a training job runs) |
| `src/renderer/state/store.ts` | Settings type mirror for the renderer |
| `src/renderer/features/settings/Settings.tsx` | Training Engine selector, executable path with Auto-detect/Browse/**Download & Install** (live progress), Test / Verify Binary (with too-old version warning), **Tune for this computer** (`--tune`, live output, per-size fastest summary), Compute Device, CPU Threads; Conda fields shown only for the Conda engine |
| `docs/`, `CHANGELOG.md` | New backend page, Settings page update, Unreleased changelog entry |

## CLI flag mapping

Verified against `nam-cpu-trainer --help` of the **v0.4.0 public release**
(the flag set every published release shares; see the version note below).
Only flags present in v0.4.0 and later are ever passed.

| NAM-BOT concept | nam-cpu-trainer flag | Value |
| --- | --- | --- |
| Aligned capture input | `-i` | `<workspace>/aligned_input.wav` |
| Aligned capture output (trainer reads it; writes the `.nam` beside it) | `-o` | `<workspace>/aligned_output.wav` → `aligned_output.nam`, moved by the runner to `<runDir>/model.nam` |
| A2 packed channels / single width | `-c` | `3,8` (default A2), filtered to supported widths {1,2,3,4,8,16}; single selection → e.g. `8` |
| Fixed epochs / convergence cap | `-e` | Job epochs (fixed) or policy `maxEpochs` (convergence), per model size |
| Training split | `--train-section` | `=:-9` (standard input file) or `=:-10` |
| Validation split | `--validation-section` | `=-9:` / `=-10:` |
| Latency | *(none)* | NAM-BOT aligns the WAVs itself; `--delay` exists only in v0.5.0+ and is deliberately not passed (v0.5.0's default leaves pre-aligned files as they are) |
| Loss | `-l` | `mse:1,mrstft:<weight>` when MR-STFT is enabled, else `mse` |
| Learning rate | `--lr` | Preset learning rate (0.004 default, same as the trainer) |
| LR decay per epoch | `--lr-decay` | `1 − learningRateDecay` (NAM's ExponentialLR gamma) |
| Graceful stop | `--stop-file` | `<workspace>/nam-cpu-trainer-stop.flag` |
| Per-size auto-stop (v0.5.0+) | `--patience` | Convergence runs only: level's patience epochs without a new best validation ESR (Fast 60 / Balanced 100 / Thorough 200); omitted on v0.4.0 and fixed-epoch runs |
| Compute device | `--gpu` / `--cpu` | From the Compute Device setting; Auto adds neither |
| CPU threads | `--threads` | From the CPU Threads setting (omitted when empty) |
| NAM metadata | `-m` (repeatable) | `name`, `modeled_by`, `gear_make`, `gear_model`, `gear_type`, `tone_type`, `input_level_dbu`, `output_level_dbu` from the job's metadata |

Verification-only flags used by Settings/Diagnostics: `--version` and
`--gpu-check` (no other options required for either).

**Version compatibility**: the minimum supported trainer is **0.4.0** (first
release with `--train-section` / `--validation-section`); binary verification
warns and backend validation fails below it. The base command line is the
flag intersection of v0.4.0 and v0.5.0. v0.5.0-only
additions are used when the launch-time version probe confirms the trainer:
`--patience` for per-model auto-stopping (see below); `--delay` is never
needed because NAM-BOT pre-aligns the WAV pair and v0.5.0's default leaves
pre-aligned files as they are. `--tune` is exposed as a Settings action, not
as part of training runs.

**v0.6.0 compatibility**: the trainer reads the capture's sample rate from
the WAV files and trains at it, so capture validation and the automatic
latency analyzer accept any rate (input and output must match) once the
probe confirms v0.6.0+; older trainers keep the 48 kHz rule. v0.6.0 also
writes `.nam` floats with a trailing decimal point ("48000.0", "1.0") on
purpose — some NAM players' JSON parsers reject integer-written floats —
so NAM-BOT splices its metadata into the trainer's file
(`src/main/jobs/namModelFile.ts`) instead of re-serializing it. `--tune`'s
default sweep shrank to the 3- and 8-channel sizes. No CLI flag the fork
passes changed between v0.5.0 and v0.6.0.

## Assumptions and deliberate non-mappings

- **Sequential packed training**: nam-cpu-trainer trains model sizes one after
  another (smallest first) instead of together, so epochs are counted globally
  (`submodel 1` epochs 1..N, then `submodel 2` at N+1..). ESR history, progress
  and the convergence monitor all use the global counter.
- **Early stopping is layered**. The convergence monitor evaluates the size
  currently training and stops the whole run through the stop file only when
  the **last** size qualifies (writing it earlier would skip untrained sizes).
  On trainers with `--patience` (v0.5.0+), every earlier size stops itself when
  its validation ESR stops improving for the level's patience window; that
  patience stop is a per-size event and does **not** end the run — the monitor
  keeps observing the remaining sizes, and a patience stop on the final size
  ends the run as an auto-convergence stop. (A patience stop once wrongly set
  the run-level stopping flag and froze monitoring for the rest of the run —
  the "0.00% recent improvement but it never stopped" bug.)
- **`--tune` results are per-computer**: the trainer saves `tuning.json` in its
  settings folder and consults it in Auto compute mode. NAM-BOT surfaces the
  trainer's startup tune warning as a run message and offers the ~20-second
  "Tune for this computer" action in Settings; tuning is refused while a
  training job runs so the timings stay meaningful.
- **Mid-run export finishes the run**: the trainer writes its model only when
  training ends, so an export request stops training at the end of the current
  epoch (keeping the best epoch) and publishes that model through the normal
  `training-controls/<id>/model.nam` protocol path.
- **Unsupported channel widths** (12, 20, … from the experimental A2 presets)
  are dropped with a warning; the run trains the remaining widths.
- **A1/WaveNet presets** map to the nearest supported width (16→16, 12→8, 8→8,
  4→4, 2→2, 1→1). The trainer always trains its A2-style WaveNet; the resulting
  `.nam` is an A2-family model rather than the original two-block A1 network.
- **Not mapped** (no trainer equivalent): batch size, chunk length (`ny`),
  weight decay, A1 pre-emphasis MR-STFT, LSTM architectures (rejected with a
  clear error), target normalization (the trainer always normalizes to
  −18 dBFS, which matches NAM-BOT's A2 default).
- **`--lr-decay` clamping**: values are clamped to (0, 1] as the trainer requires.
- **Latency detector thresholds** (no Python source to copy): response must be
  ≥ 0.001 amplitude and ≥ 2× the window's mean level; the two blips must agree
  within 2 samples; a match at the 0.5 s lookahead edge raises the same
  `matchesLookahead` warning the NAM analyzer uses.
- **Workspace files**: aligned WAVs stay in the job workspace alongside the
  other run records (there is no workspace auto-cleanup in NAM-BOT today).
- **`packed_best.json`** is synthesized from parsed progress (`checkpoint_path`
  is `null`) so the existing checkpoint-summary, best-ESR and filename-suffix
  features work without `.ckpt` files.

## Tests

Colocated vitest suites (the repository's unit-test location; `npm test`):

- `src/main/audio/wav.test.ts` — format round-trips, extra chunks, validation, alignment math
- `src/main/audio/latencyAnalysis.test.ts` — version detection, blip search, recommended delay, failure modes, the real bundled `resources/v3_0_0.wav`
- `src/main/backend/namCpuTrainer/cliMapper.test.ts` — flag generation for A2 packed/single, A1 widths, loss, LR, sections, device/threads, metadata, convergence, LSTM rejection
- `src/main/backend/namCpuTrainer/progressParser.test.ts` — real output line formats incl. `\r` handling
- `src/main/backend/namCpuTrainer/convergenceMonitor.test.ts` — monitor parity with the fixed shared rules
- `src/main/backend/namCpuTrainer/binary.test.ts` — discovery, verification (mock executable), minimum-version gate, backend validation with no Conda/Python present, launch diagnostics
- `src/main/backend/namCpuTrainer/backendSetup.test.ts` — release tag parsing, platform asset selection (incl. Intel-Mac absence and loose name fallback), version compare, and an end-to-end download: streamed fetch → tar extraction → binary verification → old-version pruning → second-run reuse (network stubbed, real tar)
- `src/main/backend/namCpuTrainer/runner.test.ts` — end-to-end runner integration against a mock trainer executable: artifact parity, controls, windowed convergence stop, the patience regression (monitoring continues after a per-size patience stop; the last size's patience stop ends the run), force kill
- `src/main/backend/namCpuTrainer/tune.test.ts` — tuning-report parsing (GPU report with per-size "Fastest:" choices, real CPU-only report format with no "Fastest:" lines, truncated reports) and the `--tune` runner against mock executables (success, nonzero exit, unconfigured binary)
- `src/main/backend/namCpuTrainer/smoke.realBinary.test.ts` — real-binary smoke test (skipped unless `NAM_CPU_TRAINER_SMOKE_BINARY` points at the executable): full pipeline over a synthetic 190 s capture, 3-epoch packed A2 run, `.nam` metadata verification. **Verified against a nam-cpu-trainer v0.4.0 binary built from the v0.4.0 tag** (CPU build): the exact mapped command line above was accepted, training ran to completion (exit 0) and produced a valid packed `.nam` with all metadata — while the previous `--delay`-bearing command line reproduces v0.4.0's `Commandline parse error: Unknown argument: --delay` on the same binary.
