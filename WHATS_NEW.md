# What's new in NAM-BOT

## 0.8.2

An integration release: the fork catches up with the original NAM-BOT's 0.8.0 and with nam-cpu-trainer v0.6.0, plus hardening fixes from the 1.0 audit.

### Captures at any sample rate

nam-cpu-trainer v0.6.0 trains at whatever sample rate the capture files carry — 44.1 kHz, 96 kHz, anything. NAM-BOT follows the installed trainer: on v0.6.0 and newer, capture validation and automatic latency alignment accept any rate as long as the input and output files share one; older trainers keep the classic 48 kHz rule, with the error message pointing at the update button.

### Exports keep the trainer's exact formatting

v0.6.0 writes `.nam` floats with a decimal point (`48000.0`) on purpose — some players' JSON parsers reject integer-written floats. NAM-BOT now splices its metadata into the trainer's file byte-exactly instead of re-serializing the model, so every export keeps the formatting the trainer guaranteed (both engines, final models and mid-run snapshots).

### Calmer under pressure

- A crash anywhere in the interface no longer white-screens the app: a recovery card offers a reload while training keeps running, and the report window gets the same guard.
- Back-to-back native jobs no longer briefly freeze every window while their output folder name is resolved, and the trainer version probe at launch is asynchronous.
- The second experimental Colab GPU is retired from the UI (Google declined every live request for one — an upstream 0.8.0 change); everything else about Colab keeps working.

### From upstream 0.8.0

Colab training shipped upstream, and this fork now carries their final polish for it: the GPU list shows what your account can request, the Colab intro sits beside the account row, Settings and preset short fields share one control width, and the dependency set picks up their security updates (Electron 42.11.18 among them). Note for this fork: Colab sign-in needs a Google OAuth client — release builds embed one when built with the `MAIN_VITE_COLAB_OAUTH_*` secrets, and local builds can point `NAM_BOT_COLAB_OAUTH_CLIENT_FILE` at a client JSON.

## 0.8.1

The fork's first public release: the 0.8.0 native training engine plus this refinement pass — live speed and time estimates while training, a trainer update hint in Settings, and fork-identity cleanup in the license and exported reports.

### Speed and time estimates while training

Job cards now show how fast training runs and roughly how much time remains. The native engine reads the per-epoch timing nam-cpu-trainer prints on every epoch line, and the Conda engine derives it from PyTorch Lightning's iteration rate — no configuration needed.

- The progress line under a running job reads like `32% of safety limit · 1.05 s/epoch · ≈ 16 min to safety limit`.
- The collapsed card summary gains **Speed** and **ETA** entries while a run is active.
- Auto-convergence runs count the estimate to the safety cap and say so, because convergence can stop the run earlier; hover the estimate for the explanation.

### Know when your trainer has an update

Settings → Backend now reads the installed nam-cpu-trainer version (a quick `--version` probe, no GPU check) and shows it beside the latest GitHub release. When a newer release exists, a hint next to **Download & Install** says so — updating never disturbs your saved tuning results.

### Reports that say where they came from

Exported training report images now end with `github.com/rafoooooooo/nam-bot · NAM-BOT 0.8.1`, so anyone looking at a shared image can trace the app build and repository behind it. Images exported by earlier builds keep their original footer; re-export from 0.8.1 to refresh one.

### License cleanup

The fork no longer adds a personal copyright line. LICENSE.md keeps Dave Otero's original MIT notice and releases this fork's changes under the same license, pointing to the fork repository instead of naming its owner. The About screen's license notice matches.

## 0.8.0

NAM-BOT gains a **native training engine** alongside the original Conda/PyTorch one — published together with the 0.8.1 refinement pass in the fork's first release. See the [changelog](CHANGELOG.md) for individual fixes and the [README](README.md) to get started.

### A training engine with no Conda, Python, or PyTorch

Set **Training Engine** in Settings → Backend to **nam-cpu-trainer** and press **Download & Install**: the app fetches the official native trainer for your system, verifies it, and you are ready to train on the CPU (SIMD, all physical cores) or a Vulkan GPU. Everything you know from NAM-BOT keeps working — the queue, presets, auto latency alignment, live ESR charts, auto-convergence stopping, mid-run export, and reports.

- **One-click setup**: no Conda environment, no pip, no PyTorch builds. The Setup Guide's new "Native engine (easiest)" section walks the whole path.
- **Tune for this computer**: about 20 seconds of measurements (trainer 0.5.0+) that let Auto device mode pick the faster of CPU or GPU for each model size.
- **Per-size early stopping**: on trainer 0.5.0+, each model size stops itself once it settles, instead of training to the safety cap.
- **Smart about many-core CPUs**: the trainer pins one thread per physical core by default; hyper-threading rarely helps, and the CPU Threads setting lets you leave room for other work. The guides explain what to try.

![NAM-BOT Dashboard with active training and environment checks](docs/screenshots/dashboard.png)

*Screenshots show example sessions using recorded training curves.*

### Faster first models with A2 Lite

The new **A2 Lite** preset trains only the small 3-channel tier instead of the Full+Lite pair — much faster captures that are ideal for quick checks, pedals, and preamps. All the other packed presets remain, and switching engines never touches your job list.

### Both engines, side by side

Diagnostics, Settings, the Setup Guide, and the documentation now explain each engine separately: what each check inspects, what a repaired setup looks like, and when you still want the Conda engine (LSTM presets, experimental 12/20-channel tiers). About credits the original author and the GPL-3.0 nam-cpu-trainer project the app downloads on demand.

## 0.7.0

Since **0.6.0**, NAM-BOT has gained a redesigned workspace, larger packed models, and more control over training and exports. This overview includes the intervening 0.6.x updates. See the [changelog](CHANGELOG.md) for individual fixes and the [README](README.md) to get started.

### A redesigned desktop application

Jobs, Presets, Settings, Diagnostics, and Setup Guide now share compact layouts and consistent controls. Main actions stay visible as you scroll, and the status bar keeps training and environment status in view.

The retro look remains, with clearer typography, native window controls, and layouts that adapt to smaller windows and higher zoom. Windows commands are available from the menu button or **F10**; macOS uses the standard application menu.

![NAM-BOT's redesigned Dashboard and desktop workspace](docs/screenshots/dashboard.png)

*Screenshots show example sessions using recorded training curves.*

### Larger packed models and more room to experiment

**Heavy 12** and **Ultra 20** add wider submodels to the standard A2 pack. Each preset trains its tiers together and exports one packed `.nam` file.

| Preset | Submodels trained together |
| --- | --- |
| A2 Standard | Lite (3 channels), Full (8) |
| A2 Heavy 12 | Lite (3), Full (8), Heavy (12) |
| A2 Ultra 20 | Lite (3), Full (8), Heavy (12), Ultra (16), Mammoth (20) |

Larger tiers offer more capacity at the cost of training time, memory, and playback CPU. Compare ESR and listen to decide whether they improve your capture. The **Packed models** checklist lets you train a subset of packs with three or more tiers.

For a rough playback-cost comparison, **A2 Full is the 1× baseline**:

| Playback tier | Channels | Approx. relative playback cost |
| --- | ---: | ---: |
| A2 Lite | 3 | 0.3× |
| A2 Full | 8 | 1× |
| A2 Heavy | 12 | 2× |
| A2 Ultra | 16 | 4× |
| A2 Mammoth | 20 | 6× |
| A2 Colossal (custom pack) | 24 | 9× |
| A2 Leviathan (custom pack) | 28 | 12× |

Lite's 0.3× is inferred from [TONE3000's published NAM A2 figures](https://www.tone3000.com/guides/nam-a2-the-complete-guide#how-efficient-are-a2-full-and-a2-lite). Larger tiers use theoretical estimates; actual CPU ratios can differ substantially by player and hardware. Values apply to the selected playback tier. See [estimate details](docs/presets-system.md#tier-names-and-rough-compute-estimates).

Choose **Customize** to make your own recipe, including training and stopping defaults. The [Presets guide](docs/presets-system.md) covers editing, sharing, and larger custom packs.

### Auto convergence: finish when progress settles

**Auto convergence** saves the best validated model and advances the queue when every exported submodel meets the stopping threshold. Choose **Fast** for earlier finishes, **Balanced** for a longer wait, or **Obsessive** to pursue smaller improvements.

Bundled A2 presets have a 2,000-epoch maximum: Standard and Heavy 12 use Balanced; Ultra 20 uses Obsessive. Each job can override its preset. **Fixed epochs** remains available, and both modes show convergence feedback as training progresses.

See [training mode and convergence](docs/jobs-system.md#training-mode-and-convergence) for details.

### Save the best model while training continues—or finish early

Once a validated checkpoint is available:

| Action | Result |
| --- | --- |
| Save Snapshot | Export the best weights so far and keep training. |
| Stop → Save & stop | Export the best weights and finish the run. |
| Stop → Discard & stop | Stop without a new export; existing files remain. |

Each packed tier exports its own best checkpoint, even when those checkpoints come from different epochs. Save a snapshot, listen, and keep experimenting. See [exports and stop choices](docs/jobs-system.md#export-during-training-and-stop-choices).

### See how every submodel is learning

Expanded Jobs cards show a separate **ESR curve for each submodel**. ESR measures error against the reference recording; lower is better. View the whole run or recent epochs, pin a point, and show or hide individual curves.

Saved-model ESR reflects the best checkpoints, so it can differ from the latest graph point. Recorded chart history stays with finished runs across restarts.

![Training progress, packed-model ESR curves, and snapshot controls in Jobs](docs/screenshots/jobs.png)

### Share the results as well as the recipe

Export a **PNG summary** or an **interactive, offline HTML report** with training details, saved-model ESR, and the graph. Enable reports under **Model output → Training reports**, or choose **Save Report** on a finished job.

Reports keep the measurements from the export moment and omit private notes, terminal logs, and full local paths. Shared presets now carry their stopping settings too.

<details>
<summary>Example PNG training report</summary>

<img src="docs/screenshots/training-report.png" alt="A NAM-BOT training report showing saved-model ESR and the recorded training curves" />

</details>

Read more about [training reports](docs/jobs-system.md#branded-training-reports) and [preset sharing](docs/presets-system.md#preset-file-import--export).

### Other improvements you'll notice

- Automatic latency alignment for recognized NAM training signals, with manual adjustment available.
- A batch editor for shared job settings, plus draggable draft ordering.
- Job search, a configurable default preset, and live filename previews.
- Lifetime training totals on Dashboard and dismissible recent runs.
- Logs that stay where you scroll, with smoother handling during long runs.
- Optional Windows training notifications that open the relevant screen.
- Direct links to saved files and an optional model copy beside the capture audio.

### More reliable long-running sessions

Queued jobs retain their recipes, even if a preset changes. Resume pending jobs after a restart, recover drafts from backups, or create a new draft from a failed or stopped run.

Long batches keep sleep prevention active. A forced stop pauses the queue if the previous trainer's shutdown cannot be confirmed. macOS packaging also fixes a helper issue that could prevent training from starting.

### Moving from 0.6.0

- A2 requires NAM **0.13.0 or newer**. Run **Diagnostics → Re-check All** after changing the training environment.
- Existing jobs and templates keep their stopping settings; new jobs use the selected preset's defaults.
- Older jobs without chart history cannot reconstruct it. Snapshots require the updated training support and a validated checkpoint.
- Older Direct Python configurations migrate to Conda defaults. Check **Settings** and the [Setup Guide](docs/setup-guide.md) if affected.

Some frequencies remain absent from the station log. The switchboard has been listening after hours.
