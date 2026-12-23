// Maps NAM-BOT jobs and presets onto the nam-cpu-trainer command line.
//
// Flag names and value formats below were taken from nam-cpu-trainer's
// `--help` (see nam-train/CommandLine.h in mikeoliphant/nam-cpu-trainer).
// Flags that exist in every release since v0.4.0 are always passed:
//   -i/--input <input.wav>  -o/--output <output.wav>  -c/--channels <list>
//   -t/--threads <n>  -e/--epochs <n>  --train-section <start:end>
//   --validation-section <start:end>  -l/--loss <spec>  --lr <rate>
//   --lr-decay <factor>  --gpu  --cpu  --stop-file <path>
//   -m/--metadata <key=value>
// Passed only when the trainer is v0.5.0 or newer (see binary.ts):
//   --patience <epochs>: nam-cpu-trainer trains packed sizes one after
//     another, and its stop file ends the whole run while skipping remaining
//     sizes, so NAM-BOT's convergence monitor can only stop the run once the
//     LAST size converges. --patience stops each earlier size on its own
//     ("no new best validation ESR for N epochs"), which is what makes
//     auto-convergence work per model. Without it (v0.4.0), earlier sizes run
//     to their epoch cap.
// Not used on purpose:
//   --delay (v0.5.0+ only): NAM-BOT pre-aligns the WAV pair itself, and on
//     v0.5.0+ the trainer's default ("auto") measures ~0 on pre-aligned files
//     or leaves them as they are, so no flag is needed on any version.
// The trainer writes its .nam next to the -o file, with a .nam extension.

import type { AppSettings } from '../../types'
import { resolveJobConfigs } from '../../config/configBuilder'
import {
  buildNamMetadataPatch,
  getEffectiveJobEpochs,
  getPackedSubmodelsForPreset,
  isA2TrainingPreset,
  type JobPackedSubmodelSelection,
  type JobSpec,
  type TrainingPresetFile
} from '../../../shared/training'
import {
  CONVERGENCE_PATIENCE_EPOCHS,
  normalizeStoppingPolicyForTraining,
  type TrainingStoppingPolicy
} from '../../../shared/convergence'
import { supportsPatienceFlag } from './binary'

/** Channel widths nam-cpu-trainer can train (from --help: 1, 2, 3, 4, 8 and 16). */
export const NAM_CPU_TRAINER_SUPPORTED_CHANNELS = [1, 2, 3, 4, 8, 16] as const

export interface NamCpuTrainerSubmodelPlan {
  submodelIndex: number
  submodelName: string | null
  channels: number
}

export interface NamCpuTrainerPlan {
  /** Full argument vector for the trainer executable (without the binary path). */
  argv: string[]
  /** Channel list passed via -c, in training order. */
  channels: number[]
  /** True when more than one channel size is trained and packed into one .nam. */
  packed: boolean
  submodels: NamCpuTrainerSubmodelPlan[]
  /** Channel sizes requested by the preset/job that the trainer cannot train. */
  unsupportedChannelsDropped: number[]
  /** Epoch cap passed via --epochs, applied to each model size. */
  perModelEpochs: number
  /** perModelEpochs * submodel count: the run's total epoch budget. */
  totalPlannedEpochs: number
  /** Per-model patience epochs passed via --patience, when the trainer supports it. */
  patienceEpochs: number | null
  /** Trainer version the plan was built for (null when it could not be probed). */
  trainerVersion: string | null
  lossSpec: string
  learningRate: number
  learningRateDecay: number
  deviceRequested: 'auto' | 'gpu' | 'cpu'
  threads: number | null
  stopping: TrainingStoppingPolicy
  metadata: Record<string, unknown>
}

export interface NamCpuTrainerPathArgs {
  /** Aligned input WAV inside the job workspace. */
  inputWavPath: string
  /** Aligned output (capture) WAV the trainer reads; it writes the .nam beside it. */
  outputWavPath: string
  /** Stop file path; creating it stops training after the current epoch. */
  stopFilePath: string
}

export interface NamCpuTrainerPlanOptions {
  /** Trainer version (from --version); enables version-gated flags like --patience. */
  trainerVersion?: string | null
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isSelectedSubmodel(selections: JobPackedSubmodelSelection[] | undefined, submodelIndex: number, submodelName: string | null): boolean {
  if (!selections || selections.length === 0) {
    return true
  }
  return selections.some((selection) => selection.submodelIndex === submodelIndex && (
    selection.submodelName == null || submodelName == null || selection.submodelName === submodelName
  ))
}

/** Map a WaveNet channel width onto the nearest width the trainer supports (round down). */
export function mapWaveNetChannelsToTrainer(channels: number): number {
  const supported: number[] = [...NAM_CPU_TRAINER_SUPPORTED_CHANNELS]
  if (supported.includes(channels)) {
    return channels
  }
  const lower = supported.filter((candidate) => candidate <= channels)
  if (lower.length > 0) {
    return lower[lower.length - 1]
  }
  return supported[0]
}

function formatLossSpec(mrstftWeight: number): string {
  return mrstftWeight > 0 ? `mse:1,mrstft:${mrstftWeight}` : 'mse'
}

/** NAM A2 tier naming for a channel width, matching NAM-BOT's shared tiers. */
function a2TierNameForChannels(channels: number): string | null {
  if (channels <= 3) {
    return 'A2 Lite'
  }
  if (channels <= 8) {
    return 'A2 Full'
  }
  if (channels <= 12) {
    return 'A2 Heavy'
  }
  if (channels <= 16) {
    return 'A2 Ultra'
  }
  if (channels <= 20) {
    return 'A2 Mammoth'
  }
  return null
}

/** Display name for a submodel, e.g. "A2 Lite (3 ch)" for A2 presets. */
function submodelDisplayName(preset: TrainingPresetFile, submodelName: string | null, channels: number): string {
  if (isA2TrainingPreset(preset)) {
    const tier = a2TierNameForChannels(channels)
    if (tier) {
      return `${tier} (${channels} ch)`
    }
  }
  return submodelName ?? `channels_${channels}`
}

function resolvePackedChannels(job: JobSpec, preset: TrainingPresetFile): {
  submodels: NamCpuTrainerSubmodelPlan[]
  unsupportedChannelsDropped: number[]
} {
  const selections = job.trainingOverrides.packedSubmodels
  const presetSubmodels = getPackedSubmodelsForPreset(preset)
    .filter((submodel) => isSelectedSubmodel(selections, submodel.submodelIndex, submodel.submodelName ?? null))

  const supported = new Set<number>(NAM_CPU_TRAINER_SUPPORTED_CHANNELS)
  const submodels: NamCpuTrainerSubmodelPlan[] = []
  const unsupportedChannelsDropped: number[] = []

  for (const submodel of presetSubmodels) {
    if (submodel.channelCount == null || !Number.isFinite(submodel.channelCount)) {
      unsupportedChannelsDropped.push(NaN)
      continue
    }
    if (!supported.has(submodel.channelCount)) {
      unsupportedChannelsDropped.push(submodel.channelCount)
      continue
    }
    submodels.push({
      submodelIndex: submodel.submodelIndex,
      submodelName: submodelDisplayName(preset, submodel.submodelName ?? null, submodel.channelCount),
      channels: submodel.channelCount
    })
  }

  if (submodels.length === 0) {
    // Nothing usable after filtering: fall back to the trainer's default packed pair.
    submodels.push(
      { submodelIndex: 0, submodelName: 'channels_3', channels: 3 },
      { submodelIndex: 1, submodelName: 'channels_8', channels: 8 }
    )
  }

  return { submodels, unsupportedChannelsDropped }
}

function resolveWaveNetChannels(preset: TrainingPresetFile, expertNetConfig: Record<string, unknown> | null): {
  submodels: NamCpuTrainerSubmodelPlan[]
  unsupportedChannelsDropped: number[]
} {
  let channels = 16
  const layers = expertNetConfig && Array.isArray(expertNetConfig.layers_configs)
    ? expertNetConfig.layers_configs
    : null
  const firstLayer = layers && isRecord(layers[0]) ? layers[0] : null
  if (typeof firstLayer?.channels === 'number' && Number.isFinite(firstLayer.channels) && firstLayer.channels > 0) {
    channels = Math.round(firstLayer.channels)
  }

  const mapped = mapWaveNetChannelsToTrainer(channels)
  return {
    submodels: [{
      submodelIndex: 0,
      submodelName: submodelDisplayName(preset, null, mapped),
      channels: mapped
    }],
    unsupportedChannelsDropped: mapped === channels ? [] : [channels]
  }
}

/**
 * Build the nam-cpu-trainer command line for a NAM-BOT job.
 * Throws a user-facing Error for presets the trainer cannot run (LSTM, unknown nets).
 */
export function buildNamCpuTrainerPlan(
  job: JobSpec,
  preset: TrainingPresetFile,
  settings: AppSettings,
  paths: NamCpuTrainerPathArgs,
  options: NamCpuTrainerPlanOptions = {}
): NamCpuTrainerPlan {
  const modelFamily = preset.values.modelFamily
  if (modelFamily === 'LSTM') {
    throw new Error(
      'The nam-cpu-trainer backend does not support LSTM presets. Choose a WaveNet or A2 preset, or switch the training engine back to Conda / Python NAM in Settings.'
    )
  }

  const { modelConfig } = resolveJobConfigs(job, preset)
  const expertNet = isRecord(modelConfig.net) ? modelConfig.net : null
  const expertNetName = typeof expertNet?.name === 'string' ? expertNet.name : null
  if (expertNetName != null && expertNetName !== 'WaveNet' && expertNetName !== 'PackedWaveNet' && expertNetName !== 'LSTM') {
    throw new Error(
      `The nam-cpu-trainer backend cannot train the "${expertNetName}" architecture. Switch the preset or use the Conda / Python NAM engine.`
    )
  }
  if (expertNetName === 'LSTM') {
    throw new Error(
      'The nam-cpu-trainer backend does not support LSTM model configs. Switch the preset or use the Conda / Python NAM engine.'
    )
  }

  const packedA2 = isA2TrainingPreset(preset) && modelFamily === 'PackedWaveNet'
  const expertNetConfig = expertNet && isRecord(expertNet.config) ? expertNet.config : null
  const resolved = packedA2
    ? resolvePackedChannels(job, preset)
    : resolveWaveNetChannels(preset, expertNetConfig)

  const submodels = resolved.submodels
  const channels = submodels.map((submodel) => submodel.channels)
  const packed = channels.length > 1

  const stopping = normalizeStoppingPolicyForTraining(job.stopping ?? preset.stopping)
  const perModelEpochs = stopping.mode === 'convergence'
    ? (stopping.maxEpochs ?? preset.values.epochs)
    : Math.max(1, Math.round(getEffectiveJobEpochs(job, preset)))
  const totalPlannedEpochs = perModelEpochs * channels.length

  // Loss: the preset's MR-STFT weight, unless the expert model config overrides it.
  const expertLoss = isRecord(modelConfig.loss) ? modelConfig.loss : {}
  const expertMrstftWeight = typeof expertLoss.mrstft_weight === 'number' && Number.isFinite(expertLoss.mrstft_weight)
    ? expertLoss.mrstft_weight
    : null
  const mrstftWeight = expertMrstftWeight ?? (preset.values.fitMrstft ? preset.values.mrstftWeight : 0)
  const lossSpec = formatLossSpec(mrstftWeight > 0 ? mrstftWeight : 0)

  // Optimizer: mirror the conda learning config, where decay per epoch becomes
  // ExponentialLR gamma = 1 - learningRateDecay (nam-cpu-trainer's --lr-decay).
  const expertOptimizer = isRecord(modelConfig.optimizer) ? modelConfig.optimizer : {}
  const expertScheduler = isRecord(modelConfig.lr_scheduler) ? modelConfig.lr_scheduler : {}
  const expertSchedulerKwargs = isRecord(expertScheduler.kwargs) ? expertScheduler.kwargs : {}
  const learningRate = typeof expertOptimizer.lr === 'number' && Number.isFinite(expertOptimizer.lr) && expertOptimizer.lr > 0
    ? expertOptimizer.lr
    : preset.values.learningRate
  const decayGamma = typeof expertSchedulerKwargs.gamma === 'number' && Number.isFinite(expertSchedulerKwargs.gamma)
    ? expertSchedulerKwargs.gamma
    : Math.max(0, 1 - preset.values.learningRateDecay)
  const learningRateDecay = Math.min(1, Math.max(1e-9, decayGamma))

  // Data: NAM-BOT holds out the end of the capture for validation
  // (9 s for the standard input file, 10 s otherwise), matching the Conda path.
  const validationHoldoutSeconds = job.inputAudioIsDefault ? 9 : 10

  const metadata = buildNamMetadataPatch(job.metadata)
  const deviceRequested = settings.namCpuTrainerComputeDevice ?? 'auto'
  const threads = typeof settings.namCpuTrainerThreads === 'number' && settings.namCpuTrainerThreads > 0
    ? Math.round(settings.namCpuTrainerThreads)
    : null

  // Per-model auto-stopping for convergence runs, on trainers that have
  // --patience (v0.5.0+): the stop file can only end the whole packed run, so
  // earlier sizes rely on the trainer stopping themselves via patience.
  const trainerVersion = options.trainerVersion ?? null
  const patienceEpochs = stopping.mode === 'convergence' && supportsPatienceFlag(trainerVersion)
    ? CONVERGENCE_PATIENCE_EPOCHS[stopping.level]
    : null

  const argv: string[] = [
    '-i', paths.inputWavPath,
    '-o', paths.outputWavPath,
    '-c', channels.join(','),
    '-e', String(perModelEpochs),
    // Values may start with '-', so use the --option=value form the trainer splits itself.
    `--train-section=:-${validationHoldoutSeconds}`,
    `--validation-section=-${validationHoldoutSeconds}:`,
    // No --delay flag: it only exists in v0.5.0+ and is not needed. NAM-BOT
    // pre-aligns the WAV pair (see jobPreparation.ts), and v0.5.0+'s default
    // ("auto") leaves pre-aligned files as they are, so passing nothing is
    // correct on every nam-cpu-trainer release.
    '-l', lossSpec,
    '--lr', String(learningRate),
    '--lr-decay', String(learningRateDecay),
    '--stop-file', paths.stopFilePath
  ]

  if (patienceEpochs != null) {
    argv.push('--patience', String(patienceEpochs))
  }
  if (deviceRequested === 'gpu') {
    argv.push('--gpu')
  } else if (deviceRequested === 'cpu') {
    argv.push('--cpu')
  }
  if (threads != null) {
    argv.push('--threads', String(threads))
  }
  for (const [key, value] of Object.entries(metadata)) {
    argv.push('-m', `${key}=${typeof value === 'number' ? value : String(value)}`)
  }

  return {
    argv,
    channels,
    packed,
    submodels,
    unsupportedChannelsDropped: resolved.unsupportedChannelsDropped.filter((channels) => Number.isFinite(channels)),
    perModelEpochs,
    totalPlannedEpochs,
    patienceEpochs,
    trainerVersion,
    lossSpec,
    learningRate,
    learningRateDecay,
    deviceRequested,
    threads,
    stopping,
    metadata
  }
}

/** The data.json record for a nam-cpu-trainer run: kept for metadata and history parity. */
export function buildNamCpuTrainerDataConfig(job: JobSpec, resolvedDelaySamples: number): Record<string, unknown> {
  return {
    common: {
      x_path: job.inputAudioPath,
      y_path: job.outputAudioPath,
      delay: resolvedDelaySamples,
      allow_unequal_lengths: true
    }
  }
}

/** Informational model.json record describing the mapped architecture. */
export function buildNamCpuTrainerModelConfigRecord(plan: NamCpuTrainerPlan): Record<string, unknown> {
  return {
    trainer: 'nam-cpu-trainer',
    net: {
      name: plan.packed ? 'PackedWaveNet' : 'WaveNet',
      channels: plan.channels,
      activation: 'LeakyReLU'
    },
    loss: {
      val_loss: 'esr',
      ...(plan.lossSpec.includes('mrstft') ? { mrstft: plan.lossSpec } : {})
    }
  }
}

/** Informational learning.json record describing the mapped optimizer settings. */
export function buildNamCpuTrainerLearningConfigRecord(plan: NamCpuTrainerPlan, settings: AppSettings): Record<string, unknown> {
  return {
    trainer: {
      backend: 'nam-cpu-trainer',
      accelerator: plan.deviceRequested,
      ...(plan.threads != null ? { threads: plan.threads } : {}),
      max_epochs: plan.perModelEpochs,
      ...(plan.patienceEpochs != null ? { patience: plan.patienceEpochs } : {})
    },
    optimizer: {
      lr: plan.learningRate
    },
    lr_scheduler: {
      class: 'PerEpochDecay',
      kwargs: {
        decay: plan.learningRateDecay
      }
    },
    notes: [
      'Batch size, chunk length (ny) and weight decay have no nam-cpu-trainer equivalent and are not mapped.',
      ...(plan.patienceEpochs != null
        ? [`Per-model patience: ${plan.patienceEpochs} epochs without a new best validation ESR stop each packed size (--patience).`]
        : []),
      ...(settings.namCpuTrainerPath ? [`Executable: ${settings.namCpuTrainerPath}`] : [])
    ]
  }
}
