// Job preparation for the nam-cpu-trainer backend: WAV validation, sample-
// accurate pre-alignment, run directory creation and the CLI plan.

import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'fs'
import { join } from 'path'
import log from 'electron-log/main'
import type { AppSettings } from '../../types'
import type { GeneratedConfigPaths } from '../../config/configBuilder'
import type { JobSpec, TrainingPresetFile } from '../../../shared/training'
import {
  buildWavBuffer,
  parseWavBuffer,
  planAlignment,
  sliceAlignedSamples,
  validateCapturePair,
  WavData,
  WavFormatError
} from '../../audio/wav'
import {
  buildNamCpuTrainerDataConfig,
  buildNamCpuTrainerLearningConfigRecord,
  buildNamCpuTrainerModelConfigRecord,
  buildNamCpuTrainerPlan,
  NamCpuTrainerPlan
} from './cliMapper'
import { probeNamCpuTrainerVersionSync, resolveNamCpuTrainerBinaryPath, supportsAnySampleRate } from './binary'
import { normalizeStoppingPolicyForTraining } from '../../../shared/convergence'

export const ALIGNED_INPUT_FILENAME = 'aligned_input.wav'
export const ALIGNED_OUTPUT_FILENAME = 'aligned_output.wav'
export const NAM_CPU_TRAINER_STOP_FILENAME = 'nam-cpu-trainer-stop.flag'

export interface NamCpuTrainerJobPreparation {
  plan: NamCpuTrainerPlan
  runDirectory: string
  alignedInputPath: string
  alignedOutputPath: string
  stopFilePath: string
  /** The capture WAV passed to -o; nam-cpu-trainer writes its .nam beside it. */
  trainerOutputWavPath: string
  /** Where the trainer's .nam is expected before the runner moves it into the run directory. */
  trainerModelPath: string
  configPaths: GeneratedConfigPaths
  /** Frame counts of the aligned pair. */
  alignedFrames: number
  warnings: string[]
}

function formatTimestampDirectory(date: Date): string {
  const pad = (value: number): string => String(value).padStart(2, '0')
  return [
    date.getFullYear(),
    pad(date.getMonth() + 1),
    pad(date.getDate()),
    pad(date.getHours()),
    pad(date.getMinutes()),
    pad(date.getSeconds())
  ].join('-')
}

/**
 * Create the run's output folder, named like the Python trainer's timestamped
 * directories so NAM-BOT's run-directory resolver finds it.
 *
 * Collisions between back-to-back runs resolve by waiting for the clock to
 * advance (the resolver matches strict second-resolution timestamp names),
 * with an awaited timer so the main thread never blocks.
 */
export async function createTrainerRunDirectory(outputRootDir: string): Promise<string> {
  if (!existsSync(outputRootDir)) {
    mkdirSync(outputRootDir, { recursive: true })
  }
  const sleepUntilNextSecond = (): Promise<void> => new Promise((resolve) => {
    setTimeout(resolve, 1100)
  })
  let name = formatTimestampDirectory(new Date())
  for (let attempt = 0; existsSync(join(outputRootDir, name)) && attempt < 3; attempt += 1) {
    await sleepUntilNextSecond()
    name = formatTimestampDirectory(new Date())
  }
  if (existsSync(join(outputRootDir, name))) {
    throw new Error(`The output folder already contains a run directory for this second: ${join(outputRootDir, name)}`)
  }
  const runDirectory = join(outputRootDir, name)
  mkdirSync(runDirectory, { recursive: true })
  return runDirectory
}

function readWavOrThrow(path: string, label: string): WavData {
  let wav: WavData
  try {
    wav = parseWavBuffer(readFileSync(path))
  } catch (error) {
    if (error instanceof WavFormatError) {
      throw new Error(`The ${label} audio could not be read: ${error.message}`)
    }
    throw new Error(`The ${label} audio could not be read: ${error instanceof Error ? error.message : String(error)}`)
  }
  return wav
}

/**
 * Validate the capture, write the aligned WAV pair into the workspace and lay
 * out every file the run needs. NAM-BOT applies the latency alignment itself,
 * here: the aligned files are written already lined up, and the trainer is
 * invoked without any delay flag (it has none before v0.5.0, and v0.5.0+'s
 * default leaves pre-aligned files as they are).
 *
 * The trainer version decides which captures are legal: v0.6.0 and newer
 * train at the capture's own sample rate, older ones need 48 kHz. Pass the
 * probed version through `options` when the caller already has it (the
 * queue manager probes once per run, off the main thread's hot path).
 */
export async function prepareNamCpuTrainerJob(
  job: JobSpec,
  preset: TrainingPresetFile,
  settings: AppSettings,
  workspaceDir: string,
  resolvedDelaySamples: number,
  options: { trainerVersion?: string | null } = {}
): Promise<NamCpuTrainerJobPreparation> {
  const warnings: string[] = []
  if (!existsSync(workspaceDir)) {
    mkdirSync(workspaceDir, { recursive: true })
  }

  const trainerVersion = options.trainerVersion !== undefined
    ? options.trainerVersion
    : probeNamCpuTrainerVersionSync(resolveNamCpuTrainerBinaryPath(settings))

  const input = readWavOrThrow(job.inputAudioPath, 'input')
  const output = readWavOrThrow(job.outputAudioPath, 'output')

  const validation = validateCapturePair(input, output, {
    sampleRatePolicy: supportsAnySampleRate(trainerVersion) ? 'any' : 'nam-only'
  })
  if (!validation.ok) {
    throw new Error(validation.errors.join(' '))
  }

  const alignment = planAlignment(input.frames, output.frames, resolvedDelaySamples)
  if (!alignment) {
    throw new Error(
      `A latency of ${resolvedDelaySamples} samples leaves no overlapping audio between the input and output files. ` +
      'Lower the latency, or record a longer capture.'
    )
  }

  const alignedInputPath = join(workspaceDir, ALIGNED_INPUT_FILENAME)
  const alignedOutputPath = join(workspaceDir, ALIGNED_OUTPUT_FILENAME)
  writeFileSync(alignedInputPath, buildWavBuffer(input, sliceAlignedSamples(input, alignment.inputStart, alignment.frames)))
  writeFileSync(alignedOutputPath, buildWavBuffer(output, sliceAlignedSamples(output, alignment.outputStart, alignment.frames)))

  const stopFilePath = join(workspaceDir, NAM_CPU_TRAINER_STOP_FILENAME)
  rmSync(stopFilePath, { force: true })

  const runDirectory = await createTrainerRunDirectory(job.outputRootDir)

  // The version was probed above so the capture's sample rate could be
  // checked against it; the plan reuses it for version-gated flags like
  // --patience. Without --patience, packed sizes that settled keep training
  // to their epoch cap, which is what made auto-convergence runs appear to
  // never stop.
  const plan = buildNamCpuTrainerPlan(job, preset, settings, {
    inputWavPath: alignedInputPath,
    outputWavPath: alignedOutputPath,
    stopFilePath
  }, { trainerVersion })

  if (plan.stopping.mode === 'convergence' && plan.patienceEpochs == null) {
    warnings.push(
      'This nam-cpu-trainer version does not support --patience (needs v0.5.0 or newer): every packed model size ' +
      'trains to its full epoch cap instead of stopping early once it settles. Update nam-cpu-trainer for faster auto-convergence runs.'
    )
  }

  if (plan.unsupportedChannelsDropped.length > 0) {
    warnings.push(
      `nam-cpu-trainer supports channel widths 1, 2, 3, 4, 8 and 16; the preset's ` +
      `${plan.unsupportedChannelsDropped.join(', ')} channel model(s) were skipped and this run trains ${plan.channels.join(', ')} channels.`
    )
  }

  const dataConfigPath = join(workspaceDir, 'data.json')
  const modelConfigPath = join(workspaceDir, 'model.json')
  const learningConfigPath = join(workspaceDir, 'learning.json')
  writeFileSync(dataConfigPath, JSON.stringify(buildNamCpuTrainerDataConfig(job, resolvedDelaySamples), null, 2), 'utf-8')
  writeFileSync(modelConfigPath, JSON.stringify(buildNamCpuTrainerModelConfigRecord(plan), null, 2), 'utf-8')
  writeFileSync(learningConfigPath, JSON.stringify(buildNamCpuTrainerLearningConfigRecord(plan, settings), null, 2), 'utf-8')
  writeFileSync(
    join(workspaceDir, 'stopping-policy.json'),
    JSON.stringify(normalizeStoppingPolicyForTraining(job.stopping ?? preset.stopping)),
    'utf-8'
  )

  log.info('Prepared nam-cpu-trainer job:', {
    runDirectory,
    channels: plan.channels,
    epochs: plan.perModelEpochs,
    delay: resolvedDelaySamples,
    alignedFrames: alignment.frames
  })

  return {
    plan,
    runDirectory,
    alignedInputPath,
    alignedOutputPath,
    stopFilePath,
    trainerOutputWavPath: alignedOutputPath,
    trainerModelPath: alignedOutputPath.replace(/\.wav$/i, '.nam'),
    configPaths: { dataConfig: dataConfigPath, modelConfig: modelConfigPath, learningConfig: learningConfigPath },
    alignedFrames: alignment.frames,
    warnings
  }
}
