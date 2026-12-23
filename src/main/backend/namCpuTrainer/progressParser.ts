// Parses nam-cpu-trainer console output into structured progress updates.
//
// Line formats below come from the trainer's sources (ModelTrainer.h
// ReportEpoch() and NeuralCpuTrainer.cpp):
//   "Epoch  12: 1.05s LR: 0.00372 mse/mrstft: 0.00123456 esr: 0.00210223 *"
//   "=== 3 channels (model 1 of 2) ==="
//   "Best ESR: 0.00210223"
//   "Wrote packed model (3, 8 channels) to /path/model.nam"
//   "No improvement in 120 epochs (--patience 100): stopping, keeping the best epoch."
//   "WARNING: --tune hasn't been run on this computer."
// The epoch counter restarts for each model size in a packed run; the runner
// keeps the global numbering, this parser reports what the line itself says.

export interface TrainerEpochUpdate {
  kind: 'epoch'
  /** One-based epoch as printed by the trainer. */
  epoch: number
  /** Wall-clock seconds for the epoch. */
  epochSeconds: number | null
  learningRate: number | null
  /** Validation ESR: the trainer always scores epochs by validation ESR. */
  validationEsr: number | null
  /** Mean training loss as printed for the training loss term. */
  trainingLoss: number | null
  /** True when this epoch set a new best (the trailing "*" marker). */
  newBest: boolean
}

export interface TrainerSubmodelUpdate {
  kind: 'submodel'
  /** One-based index of the model size being trained ("model 1 of 2"). */
  submodelPosition: number
  totalSubmodels: number
  channels: number
}

export interface TrainerDeviceUpdate {
  kind: 'device'
  device: 'gpu' | 'cpu'
  detail: string
}

export interface TrainerCompletionUpdate {
  kind: 'complete'
  bestEsr: number | null
  /** Absolute path of the written model file when the trainer printed it. */
  modelPath: string | null
  stoppedEarly: boolean
  packed: boolean | null
  channels: string | null
}

export interface TrainerStopUpdate {
  kind: 'stopping'
  reason: 'stop-file' | 'ctrl-c' | 'patience'
  /** For patience: the epochs without improvement, as printed. */
  epochsWithoutImprovement: number | null
}

export interface TrainerNoticeUpdate {
  kind: 'notice'
  notice: 'tune-warning'
  detail: string
}

export type TrainerLineUpdate =
  | TrainerEpochUpdate
  | TrainerSubmodelUpdate
  | TrainerDeviceUpdate
  | TrainerCompletionUpdate
  | TrainerStopUpdate
  | TrainerNoticeUpdate

const EPOCH_LINE_PATTERN = /^Epoch\s+(\d+):\s+([0-9.]+)s\s+LR:\s+([0-9.eE+-]+)\s+(.+)$/
const SUBMODEL_LINE_PATTERN = /^===\s+(\d+)\s+channels\s+\(model\s+(\d+)\s+of\s+(\d+)\)\s+===$/
const BEST_ESR_PATTERN = /^Best ESR:\s+([0-9.eE+-]+)/
const WROTE_MODEL_PATTERN = /^Wrote\s+(?:packed\s+)?model\s+\(([^)]*)\)\s+to\s+(.+)$/
const GPU_TUNE_PATTERN = /^Training on the (GPU|CPU): (.+)$/
const GPU_FALLBACK_PATTERN = /^Not training on the GPU \((.*)\), so training on the CPU$/
const STOP_FILE_PATTERN = /^Found the stop file: stopping/
const CTRL_C_PATTERN = /^Stopping after the current epoch/
const PATIENCE_PATTERN = /^No improvement in (\d+) epochs \(--patience/
const TUNE_WARNING_PATTERN = /^WARNING: --tune hasn't been run/
const LOSS_PAIR_PATTERN = /([A-Za-z][A-Za-z0-9_\/+-]*):\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)/g

/** Parse a single cleaned console line. Returns null for lines without structure. */
export function parseTrainerLine(line: string): TrainerLineUpdate | null {
  const trimmed = line.trim()
  if (!trimmed) {
    return null
  }

  const submodelMatch = SUBMODEL_LINE_PATTERN.exec(trimmed)
  if (submodelMatch) {
    return {
      kind: 'submodel',
      channels: Number.parseInt(submodelMatch[1], 10),
      submodelPosition: Number.parseInt(submodelMatch[2], 10),
      totalSubmodels: Number.parseInt(submodelMatch[3], 10)
    }
  }

  const epochMatch = EPOCH_LINE_PATTERN.exec(trimmed)
  if (epochMatch) {
    const epoch = Number.parseInt(epochMatch[1], 10)
    const epochSeconds = Number.parseFloat(epochMatch[2])
    const learningRate = Number.parseFloat(epochMatch[3])
    const lossSection = epochMatch[4]
    const newBest = /\s\*$/.test(lossSection) || /\*$/.test(lossSection)
    const lossBody = lossSection.replace(/\s*\*$/, '')

    let trainingLoss: number | null = null
    let validationEsr: number | null = null
    const pairs: Array<{ name: string; value: number }> = []
    for (const match of lossBody.matchAll(LOSS_PAIR_PATTERN)) {
      pairs.push({ name: match[1].toLowerCase(), value: Number.parseFloat(match[2]) })
    }
    if (pairs.length > 0) {
      trainingLoss = pairs[0].value
      const esrPair = pairs.find((pair) => pair.name === 'esr')
      // The eval metric is always validation ESR; when the training loss is
      // itself ESR the trainer prints it once and that value is the score.
      validationEsr = esrPair ? esrPair.value : pairs[pairs.length - 1].value
    }

    return {
      kind: 'epoch',
      epoch,
      epochSeconds: Number.isFinite(epochSeconds) ? epochSeconds : null,
      learningRate: Number.isFinite(learningRate) ? learningRate : null,
      validationEsr: validationEsr != null && Number.isFinite(validationEsr) ? validationEsr : null,
      trainingLoss: trainingLoss != null && Number.isFinite(trainingLoss) ? trainingLoss : null,
      newBest
    }
  }

  const gpuTuneMatch = GPU_TUNE_PATTERN.exec(trimmed)
  if (gpuTuneMatch) {
    return {
      kind: 'device',
      device: gpuTuneMatch[1].toLowerCase() === 'gpu' ? 'gpu' : 'cpu',
      detail: trimmed
    }
  }

  const gpuFallbackMatch = GPU_FALLBACK_PATTERN.exec(trimmed)
  if (gpuFallbackMatch) {
    return { kind: 'device', device: 'cpu', detail: trimmed }
  }

  const bestEsrMatch = BEST_ESR_PATTERN.exec(trimmed)
  if (bestEsrMatch) {
    return { kind: 'complete', bestEsr: Number.parseFloat(bestEsrMatch[1]), modelPath: null, stoppedEarly: false, packed: null, channels: null }
  }

  const wroteMatch = WROTE_MODEL_PATTERN.exec(trimmed)
  if (wroteMatch) {
    return {
      kind: 'complete',
      bestEsr: null,
      modelPath: wroteMatch[2].trim(),
      stoppedEarly: false,
      packed: /^packed\s+model/i.test(wroteMatch[0]) || /,/.test(wroteMatch[1]),
      channels: wroteMatch[1].trim()
    }
  }

  if (STOP_FILE_PATTERN.test(trimmed)) {
    return { kind: 'stopping', reason: 'stop-file', epochsWithoutImprovement: null }
  }
  if (CTRL_C_PATTERN.test(trimmed)) {
    return { kind: 'stopping', reason: 'ctrl-c', epochsWithoutImprovement: null }
  }
  const patienceMatch = PATIENCE_PATTERN.exec(trimmed)
  if (patienceMatch) {
    const epochs = Number.parseInt(patienceMatch[1], 10)
    return {
      kind: 'stopping',
      reason: 'patience',
      epochsWithoutImprovement: Number.isFinite(epochs) ? epochs : null
    }
  }
  if (TUNE_WARNING_PATTERN.test(trimmed)) {
    return { kind: 'notice', notice: 'tune-warning', detail: trimmed }
  }

  return null
}

/**
 * Split a raw stdout/stderr chunk into complete lines. nam-cpu-trainer flushes
 * each epoch on its own line; progress and stop notices may arrive with either
 * "\n" or "\r" line breaks, so both are treated as terminators. Returns the
 * complete lines and the trailing partial line to carry into the next chunk.
 */
export function splitTrainerChunk(chunk: string, pending: string): { lines: string[]; pending: string } {
  const combined = pending + chunk
  const parts = combined.split(/\r\n|\r|\n/)
  const nextPending = parts.pop() ?? ''
  return { lines: parts, pending: nextPending }
}
