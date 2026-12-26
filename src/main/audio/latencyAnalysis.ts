// Pure TypeScript latency analysis for the nam-cpu-trainer backend.
//
// The Conda backend asks Python NAM's `core._analyze_latency` to measure the
// capture delay. nam-cpu-trainer mode must not require Python, so this module
// reproduces the important parts of that analysis in Node: detect the NAM input
// file version, find the response to the file's reference blips in the capture,
// and recommend a sample delay that NAM-BOT applies by pre-aligning the WAV
// pair before training.

import { readFileSync } from 'fs'
import { parseWavBuffer, NAM_SAMPLE_RATE, WavData, WavFormatError } from './wav'

export interface LatencyAnalysisWarnings {
  matchesLookahead: boolean
  disagreementTooHigh: boolean
  notDetected: boolean
}

export interface LatencyAnalysisResult {
  ok: boolean
  recommendedLatency: number | null
  inputVersion: string | null
  strongInputMatch: boolean | null
  warnings: LatencyAnalysisWarnings | null
  delays: number[]
  errorMessage: string | null
  output: string
}

/** NAM reference signals live this many seconds before the training region. */
const V3_BLIP_TIMES_SECONDS = [10.5, 11.5]
/** The longest capture delay the blip analysis can measure, in seconds. */
const BLIP_LOOKAHEAD_SECONDS = 0.5
/** Allow a small negative delay (pre-ringing, ahead-of-input captures). */
const BLIP_LOOKBEHIND_SAMPLES = 48
/** A blip response must be at least this strong to count as detected. */
const MIN_BLIP_RESPONSE = 1e-3
/** The blip response must stand out from the surrounding level by this factor. */
const BLIP_PROMINENCE = 2
/** The two blip delays must agree within this many samples. */
const BLIP_AGREEMENT_SAMPLES = 2
/** A reference blip/spike in the input must be at least this tall. */
const INPUT_SPIKE_LEVEL = 0.5

function createFailed(errorMessage: string, output = ''): LatencyAnalysisResult {
  return {
    ok: false,
    recommendedLatency: null,
    inputVersion: null,
    strongInputMatch: null,
    warnings: null,
    delays: [],
    errorMessage,
    output
  }
}

function isSpike(samples: Float32Array, index: number): boolean {
  const value = Math.abs(samples[index] ?? 0)
  if (value < INPUT_SPIKE_LEVEL) {
    return false
  }
  const after = Math.abs(samples[index + 1] ?? 0)
  return after < value * 0.5
}

function findSpikeNear(samples: Float32Array, center: number, toleranceSamples: number): number | null {
  const start = Math.max(0, center - toleranceSamples)
  const end = Math.min(samples.length, center + toleranceSamples + 1)
  for (let index = start; index < end; index += 1) {
    if (isSpike(samples, index)) {
      return index
    }
  }
  return null
}

export type InputVersion = 'v1.0.0' | 'v2.0.0' | 'v3.0.0' | null

/** Detect which NAM standard input file this is, from its reference signals. */
export function detectInputVersion(input: WavData): { version: InputVersion; strongMatch: boolean; blipPositions: number[] } {
  const samples = input.samples
  if (samples.length === 0) {
    return { version: null, strongMatch: false, blipPositions: [] }
  }

  // v3: two blips at 10.5 s and 11.5 s (the current standard input file).
  const v3Blips = V3_BLIP_TIMES_SECONDS.map((seconds) => Math.round(seconds * input.sampleRate))
  const v3Found = v3Blips.map((position) => findSpikeNear(samples, position, Math.round(0.25 * input.sampleRate)))
  if (v3Found.every((position) => position != null)) {
    return { version: 'v3.0.0', strongMatch: true, blipPositions: v3Found as number[] }
  }

  // v1/v2: a single-sample spike at the very start (v2 adds one at the end).
  if (isSpike(samples, 0)) {
    const endSpike = isSpike(samples, samples.length - 1)
    return {
      version: endSpike ? 'v2.0.0' : 'v1.0.0',
      strongMatch: true,
      blipPositions: [0]
    }
  }

  return { version: null, strongMatch: false, blipPositions: [] }
}

interface BlipDelayMeasurement {
  delay: number | null
  unclear: boolean
  matchesLookahead: boolean
}

/** Find the strongest response in the capture window that follows a reference blip. */
export function measureBlipDelay(output: WavData, blipPosition: number, lookaheadSamples: number): BlipDelayMeasurement {
  const samples = output.samples
  const windowStart = Math.max(0, blipPosition - BLIP_LOOKBEHIND_SAMPLES)
  const windowEnd = Math.min(samples.length, blipPosition + lookaheadSamples)
  if (windowEnd <= windowStart) {
    return { delay: null, unclear: true, matchesLookahead: false }
  }

  let peakIndex = -1
  let peakValue = 0
  let absoluteSum = 0
  for (let index = windowStart; index < windowEnd; index += 1) {
    const value = Math.abs(samples[index])
    absoluteSum += value
    if (value > peakValue) {
      peakValue = value
      peakIndex = index
    }
  }

  if (peakIndex < 0 || peakValue < MIN_BLIP_RESPONSE) {
    return { delay: null, unclear: true, matchesLookahead: false }
  }

  const windowMean = absoluteSum / (windowEnd - windowStart)
  if (windowMean > 0 && peakValue < windowMean * BLIP_PROMINENCE) {
    return { delay: null, unclear: true, matchesLookahead: false }
  }

  return {
    delay: peakIndex - blipPosition,
    unclear: false,
    matchesLookahead: peakIndex - blipPosition >= lookaheadSamples - BLIP_LOOKBEHIND_SAMPLES
  }
}

/**
 * Recommend a latency (in samples) for the capture pair. Mirrors the standard
 * NAM trainer's calibration: the measured delay minus one sample, floor 0,
 * because a leftover sample is harmless but a missing one harms the fit.
 *
 * The blip positions scale with the capture's sample rate, so analysis works
 * at any rate nam-cpu-trainer v0.6.0+ accepts; before that the trainer needs
 * the classic 48 kHz.
 */
export function analyzeWavLatencySync(
  inputPath: string,
  outputPath: string,
  options: { sampleRatePolicy?: 'nam-only' | 'any' } = {}
): LatencyAnalysisResult {
  let input: WavData
  let output: WavData
  try {
    input = parseWavBuffer(readFileSync(inputPath))
    output = parseWavBuffer(readFileSync(outputPath))
  } catch (error) {
    const message = error instanceof WavFormatError
      ? error.message
      : `Could not read the capture audio: ${error instanceof Error ? error.message : String(error)}`
    return createFailed(message)
  }

  for (const [label, wav] of [['input', input], ['output', output]] as const) {
    if (wav.channels !== 1) {
      return createFailed(`The ${label} WAV file has ${wav.channels} channels; latency analysis needs mono audio.`)
    }
    if (options.sampleRatePolicy !== 'any' && wav.sampleRate !== NAM_SAMPLE_RATE) {
      return createFailed(`The ${label} WAV file is ${wav.sampleRate} Hz; this nam-cpu-trainer needs ${NAM_SAMPLE_RATE} Hz. Update the trainer to v0.6.0 or newer to train at the capture's own rate.`)
    }
  }
  if (options.sampleRatePolicy === 'any' && input.sampleRate !== output.sampleRate) {
    return createFailed(`The input WAV file is ${input.sampleRate} Hz but the output WAV file is ${output.sampleRate} Hz; both must share one sample rate.`)
  }

  const detected = detectInputVersion(input)
  if (!detected.version) {
    return createFailed(
      'The input file is not a recognized NAM standard input file, so the latency could not be measured automatically. Switch latency to Manual and enter a value.'
    )
  }

  const lookaheadSamples = Math.round(BLIP_LOOKAHEAD_SECONDS * output.sampleRate)
  const measurements = detected.blipPositions.map((position) => measureBlipDelay(output, position, lookaheadSamples))
  const delays = measurements.flatMap((measurement) => (measurement.delay != null ? [measurement.delay] : []))
  const logLines = [
    `Detected NAM input ${detected.version}.`,
    ...measurements.map((measurement, index) =>
      measurement.delay == null
        ? `Reference signal ${index + 1}: no clear response found in the capture.`
        : `Reference signal ${index + 1}: response at ${measurement.delay} samples.`
    )
  ]

  if (delays.length === 0) {
    return {
      ok: false,
      recommendedLatency: null,
      inputVersion: detected.version,
      strongInputMatch: detected.strongMatch,
      warnings: { matchesLookahead: false, disagreementTooHigh: false, notDetected: true },
      delays: [],
      errorMessage: 'NAM-BOT could not find a clear response to the input file reference signals in the capture. Switch latency to Manual and enter a value.',
      output: logLines.join('\n')
    }
  }

  const disagreementTooHigh = delays.length > 1
    && Math.max(...delays) - Math.min(...delays) > BLIP_AGREEMENT_SAMPLES
  const matchesLookahead = measurements.some((measurement) => measurement.matchesLookahead)
  const averageDelay = delays.reduce((total, delay) => total + delay, 0) / delays.length
  const recommended = Math.max(0, Math.round(averageDelay) - 1)

  return {
    ok: true,
    recommendedLatency: recommended,
    inputVersion: detected.version,
    strongInputMatch: detected.strongMatch,
    warnings: { matchesLookahead, disagreementTooHigh, notDetected: false },
    delays: delays.map((delay) => Math.round(delay)),
    errorMessage: null,
    output: logLines.join('\n')
  }
}

/** Async wrapper matching how the queue manager calls the Conda analyzer. */
export async function analyzeWavLatency(
  inputPath: string,
  outputPath: string,
  signal?: AbortSignal,
  options?: { sampleRatePolicy?: 'nam-only' | 'any' }
): Promise<LatencyAnalysisResult> {
  signal?.throwIfAborted()
  const result = analyzeWavLatencySync(inputPath, outputPath, options)
  signal?.throwIfAborted()
  return result
}
