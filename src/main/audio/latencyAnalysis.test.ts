import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { describe, expect, it } from 'vitest'
import {
  analyzeWavLatencySync,
  detectInputVersion,
  measureBlipDelay
} from './latencyAnalysis'
import { buildWavBuffer, parseWavBuffer, WavData } from './wav'

const SAMPLE_RATE = 48_000

function buildMonoWav(samples: Float32Array, bitsPerSample: 16 | 24 | 32 = 16, audioFormat: 'pcm' | 'float' = 'pcm', sampleRate: number = SAMPLE_RATE): Buffer {
  return buildWavBuffer(
    { audioFormat, channels: 1, sampleRate, bitsPerSample, frames: samples.length },
    samples
  )
}

/** The standard NAM v3 input: blips at 10.5 s and 11.5 s inside 190 s of near-silence. */
function buildV3LikeInput(delaySamples: number, responseLength = 4800, sampleRate: number = SAMPLE_RATE): { input: Float32Array; output: Float32Array; measuredDelay: number } {
  const frames = 190 * sampleRate
  const input = new Float32Array(frames)
  const output = new Float32Array(frames)
  const blips = [Math.round(10.5 * sampleRate), Math.round(11.5 * sampleRate)]
  let measuredDelay = 0
  for (const blip of blips) {
    input[blip] = 0.99
    measuredDelay = delaySamples
    // A short, decaying impulse response in the capture after the blip.
    for (let index = 0; index < responseLength; index += 1) {
      const target = blip + delaySamples + index
      if (target >= 0 && target < frames) {
        output[target] = 0.8 * Math.exp(-index / 24)
      }
    }
  }
  // A quiet noise floor so the peak must stand out, like a real capture.
  for (let index = 0; index < frames; index += 97) {
    output[index] += 0.002 * ((index % 2 === 0) ? 1 : -1)
  }
  return { input, output, measuredDelay }
}

function writePairToTemp(input: Float32Array, output: Float32Array, sampleRate: number = SAMPLE_RATE): { inputPath: string; outputPath: string; cleanup: () => void } {
  const dir = mkdtempSync(join(tmpdir(), 'nam-bot-latency-'))
  const inputPath = join(dir, 'input.wav')
  const outputPath = join(dir, 'output.wav')
  writeFileSync(inputPath, buildMonoWav(input, 24, 'pcm', sampleRate))
  writeFileSync(outputPath, buildMonoWav(output, 24, 'pcm', sampleRate))
  return { inputPath, outputPath, cleanup: () => rmSync(dir, { recursive: true, force: true }) }
}

describe('detectInputVersion', () => {
  it('recognizes a v3 file from its two blips', () => {
    const { input } = buildV3LikeInput(1024)
    const parsed: WavData = { audioFormat: 'pcm', channels: 1, sampleRate: SAMPLE_RATE, bitsPerSample: 24, frames: input.length, samples: input }
    const detected = detectInputVersion(parsed)
    expect(detected.version).toBe('v3.0.0')
    expect(detected.strongMatch).toBe(true)
    expect(detected.blipPositions).toEqual([Math.round(10.5 * SAMPLE_RATE), Math.round(11.5 * SAMPLE_RATE)])
  })

  it('recognizes v1 and v2 files from a start spike', () => {
    const v1 = new Float32Array(1000)
    v1[0] = 0.99
    const v2 = new Float32Array(1000)
    v2[0] = 0.99
    v2[999] = -0.99
    const asWav = (samples: Float32Array): WavData => ({
      audioFormat: 'pcm', channels: 1, sampleRate: SAMPLE_RATE, bitsPerSample: 16, frames: samples.length, samples
    })
    expect(detectInputVersion(asWav(v1)).version).toBe('v1.0.0')
    expect(detectInputVersion(asWav(v2)).version).toBe('v2.0.0')
  })

  it('reports unknown for files without reference signals', () => {
    const noise = new Float32Array(1000).map((_value, index) => Math.sin(index / 10) * 0.1)
    const asWav: WavData = { audioFormat: 'pcm', channels: 1, sampleRate: SAMPLE_RATE, bitsPerSample: 16, frames: 1000, samples: noise }
    expect(detectInputVersion(asWav).version).toBeNull()
  })
})

describe('measureBlipDelay', () => {
  it('finds a delayed response peak', () => {
    const { output } = buildV3LikeInput(1024)
    const outputWav: WavData = { audioFormat: 'pcm', channels: 1, sampleRate: SAMPLE_RATE, bitsPerSample: 24, frames: output.length, samples: output }
    const blipPosition = Math.round(10.5 * SAMPLE_RATE)
    const measurement = measureBlipDelay(outputWav, blipPosition, Math.round(0.5 * SAMPLE_RATE))
    expect(measurement.delay).toBe(1024)
    expect(measurement.unclear).toBe(false)
  })
})

describe('analyzeWavLatencySync', () => {
  it('recommends the measured delay minus one sample, like the standard NAM trainer', () => {
    const pair = buildV3LikeInput(1024)
    const { inputPath, outputPath, cleanup } = writePairToTemp(pair.input, pair.output)
    try {
      const result = analyzeWavLatencySync(inputPath, outputPath)
      expect(result.ok).toBe(true)
      expect(result.inputVersion).toBe('v3.0.0')
      expect(result.recommendedLatency).toBe(1023)
      expect(result.warnings).toEqual({ matchesLookahead: false, disagreementTooHigh: false, notDetected: false })
    } finally {
      cleanup()
    }
  })

  it('keeps an already aligned capture at zero', () => {
    const pair = buildV3LikeInput(0)
    const { inputPath, outputPath, cleanup } = writePairToTemp(pair.input, pair.output)
    try {
      const result = analyzeWavLatencySync(inputPath, outputPath)
      expect(result.ok).toBe(true)
      expect(result.recommendedLatency).toBe(0)
    } finally {
      cleanup()
    }
  })

  it('fails with guidance when the input is not a NAM standard file', () => {
    const noise = new Float32Array(10 * SAMPLE_RATE).map((_value, index) => Math.sin(index / 25) * 0.2)
    const { inputPath, outputPath, cleanup } = writePairToTemp(noise, noise)
    try {
      const result = analyzeWavLatencySync(inputPath, outputPath)
      expect(result.ok).toBe(false)
      expect(result.errorMessage).toContain('not a recognized NAM standard input file')
    } finally {
      cleanup()
    }
  })

  it('fails when the capture has no clear blip response', () => {
    const pair = buildV3LikeInput(1024)
    const silent = new Float32Array(pair.output.length)
    const { inputPath, outputPath, cleanup } = writePairToTemp(pair.input, silent)
    try {
      const result = analyzeWavLatencySync(inputPath, outputPath)
      expect(result.ok).toBe(false)
      expect(result.warnings?.notDetected).toBe(true)
    } finally {
      cleanup()
    }
  })

  it('detects the reference blips in the real bundled v3 input file', () => {
    // The repository ships NAM's standard v3_0_0.wav; a capture that echoes it
    // back after 512 samples must be detected through the same code path.
    const repoInput = readFileSync(join(process.cwd(), 'resources', 'v3_0_0.wav'))
    const parsed = parseWavBuffer(repoInput)
    expect(parsed.sampleRate).toBe(SAMPLE_RATE)
    expect(parsed.channels).toBe(1)

    const detected = detectInputVersion(parsed)
    expect(detected.version).toBe('v3.0.0')

    const output = new Float32Array(parsed.frames)
    for (const blip of detected.blipPositions) {
      for (let index = 0; index < 2400; index += 1) {
        const target = blip + 512 + index
        if (target < output.length) {
          output[target] = 0.9 * Math.exp(-index / 48)
        }
      }
    }
    const dir = mkdtempSync(join(tmpdir(), 'nam-bot-latency-real-'))
    const outputPath = join(dir, 'output.wav')
    const inputPath = join(dir, 'input.wav')
    writeFileSync(inputPath, repoInput)
    writeFileSync(outputPath, buildMonoWav(output, 16))
    try {
      const result = analyzeWavLatencySync(inputPath, outputPath)
      expect(result.ok).toBe(true)
      expect(result.inputVersion).toBe('v3.0.0')
      expect(result.recommendedLatency).toBe(511)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('rejects non-48 kHz captures by default and suggests updating the trainer', () => {
    const pair = buildV3LikeInput(2048, 4800, 96_000)
    const { inputPath, outputPath, cleanup } = writePairToTemp(pair.input, pair.output, 96_000)
    try {
      const result = analyzeWavLatencySync(inputPath, outputPath)
      expect(result.ok).toBe(false)
      expect(result.errorMessage).toContain('96000 Hz')
      expect(result.errorMessage).toContain('v0.6.0')
    } finally {
      cleanup()
    }
  })

  it('analyzes a 96 kHz capture when the trainer accepts any sample rate', () => {
    // nam-cpu-trainer v0.6.0+ trains at the capture's own rate: the blip
    // positions scale with the sample rate, so the same seconds-based
    // analysis works at 96 kHz.
    const delaySamples = 2048
    const pair = buildV3LikeInput(delaySamples, 4800, 96_000)
    const { inputPath, outputPath, cleanup } = writePairToTemp(pair.input, pair.output, 96_000)
    try {
      const result = analyzeWavLatencySync(inputPath, outputPath, { sampleRatePolicy: 'any' })
      expect(result.ok).toBe(true)
      expect(result.inputVersion).toBe('v3.0.0')
      expect(result.recommendedLatency).toBe(delaySamples - 1)
    } finally {
      cleanup()
    }
  })

  it('rejects mismatched input and output sample rates under the any-rate policy', () => {
    const pair = buildV3LikeInput(512)
    const dir = mkdtempSync(join(tmpdir(), 'nam-bot-latency-mixed-'))
    const inputPath = join(dir, 'input.wav')
    const outputPath = join(dir, 'output.wav')
    writeFileSync(inputPath, buildMonoWav(pair.input, 24, 'pcm', 48_000))
    writeFileSync(outputPath, buildMonoWav(pair.output, 24, 'pcm', 44_100))
    try {
      const result = analyzeWavLatencySync(inputPath, outputPath, { sampleRatePolicy: 'any' })
      expect(result.ok).toBe(false)
      expect(result.errorMessage).toContain('both must share one sample rate')
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })
})
