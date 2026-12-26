import { mkdtempSync, rmSync, writeFileSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { describe, expect, it } from 'vitest'
import {
  buildWavBuffer,
  parseWavBuffer,
  planAlignment,
  sliceAlignedSamples,
  validateCapturePair,
  WavData,
  WavFormatError
} from './wav'

function makeWav(options: {
  format: 'pcm16' | 'pcm24' | 'pcm32' | 'float32'
  sampleRate?: number
  channels?: number
  samples: Float32Array
}): Buffer {
  const specs = {
    pcm16: { audioFormat: 'pcm' as const, bitsPerSample: 16 },
    pcm24: { audioFormat: 'pcm' as const, bitsPerSample: 24 },
    pcm32: { audioFormat: 'pcm' as const, bitsPerSample: 32 },
    float32: { audioFormat: 'float' as const, bitsPerSample: 32 }
  }
  const spec = specs[options.format]
  const channels = options.channels ?? 1
  const format = {
    audioFormat: spec.audioFormat,
    channels,
    sampleRate: options.sampleRate ?? 48_000,
    bitsPerSample: spec.bitsPerSample,
    frames: Math.floor(options.samples.length / channels)
  }
  return buildWavBuffer(format, options.samples)
}

describe('parseWavBuffer', () => {
  it('round-trips 16-bit PCM samples', () => {
    const samples = new Float32Array([0, 0.25, -0.25, 0.5, -0.5, 1, -1])
    const parsed = parseWavBuffer(makeWav({ format: 'pcm16', samples }))
    expect(parsed.audioFormat).toBe('pcm')
    expect(parsed.bitsPerSample).toBe(16)
    expect(parsed.sampleRate).toBe(48_000)
    expect(parsed.channels).toBe(1)
    expect(parsed.frames).toBe(7)
    for (let index = 0; index < samples.length; index += 1) {
      expect(Math.abs(parsed.samples[index] - samples[index])).toBeLessThan(1 / 32_000)
    }
  })

  it('round-trips 24-bit PCM samples', () => {
    const samples = new Float32Array([0, 0.123456, -0.654321, 0.999])
    const parsed = parseWavBuffer(makeWav({ format: 'pcm24', samples }))
    expect(parsed.bitsPerSample).toBe(24)
    for (let index = 0; index < samples.length; index += 1) {
      expect(Math.abs(parsed.samples[index] - samples[index])).toBeLessThan(1 / 8_000_000)
    }
  })

  it('round-trips 32-bit PCM samples', () => {
    const samples = new Float32Array([0, 0.123456789, -0.987654321])
    const parsed = parseWavBuffer(makeWav({ format: 'pcm32', samples }))
    expect(parsed.bitsPerSample).toBe(32)
    for (let index = 0; index < samples.length; index += 1) {
      expect(Math.abs(parsed.samples[index] - samples[index])).toBeLessThan(1e-8)
    }
  })

  it('round-trips 32-bit IEEE float samples exactly', () => {
    const samples = new Float32Array([0, 0.1, -0.7, 1.5, -2.25])
    const parsed = parseWavBuffer(makeWav({ format: 'float32', samples }))
    expect(parsed.audioFormat).toBe('float')
    expect(parsed.frames).toBe(samples.length)
    for (let index = 0; index < samples.length; index += 1) {
      expect(parsed.samples[index]).toBe(samples[index])
    }
  })

  it('parses extra RIFF chunks before the data chunk', () => {
    const samples = new Float32Array([0.5, -0.5, 0.25])
    const wav = makeWav({ format: 'pcm16', samples })
    const listChunk = Buffer.alloc(12)
    listChunk.write('LIST', 0, 'ascii')
    listChunk.writeUInt32LE(4, 4)
    listChunk.write('INFO', 8, 'ascii')
    const combined = Buffer.concat([wav.subarray(0, 36), listChunk, wav.subarray(36)])
    combined.writeUInt32LE(combined.length - 8, 4)

    const parsed = parseWavBuffer(combined)
    expect(parsed.frames).toBe(3)
    expect(parsed.samples[0]).toBeCloseTo(0.5, 4)
  })

  it('rejects non-RIFF files with a clear error', () => {
    expect(() => parseWavBuffer(Buffer.from('not a wav file at all, definitely not'))).toThrow(WavFormatError)
  })
})

describe('validateCapturePair', () => {
  const base: WavData = {
    audioFormat: 'pcm',
    channels: 1,
    sampleRate: 48_000,
    bitsPerSample: 16,
    frames: 10,
    samples: new Float32Array(10)
  }

  it('accepts a mono 48 kHz pair', () => {
    expect(validateCapturePair(base, base)).toEqual({ ok: true, errors: [] })
  })

  it('rejects wrong channel counts and sample rates', () => {
    const stereo: WavData = { ...base, channels: 2, samples: new Float32Array(20) }
    const wrongRate: WavData = { ...base, sampleRate: 44_100 }
    const stereoResult = validateCapturePair(stereo, base)
    expect(stereoResult.ok).toBe(false)
    expect(stereoResult.errors[0]).toContain('input WAV file has 2 channels')
    const rateResult = validateCapturePair(base, wrongRate)
    expect(rateResult.ok).toBe(false)
    expect(rateResult.errors[0]).toContain('output WAV file is 44100 Hz')
  })

  it('still rejects non-48 kHz pairs by default, with an update suggestion', () => {
    const at96k: WavData = { ...base, sampleRate: 96_000 }
    const result = validateCapturePair(at96k, at96k)
    expect(result.ok).toBe(false)
    expect(result.errors.join(' ')).toContain('96000 Hz')
    expect(result.errors.join(' ')).toContain('v0.6.0 or newer')
  })

  it('accepts any shared sample rate under the any-rate policy (trainer v0.6.0+)', () => {
    const at96k: WavData = { ...base, sampleRate: 96_000 }
    const at44k1: WavData = { ...base, sampleRate: 44_100 }
    expect(validateCapturePair(at96k, at96k, { sampleRatePolicy: 'any' })).toEqual({ ok: true, errors: [] })
    expect(validateCapturePair(at44k1, at44k1, { sampleRatePolicy: 'any' })).toEqual({ ok: true, errors: [] })
  })

  it('rejects mismatched rates under the any-rate policy', () => {
    const at96k: WavData = { ...base, sampleRate: 96_000 }
    const result = validateCapturePair(at96k, base, { sampleRatePolicy: 'any' })
    expect(result.ok).toBe(false)
    expect(result.errors[0]).toContain('both must share one sample rate')
  })
})

describe('planAlignment + sliceAlignedSamples', () => {
  const input: WavData = {
    audioFormat: 'pcm',
    channels: 1,
    sampleRate: 48_000,
    bitsPerSample: 16,
    frames: 100,
    samples: Float32Array.from({ length: 100 }, (_value, index) => index)
  }
  const output: WavData = {
    ...input,
    samples: Float32Array.from({ length: 90 }, (_value, index) => 1000 + index)
  }

  it('shifts a lagging output forward by a positive delay', () => {
    // Output frame n holds the response to input frame n - 10.
    const plan = planAlignment(100, 90, 10)
    expect(plan).toEqual({ inputStart: 0, outputStart: 10, frames: 80 })
    const alignedInput = sliceAlignedSamples(input, plan!.inputStart, plan!.frames)
    const alignedOutput = sliceAlignedSamples(output, plan!.outputStart, plan!.frames)
    expect(alignedInput[0]).toBe(0)
    expect(alignedOutput[0]).toBe(1010)
    // Sample k of both files now describes the same instant.
    expect(alignedOutput[kFor(alignedInput)]).toBeDefined()
  })

  it('shifts an ahead-of-input output by a negative delay', () => {
    const plan = planAlignment(100, 90, -20)
    expect(plan).toEqual({ inputStart: 20, outputStart: 0, frames: 80 })
    const alignedInput = sliceAlignedSamples(input, plan!.inputStart, plan!.frames)
    expect(alignedInput[0]).toBe(20)
  })

  it('treats a zero delay as plain overlap trimming', () => {
    const plan = planAlignment(100, 90, 0)
    expect(plan).toEqual({ inputStart: 0, outputStart: 0, frames: 90 })
  })

  it('returns null when the delay leaves no overlap', () => {
    expect(planAlignment(100, 10, 200)).toBeNull()
  })

  function kFor(samples: Float32Array): number {
    return samples.length - 1
  }
})

describe('aligned pair writes', () => {
  it('preserves 24-bit PCM and writes canonical headers', () => {
    const samples = new Float32Array([0, 0.25, -0.75, 0.125])
    const wav = makeWav({ format: 'pcm24', samples })
    const parsed = parseWavBuffer(wav)
    expect(parsed.bitsPerSample).toBe(24)
    expect(wav.toString('ascii', 0, 4)).toBe('RIFF')
    expect(wav.toString('ascii', 8, 12)).toBe('WAVE')
    expect(wav.readUInt16LE(20)).toBe(1)
    expect(Math.abs(parsed.samples[2] - -0.75)).toBeLessThan(1 / 8_000_000)
  })
})
