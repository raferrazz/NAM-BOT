// Pure Node/TypeScript WAV support for the nam-cpu-trainer backend.
//
// NAM-BOT's Conda backend delegates WAV handling to Python (wavio/librosa inside
// neural-amp-modeler). The nam-cpu-trainer backend must not require Python, so
// this module parses and writes RIFF/WAVE files directly: 16-bit, 24-bit and
// 32-bit integer PCM plus 32-bit IEEE float.

export const NAM_SAMPLE_RATE = 48_000

export type WavAudioFormat = 'pcm' | 'float'

export interface WavFormat {
  audioFormat: WavAudioFormat
  channels: number
  sampleRate: number
  bitsPerSample: number
  /** Number of frames (samples per channel). */
  frames: number
}

export interface WavData extends WavFormat {
  /** Interleaved samples as floats, length frames * channels. */
  samples: Float32Array
}

export class WavFormatError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'WavFormatError'
  }
}

const RIFF_HEADER_BYTES = 44

function readUint16LE(buffer: Buffer, offset: number): number {
  return buffer.readUInt16LE(offset)
}

function readUint32LE(buffer: Buffer, offset: number): number {
  return buffer.readUInt32LE(offset)
}

/** Decode one frame's channels from a PCM/float data chunk into floats. */
function decodeSamples(
  buffer: Buffer,
  dataOffset: number,
  bitsPerSample: number,
  audioFormat: WavAudioFormat,
  frames: number,
  channels: number
): Float32Array {
  const samples = new Float32Array(frames * channels)
  const bytesPerSample = bitsPerSample / 8

  for (let frame = 0; frame < frames; frame += 1) {
    for (let channel = 0; channel < channels; channel += 1) {
      const offset = dataOffset + (frame * channels + channel) * bytesPerSample
      let value: number
      if (audioFormat === 'float') {
        if (bitsPerSample === 32) {
          value = buffer.readFloatLE(offset)
        } else if (bitsPerSample === 64) {
          value = buffer.readDoubleLE(offset)
        } else {
          throw new WavFormatError(`Unsupported float WAV width: ${bitsPerSample} bits`)
        }
      } else if (bitsPerSample === 16) {
        value = buffer.readInt16LE(offset) / 32_768
      } else if (bitsPerSample === 24) {
        const b0 = buffer[offset]
        const b1 = buffer[offset + 1]
        const b2 = buffer[offset + 2]
        let int = (b2 << 16) | (b1 << 8) | b0
        if (int & 0x80_00_00) int |= ~0xFF_FF_FF
        value = int / 8_388_608
      } else if (bitsPerSample === 32) {
        value = buffer.readInt32LE(offset) / 2_147_483_648
      } else if (bitsPerSample === 8) {
        value = (buffer[offset] - 128) / 128
      } else {
        throw new WavFormatError(`Unsupported PCM WAV width: ${bitsPerSample} bits`)
      }
      samples[frame * channels + channel] = value
    }
  }

  return samples
}

/** Parse a RIFF/WAVE file. Reads the first fmt chunk and the largest data chunk. */
export function parseWavBuffer(buffer: Buffer): WavData {
  if (buffer.length < RIFF_HEADER_BYTES) {
    throw new WavFormatError('The file is too short to be a WAV file.')
  }
  if (buffer.toString('ascii', 0, 4) !== 'RIFF' || buffer.toString('ascii', 8, 12) !== 'WAVE') {
    throw new WavFormatError('The file is not a RIFF/WAVE file.')
  }

  let formatTag: number | null = null
  let channels: number | null = null
  let sampleRate: number | null = null
  let bitsPerSample: number | null = null
  let dataOffset = -1
  let dataLength = 0

  let offset = 12
  while (offset + 8 <= buffer.length) {
    const chunkId = buffer.toString('ascii', offset, offset + 4)
    const chunkSize = readUint32LE(buffer, offset + 4)
    const chunkStart = offset + 8

    if (chunkId === 'fmt ') {
      if (chunkSize < 16 || chunkStart + 16 > buffer.length) {
        throw new WavFormatError('The WAV fmt chunk is truncated.')
      }
      formatTag = readUint16LE(buffer, chunkStart)
      channels = readUint16LE(buffer, chunkStart + 2)
      sampleRate = readUint32LE(buffer, chunkStart + 4)
      bitsPerSample = readUint16LE(buffer, chunkStart + 14)
    } else if (chunkId === 'data') {
      const available = Math.max(0, buffer.length - chunkStart)
      const usableSize = Math.min(chunkSize, available)
      // Keep the largest data chunk; exotic files sometimes carry a zero-sized first one.
      if (usableSize > dataLength) {
        dataLength = usableSize
        dataOffset = chunkStart
      }
    }

    offset = chunkStart + chunkSize + (chunkSize % 2)
  }

  if (formatTag == null || channels == null || sampleRate == null || bitsPerSample == null) {
    throw new WavFormatError('The WAV file has no fmt chunk.')
  }
  if (dataOffset < 0) {
    throw new WavFormatError('The WAV file has no data chunk.')
  }

  if (formatTag === 0xFFFE) {
    // WAVE_FORMAT_EXTENSIBLE: NAM captures are plain PCM/float; ask for a plain export.
    throw new WavFormatError('Extensible WAV files are not supported. Export as plain PCM or IEEE float WAV.')
  }
  if (formatTag !== 1 && formatTag !== 3) {
    throw new WavFormatError(`The WAV audio format tag ${formatTag} is not supported (need PCM or IEEE float).`)
  }
  const audioFormat: WavAudioFormat = formatTag === 3 ? 'float' : 'pcm'
  if (isUnsupportedBitDepth(bitsPerSample, audioFormat)) {
    throw new WavFormatError(
      `The WAV bit depth ${bitsPerSample} bit ${audioFormat} is not supported (need 16/24/32-bit PCM or 32/64-bit float).`
    )
  }

  const bytesPerFrame = (bitsPerSample / 8) * channels
  const frames = Math.floor(dataLength / bytesPerFrame)

  return {
    audioFormat,
    channels,
    sampleRate,
    bitsPerSample,
    frames,
    samples: decodeSamples(buffer, dataOffset, bitsPerSample, audioFormat, frames, channels)
  }
}

function isUnsupportedBitDepth(bitsPerSample: number, audioFormat: WavAudioFormat): boolean {
  if (audioFormat === 'float') {
    return bitsPerSample !== 32 && bitsPerSample !== 64
  }
  return bitsPerSample !== 8 && bitsPerSample !== 16 && bitsPerSample !== 24 && bitsPerSample !== 32
}

function clampToUnity(value: number): number {
  return Math.max(-1, Math.min(1, value))
}

/** Encode a float sample to an integer PCM value for the target width. */
function encodePcm(value: number, bitsPerSample: number): number {
  const fullScale = bitsPerSample === 16 ? 32_768 : bitsPerSample === 24 ? 8_388_608 : 2_147_483_648
  const encoded = Math.round(clampToUnity(value) * fullScale)
  if (encoded === fullScale) {
    // A sample of exactly +1.0 overflows signed integers; fold to the top code.
    return encoded - 1
  }
  return encoded
}

function writeSample(buffer: Buffer, offset: number, value: number, bitsPerSample: number, audioFormat: WavAudioFormat): void {
  if (audioFormat === 'float') {
    if (bitsPerSample === 32) {
      buffer.writeFloatLE(value, offset)
      return
    }
    if (bitsPerSample === 64) {
      buffer.writeDoubleLE(value, offset)
      return
    }
    throw new WavFormatError(`Cannot write ${bitsPerSample}-bit float samples.`)
  }

  const encoded = encodePcm(value, bitsPerSample)
  if (bitsPerSample === 16) {
    buffer.writeInt16LE(encoded, offset)
  } else if (bitsPerSample === 24) {
    const unsigned = encoded & 0xFF_FF_FF
    buffer[offset] = unsigned & 0xFF
    buffer[offset + 1] = (unsigned >> 8) & 0xFF
    buffer[offset + 2] = (unsigned >> 16) & 0xFF
  } else if (bitsPerSample === 32) {
    buffer.writeInt32LE(encoded, offset)
  } else if (bitsPerSample === 8) {
    buffer.writeUInt8(Math.max(0, Math.min(255, encoded + 128)), offset)
  } else {
    throw new WavFormatError(`Cannot write ${bitsPerSample}-bit samples.`)
  }
}

/**
 * Build a clean canonical WAV file (RIFF header, fmt, data) preserving the
 * source format (bit depth and PCM/float kind). Extra RIFF chunks are dropped.
 */
export function buildWavBuffer(format: WavFormat, samples: Float32Array): Buffer {
  const { channels, sampleRate, bitsPerSample, audioFormat, frames } = format
  const bytesPerSample = bitsPerSample / 8
  const dataBytes = frames * channels * bytesPerSample
  const buffer = Buffer.alloc(44 + dataBytes)

  buffer.write('RIFF', 0, 'ascii')
  buffer.writeUInt32LE(36 + dataBytes, 4)
  buffer.write('WAVE', 8, 'ascii')
  buffer.write('fmt ', 12, 'ascii')
  buffer.writeUInt32LE(16, 16)
  buffer.writeUInt16LE(audioFormat === 'float' ? 3 : 1, 20)
  buffer.writeUInt16LE(channels, 22)
  buffer.writeUInt32LE(sampleRate, 24)
  buffer.writeUInt32LE(sampleRate * channels * bytesPerSample, 28)
  buffer.writeUInt16LE(channels * bytesPerSample, 32)
  buffer.writeUInt16LE(bitsPerSample, 34)
  buffer.write('data', 36, 'ascii')
  buffer.writeUInt32LE(dataBytes, 40)

  for (let frame = 0; frame < frames; frame += 1) {
    for (let channel = 0; channel < channels; channel += 1) {
      const sourceIndex = frame * channels + channel
      const targetOffset = 44 + sourceIndex * bytesPerSample
      writeSample(buffer, targetOffset, samples[sourceIndex] ?? 0, bitsPerSample, audioFormat)
    }
  }

  return buffer
}

export interface CapturePairValidation {
  ok: boolean
  errors: string[]
}

export interface CapturePairValidationOptions {
  /**
   * 'nam-only': the classic NAM model rate of 48 kHz (nam-cpu-trainer before
   * v0.6.0 trains at 48 kHz only). 'any': the capture's own rate, which
   * nam-cpu-trainer v0.6.0+ trains at — input and output must then match
   * each other.
   */
  sampleRatePolicy?: 'nam-only' | 'any'
}

/**
 * Validate a capture pair for nam-cpu-trainer: both WAVs must parse and be
 * mono, and their sample rates must be legal for the trainer version.
 */
export function validateCapturePair(
  input: WavData,
  output: WavData,
  options: CapturePairValidationOptions = {}
): CapturePairValidation {
  const errors: string[] = []
  const anyRate = options.sampleRatePolicy === 'any'
  for (const [label, wav] of [['input', input], ['output', output]] as const) {
    if (wav.channels !== 1) {
      errors.push(`The ${label} WAV file has ${wav.channels} channels; the trainer needs mono audio.`)
    }
    if (!anyRate && wav.sampleRate !== NAM_SAMPLE_RATE) {
      errors.push(`The ${label} WAV file is ${wav.sampleRate} Hz; this nam-cpu-trainer needs ${NAM_SAMPLE_RATE} Hz. Update the trainer to v0.6.0 or newer to train at the capture's own rate.`)
    }
    if (wav.frames <= 0) {
      errors.push(`The ${label} WAV file has no audio samples.`)
    }
  }
  if (anyRate && input.sampleRate !== output.sampleRate) {
    errors.push(`The input WAV file is ${input.sampleRate} Hz but the output WAV file is ${output.sampleRate} Hz; both must share one sample rate.`)
  }
  return { ok: errors.length === 0, errors }
}

export interface WavAlignmentPlan {
  /** First frame of the input kept in the aligned pair. */
  inputStart: number
  /** First frame of the output kept in the aligned pair. */
  outputStart: number
  /** Overlapping frame count written to both aligned files. */
  frames: number
}

/**
 * Compute the aligned overlap for a delay: sample 0 of the aligned input lines
 * up with sample 0 of the aligned output. A positive delay means the output
 * lags the input (output frame n matches input frame n - delay).
 */
export function planAlignment(inputFrames: number, outputFrames: number, delaySamples: number): WavAlignmentPlan | null {
  if (!Number.isFinite(delaySamples)) {
    return null
  }
  const delay = Math.round(delaySamples)
  const inputStart = Math.max(0, -delay)
  const outputStart = Math.max(0, delay)
  const frames = Math.min(inputFrames - inputStart, outputFrames - outputStart)
  if (frames <= 0) {
    return null
  }
  return { inputStart, outputStart, frames }
}

/** Slice the samples for the aligned pair, zero-filling any short tail. */
export function sliceAlignedSamples(wav: WavData, start: number, frames: number): Float32Array {
  const slice = new Float32Array(frames * wav.channels)
  const available = Math.max(0, Math.min(frames, wav.frames - start))
  for (let index = 0; index < available * wav.channels; index += 1) {
    slice[index] = wav.samples[start * wav.channels + index]
  }
  return slice
}
