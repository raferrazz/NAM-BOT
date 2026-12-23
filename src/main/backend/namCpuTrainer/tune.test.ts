import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { DEFAULT_TUNE_CHANNELS, parseTuneReport, runNamCpuTrainerTune } from './tune'
import { defaultSettings } from '../../types'

const GPU_REPORT = [
  '=== nam-cpu-trainer tuning report ===',
  '',
  'Version: 0.5.0 (vulkan)',
  'System: Windows 11',
  'CPU: AMD Ryzen 7 7800X3D, training on 8 threads (8 cores, 16 hardware threads)',
  'GPU: NVIDIA GeForce RTX 4070 (discrete, 11.9 GB)',
  'GPU driver: 566.36, Vulkan 1.3.289',
  '',
  '3 channels',
  '  CPU                     12.34 ms a step,   123.4 ms to validate, about 1.234 s an epoch',
  '  GPU                      1.23 ms a step,    12.3 ms to validate, about 0.123 s an epoch',
  '  Fastest: GPU',
  '',
  '8 channels',
  '  CPU                     45.67 ms a step,   456.7 ms to validate, about 4.567 s an epoch',
  '  GPU, uniform weights     3.45 ms a step,    34.5 ms to validate, about 0.345 s an epoch',
  '  Fastest: GPU, uniform weights',
  '',
  '16 channels',
  '  CPU                     91.23 ms a step,   912.3 ms to validate, about 9.123 s an epoch',
  '  Fastest: CPU',
  '',
  '=== end of report ===',
  '',
  'Saved to C:\\Users\\user\\AppData\\Roaming\\nam-cpu-trainer\\tuning.json. Training without --gpu or --cpu now uses the fastest for each model size.'
].join('\n')

// Real format captured from nam-cpu-trainer v0.5.0 on a machine with no
// usable GPU: per-size sections carry only the CPU timing line, and NO
// "Fastest:" line is printed (the trainer only compares devices when there
// are two to choose between).
const CPU_ONLY_REPORT = [
  '=== nam-cpu-trainer tuning report ===',
  '',
  'Version: 0.5.0 (Clang 22.1.8, AVX2)',
  'System: Linux x64',
  'CPU: Intel(R) Xeon(R) Processor, training on 2 threads (2 cores, 2 hardware threads)',
  'GPU: none to use (no Vulkan 1.2 driver found: install or update the GPU\'s driver)',
  '',
  '3 channels',
  '  CPU                       78.42 ms a step,   113.8 ms to validate, about 4.976 s an epoch',
  '',
  '8 channels',
  '  CPU                      175.71 ms a step,   236.7 ms to validate, about 11.131 s an epoch',
  '',
  '16 channels',
  '  CPU                      560.97 ms a step,   695.6 ms to validate, about 35.476 s an epoch',
  '',
  '=== end of report ===',
  '',
  'Saved to /home/user/.config/nam-cpu-trainer/tuning.json. Training without --gpu or --cpu now uses the CPU.'
].join('\n')

describe('parseTuneReport', () => {
  it('parses a full GPU report with per-size fastest choices', () => {
    const parsed = parseTuneReport(GPU_REPORT)
    expect(parsed.sizes).toEqual([
      { channels: 3, fastest: 'gpu', detail: 'GPU' },
      { channels: 8, fastest: 'gpu-uniform', detail: 'GPU, uniform weights' },
      { channels: 16, fastest: 'cpu', detail: 'CPU' }
    ])
    expect(parsed.cpu).toContain('AMD Ryzen 7 7800X3D')
    expect(parsed.threads).toBe(8)
    expect(parsed.gpu).toContain('GeForce RTX 4070')
    expect(parsed.savedTo).toBe('C:\\Users\\user\\AppData\\Roaming\\nam-cpu-trainer\\tuning.json')
  })

  it('derives CPU-only sizes when the trainer prints no Fastest lines (no GPU)', () => {
    const parsed = parseTuneReport(CPU_ONLY_REPORT)
    expect(parsed.sizes).toEqual([
      { channels: 3, fastest: 'cpu', detail: 'CPU' },
      { channels: 8, fastest: 'cpu', detail: 'CPU' },
      { channels: 16, fastest: 'cpu', detail: 'CPU' }
    ])
    expect(parsed.gpu).toContain('none to use')
    expect(parsed.threads).toBe(2)
    expect(parsed.savedTo).toBe('/home/user/.config/nam-cpu-trainer/tuning.json')
  })

  it('tolerates an empty or truncated report', () => {
    expect(parseTuneReport('')).toEqual({ sizes: [], cpu: null, gpu: null, threads: null, savedTo: null })
    // A report cut off mid-measurement still shows the announced size, but
    // the run only counts as successful when "Saved to" was parsed.
    const truncated = parseTuneReport(['=== nam-cpu-trainer tuning report ===', '', '3 channels', '  CPU      1.00 ms a step,   10.0 ms to validate, about 0.100 s an epoch'].join('\n'))
    expect(truncated.sizes).toEqual([{ channels: 3, fastest: 'cpu', detail: 'CPU' }])
    expect(truncated.savedTo).toBeNull()
  })

  it('tunes the trainer default channel set', () => {
    expect(DEFAULT_TUNE_CHANNELS).toEqual([3, 8, 16])
  })
})

describe('runNamCpuTrainerTune', () => {
  let tempRoot: string

  beforeEach(() => {
    tempRoot = mkdtempSync(join(tmpdir(), 'nam-bot-tune-'))
  })

  afterEach(() => {
    rmSync(tempRoot, { recursive: true, force: true })
  })

  function writeMockTuner(script: string): string {
    const path = join(tempRoot, 'mock-nam-cpu-trainer')
    writeFileSync(path, script, 'utf-8')
    chmodSync(path, 0o755)
    return path
  }

  it('runs --tune and returns the parsed result', async () => {
    const reportBase64 = Buffer.from(GPU_REPORT, 'utf-8').toString('base64')
    const binaryPath = writeMockTuner(`#!/usr/bin/env node
const args = process.argv.slice(2)
if (!args.includes('--tune')) { console.error('missing --tune'); process.exit(2) }
console.log('Timing each model size...')
console.log(Buffer.from('${reportBase64}', 'base64').toString('utf-8'))
process.exit(0)
`)
    const lines: string[] = []
    const result = await runNamCpuTrainerTune(
      { ...defaultSettings, namCpuTrainerPath: binaryPath },
      {},
      { onOutputLine: (line) => lines.push(line) }
    )
    expect(result.ok).toBe(true)
    expect(result.exitCode).toBe(0)
    expect(result.sizes).toHaveLength(3)
    expect(result.savedTo).toContain('tuning.json')
    expect(lines.some((line) => line.includes('tuning report'))).toBe(true)
  }, 30_000)

  it('reports a failed --tune run without rejecting', async () => {
    const binaryPath = writeMockTuner(`#!/usr/bin/env node
console.error('Commandline parse error: Unknown argument: --tune')
process.exit(1)
`)
    const result = await runNamCpuTrainerTune({ ...defaultSettings, namCpuTrainerPath: binaryPath }, {})
    expect(result.ok).toBe(false)
    expect(result.exitCode).toBe(1)
    expect(result.errorMessage).toContain('exited with code 1')
    expect(result.errorMessage).toContain('Unknown argument')
  }, 30_000)

  it('explains when the trainer is not configured', async () => {
    const result = await runNamCpuTrainerTune({ ...defaultSettings, namCpuTrainerPath: null }, {})
    expect(result.ok).toBe(false)
    expect(result.errorMessage).toContain('not configured')
  }, 30_000)
})
