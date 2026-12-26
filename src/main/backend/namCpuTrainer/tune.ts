// Runs `nam-cpu-trainer --tune` and parses its report.
//
// --tune times each model size on the CPU (and the GPU, in GPU builds) for
// about 20 seconds total, prints a tuning report and saves the fastest choice
// per size to tuning.json in the trainer's settings folder. Later runs in
// "auto" compute-device mode (NAM-BOT's default) read that file and pick the
// fastest device per model size, which is what makes tuning worth suggesting.
//
// Report format (from nam-cpu-trainer's NeuralCpuTrainer.cpp RunTune()):
//   === nam-cpu-trainer tuning report ===
//   Version: 0.5.0 (vulkan)
//   System: <os>
//   CPU: AMD Ryzen ..., training on 8 threads (8 cores, 16 hardware threads)
//   GPU: NVIDIA GeForce RTX ... (discrete, 8.0 GB)
//   GPU driver: ..., Vulkan 1.3.xxx
//   GPU limits: ...
//   3 channels
//     CPU                     12.34 ms a step, ...
//     GPU                     1.23 ms a step, ...
//     Fastest: GPU
//   8 channels
//     ...
//     Fastest: CPU
//   === end of report ===
//   Saved to /home/.../.config/nam-cpu-trainer/tuning.json. Training without
//   --gpu or --cpu now uses the fastest for each model size.
// A CPU-only build prints "GPU: not supported by this build"; no GPU prints
// "GPU: none to use (...)" and every size reports "Fastest: CPU".

import { spawn } from 'child_process'
import log from 'electron-log/main'
import type { AppSettings, NamCpuTrainerTunedSize, NamCpuTrainerTuneResult } from '../../types'
import { resolveNamCpuTrainerBinaryPath } from './binary'

/** nam-cpu-trainer says tuning takes about 20 seconds on a fast GPU; allow a lot more for slow machines. */
export const TUNE_TIMEOUT_MS = 10 * 60_000

const SIZE_HEADER_PATTERN = /^(\d+)\s+channels$/
const FASTEST_PATTERN = /^\s*Fastest:\s*(.+)$/
const CPU_PATTERN = /^CPU:\s*(.+)$/
const GPU_PATTERN = /^GPU:\s*(.+)$/
const THREADS_PATTERN = /training on (\d+) threads?/
const SAVED_TO_PATTERN = /^Saved to\s+(.+?\.json)\./
const REPORT_START = '=== nam-cpu-trainer tuning report ==='

/** The channel sizes nam-cpu-trainer tunes by default (its usual set). */
export const DEFAULT_TUNE_CHANNELS = [3, 8, 16]

/**
 * Parse the tuning report text into structured sizes and system info.
 * Exported for tests; tolerant of partial reports (a timeout still shows what
 * was measured so far).
 */
export function parseTuneReport(reportText: string): {
  sizes: NamCpuTrainerTunedSize[]
  cpu: string | null
  gpu: string | null
  threads: number | null
  savedTo: string | null
} {
  const sizes: NamCpuTrainerTunedSize[] = []
  let cpu: string | null = null
  let gpu: string | null = null
  let threads: number | null = null
  let savedTo: string | null = null

  let currentChannels: number | null = null
  const announcedSizes: number[] = []
  const measuredSizes = new Set<number>()
  for (const rawLine of reportText.split(/\r\n|\r|\n/)) {
    const line = rawLine.trimEnd()
    const sizeMatch = SIZE_HEADER_PATTERN.exec(line.trim())
    if (sizeMatch) {
      currentChannels = Number.parseInt(sizeMatch[1], 10)
      if (!announcedSizes.includes(currentChannels)) {
        announcedSizes.push(currentChannels)
      }
      continue
    }
    const fastestMatch = FASTEST_PATTERN.exec(line)
    if (fastestMatch && currentChannels != null) {
      const detail = fastestMatch[1].trim()
      const lower = detail.toLowerCase()
      const fastest: NamCpuTrainerTunedSize['fastest'] = lower.includes('gpu') && lower.includes('uniform')
        ? 'gpu-uniform'
        : lower.includes('gpu')
          ? 'gpu'
          : 'cpu'
      sizes.push({ channels: currentChannels, fastest, detail })
      measuredSizes.add(currentChannels)
      currentChannels = null
      continue
    }
    if (cpu == null) {
      const cpuMatch = CPU_PATTERN.exec(line.trim())
      if (cpuMatch) {
        cpu = cpuMatch[1].trim()
        const threadsMatch = THREADS_PATTERN.exec(cpu)
        if (threadsMatch) {
          threads = Number.parseInt(threadsMatch[1], 10)
        }
        continue
      }
    }
    if (gpu == null) {
      const gpuMatch = GPU_PATTERN.exec(line.trim())
      if (gpuMatch) {
        gpu = gpuMatch[1].trim()
        continue
      }
    }
    if (savedTo == null) {
      const savedMatch = SAVED_TO_PATTERN.exec(line.trim())
      if (savedMatch) {
        savedTo = savedMatch[1].trim()
      }
    }
  }

  // A computer with no usable GPU gets no "Fastest:" lines at all (the
  // trainer only compares devices when there are two): every announced size
  // trains on the CPU.
  for (const channels of announcedSizes) {
    if (!measuredSizes.has(channels)) {
      sizes.push({ channels, fastest: 'cpu', detail: 'CPU' })
    }
  }
  sizes.sort((left, right) => left.channels - right.channels)

  return { sizes, cpu, gpu, threads, savedTo }
}

export interface NamCpuTrainerTuneHooks {
  /** One console line from the tuning process, for the live output view. */
  onOutputLine?: (line: string) => void
}

export interface NamCpuTrainerTuneOptions {
  /** Channel sizes to tune; defaults to the trainer's own set (3, 8, 16). */
  channels?: number[]
  /** Thread count; null uses the trainer's default (all physical cores). */
  threads?: number | null
}

/**
 * Run `nam-cpu-trainer --tune` and return its parsed result. Never rejects:
 * every failure mode is reported through the returned `ok: false` result, so
 * the Settings UI can always show what happened.
 */
export function runNamCpuTrainerTune(
  settings: AppSettings,
  options: NamCpuTrainerTuneOptions = {},
  hooks: NamCpuTrainerTuneHooks = {}
): Promise<NamCpuTrainerTuneResult> {
  return new Promise((resolve) => {
    const startedAt = Date.now()
    const finish = (result: Omit<NamCpuTrainerTuneResult, 'ranAt' | 'durationMs'>): void => {
      resolve({
        ranAt: new Date().toISOString(),
        durationMs: Date.now() - startedAt,
        ...result
      })
    }

    const binaryPath = resolveNamCpuTrainerBinaryPath(settings)
    if (!binaryPath) {
      finish({
        ok: false,
        exitCode: null,
        sizes: [],
        cpu: null,
        gpu: null,
        threads: null,
        savedTo: null,
        reportText: '',
        errorMessage: 'The nam-cpu-trainer executable is not configured. Set its path (or click Download & Install) first.'
      })
      return
    }

    const channels = options.channels && options.channels.length > 0 ? options.channels : DEFAULT_TUNE_CHANNELS
    // Match the command the trainer itself suggests in its startup warning:
    // plain "--tune" (v0.6.0 tunes sizes 3 and 8; older releases also tuned
    // 16), with "-c" only when a different size set is requested and "-t"
    // when a thread count is set.
    const argv = ['--tune']
    const usualSizes = channels.length === DEFAULT_TUNE_CHANNELS.length
      && channels.every((size, index) => size === DEFAULT_TUNE_CHANNELS[index])
    if (!usualSizes) {
      argv.push('-c', channels.join(','))
    }
    if (options.threads != null && options.threads > 0) {
      argv.push('-t', String(Math.round(options.threads)))
    }

    log.info('Running nam-cpu-trainer --tune:', binaryPath, argv.join(' '))
    let child: ReturnType<typeof spawn>
    try {
      child = spawn(binaryPath, argv, { windowsHide: true, shell: false })
    } catch (error) {
      finish({
        ok: false,
        exitCode: null,
        sizes: [],
        cpu: null,
        gpu: null,
        threads: null,
        savedTo: null,
        reportText: '',
        errorMessage: `The tuning process could not be started: ${error instanceof Error ? error.message : String(error)}`
      })
      return
    }

    let output = ''
    let pending = ''
    let timedOut = false
    let settled = false
    const timeout = setTimeout(() => {
      timedOut = true
      try {
        child.kill('SIGKILL')
      } catch {
        // The close handler still runs.
      }
    }, TUNE_TIMEOUT_MS)

    const consumeChunk = (chunk: string): void => {
      output += chunk
      pending += chunk
      const parts = pending.split(/\r\n|\r|\n/)
      pending = parts.pop() ?? ''
      for (const line of parts) {
        if (line.trim().length > 0) {
          hooks.onOutputLine?.(line)
        }
      }
    }

    child.stdout?.on('data', (data: Buffer | string) => consumeChunk(data.toString()))
    child.stderr?.on('data', (data: Buffer | string) => consumeChunk(data.toString()))

    const settle = (code: number | null, errorMessage: string | null): void => {
      if (settled) return
      settled = true
      clearTimeout(timeout)
      if (pending.trim().length > 0) {
        hooks.onOutputLine?.(pending)
      }
      // Everything from the report banner on is the report body.
      const reportStart = output.indexOf(REPORT_START)
      const reportText = reportStart >= 0 ? output.slice(reportStart).trim() : output.trim()
      const parsed = parseTuneReport(reportText)
      const ok = code === 0 && parsed.savedTo != null
      finish({
        ok,
        exitCode: code,
        sizes: parsed.sizes,
        cpu: parsed.cpu,
        gpu: parsed.gpu,
        threads: parsed.threads ?? (options.threads ?? null),
        savedTo: parsed.savedTo,
        reportText,
        errorMessage: timedOut
          ? 'The tuning run timed out. It should take about 20 seconds on a fast GPU; the computer may be too busy. Close other apps and try again.'
          : errorMessage
      })
    }

    child.on('error', (error: Error) => {
      settle(null, `The tuning process failed to start: ${error.message}`)
    })
    child.on('close', (code: number | null) => {
      if (code !== 0 && !timedOut) {
        const tail = output.trim().split(/\r\n|\r|\n/).slice(-3).join(' | ')
        settle(code, `nam-cpu-trainer --tune exited with code ${code}${tail ? `: ${tail}` : ''}`)
        return
      }
      settle(code, timedOut ? 'The tuning run timed out.' : null)
    })
  })
}
