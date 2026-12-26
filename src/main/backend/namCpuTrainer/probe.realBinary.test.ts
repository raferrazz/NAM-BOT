// Real-binary check for the launch-time version probe: prepareNamCpuTrainerJob
// must probe the trainer's --version (cached) and pass --patience to v0.5.0+
// trainers for convergence runs, which is what makes per-model auto-stopping
// work. Skipped unless NAM_CPU_TRAINER_SMOKE_BINARY points at the executable.

import { copyFileSync, existsSync, mkdtempSync, rmSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { prepareNamCpuTrainerJob } from './jobPreparation'
import { builtInTrainingPresets, DEFAULT_PRESET_ID, defaultJobSpec } from '../../../shared/training'
import { defaultSettings } from '../../types'

const binaryPath = process.env.NAM_CPU_TRAINER_SMOKE_BINARY
const enabled = Boolean(binaryPath && existsSync(binaryPath))

let tempRoot: string

beforeEach(() => {
  tempRoot = mkdtempSync(join(tmpdir(), 'nam-bot-probe-'))
})

afterEach(() => {
  rmSync(tempRoot, { recursive: true, force: true })
})

describe.skipIf(!enabled)('nam-cpu-trainer real binary version probe', () => {
  it('probes the trainer version and passes --patience for convergence runs', { timeout: 60_000 }, async () => {
    // Reuse the real bundled input file's bytes as a stand-in capture pair.
    const inputPath = join(process.cwd(), 'resources', 'v3_0_0.wav')
    const inputCopy = join(tempRoot, 'input.wav')
    const outputCopy = join(tempRoot, 'output.wav')
    copyFileSync(inputPath, inputCopy)
    copyFileSync(inputPath, outputCopy)

    const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
    const job = {
      ...structuredClone(defaultJobSpec),
      id: 'job-probe',
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      inputAudioPath: inputCopy,
      outputAudioPath: outputCopy,
      outputRootDir: join(tempRoot, 'out'),
      stopping: { mode: 'convergence' as const, level: 'balanced' as const, maxEpochs: 2000 }
    }
    const settings = { ...defaultSettings, trainingBackend: 'nam-cpu-trainer' as const, namCpuTrainerPath: binaryPath ?? null }
    const preparation = await prepareNamCpuTrainerJob(job, preset, settings, tempRoot, 0)

    // v0.5.0 answers --version with a bare "0.5.0" line; the probe must parse
    // it and unlock the patience flag for the Balanced level (100 epochs).
    expect(preparation.plan.trainerVersion).toBe('0.5.0')
    expect(preparation.plan.patienceEpochs).toBe(100)
    const patienceIndex = preparation.plan.argv.indexOf('--patience')
    expect(patienceIndex).toBeGreaterThanOrEqual(0)
    expect(preparation.plan.argv[patienceIndex + 1]).toBe('100')
    // The unsupported-version warning must not fire for a v0.5.0 trainer.
    expect(preparation.warnings).toHaveLength(0)
  })
})
