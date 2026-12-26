// End-to-end smoke test against a REAL nam-cpu-trainer executable.
//
// The test is skipped unless NAM_CPU_TRAINER_SMOKE_BINARY points at the
// trainer, e.g.:
//   NAM_CPU_TRAINER_SMOKE_BINARY=/path/to/nam-cpu-trainer npx vitest run \
//     src/main/backend/namCpuTrainer/smoke.realBinary.test.ts
//
// It exercises the full native pipeline the same way the queue manager does:
// latency analysis, WAV pre-alignment, CLI plan, process run, artifact
// bridging and .nam metadata — no Conda, Python or PyTorch involved.

import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { describe, expect, it } from 'vitest'
import { analyzeWavLatency } from '../../audio/latencyAnalysis'
import { buildWavBuffer, parseWavBuffer } from '../../audio/wav'
import { prepareNamCpuTrainerJob } from './jobPreparation'
import { runNamCpuTrainer } from './runner'
import { buildNamCpuTrainerPlan } from './cliMapper'
import { defaultSettings } from '../../types'
import { builtInTrainingPresets, DEFAULT_PRESET_ID, defaultJobSpec } from '../../../shared/training'

const binaryPath = process.env.NAM_CPU_TRAINER_SMOKE_BINARY
const enabled = Boolean(binaryPath && existsSync(binaryPath))

describe.skipIf(!enabled)('nam-cpu-trainer real binary smoke test', () => {
  it(
    'trains a short A2 model end to end and produces a valid .nam with metadata',
    async () => {
      expect(binaryPath).toBeTruthy()
      const workRoot = mkdtempSync(join(tmpdir(), 'nam-bot-smoke-'))
      try {
        // A synthetic "capture": the bundled v3 input, played through a
        // slightly delayed soft clipper (a plausible little amp).
        const inputBuffer = readFileSync(join(process.cwd(), 'resources', 'v3_0_0.wav'))
        const input = parseWavBuffer(inputBuffer)
        expect(input.sampleRate).toBe(48_000)
        expect(input.channels).toBe(1)

        const delaySamples = 512
        const outputSamples = new Float32Array(input.frames)
        for (let index = 0; index < outputSamples.length; index += 1) {
          const source = index - delaySamples >= 0 ? input.samples[index - delaySamples] : 0
          outputSamples[index] = Math.tanh(source * 1.5) * 0.7
        }
        const inputAudioPath = join(workRoot, 'input.wav')
        const outputAudioPath = join(workRoot, 'output.wav')
        writeFileSync(inputAudioPath, inputBuffer)
        writeFileSync(outputAudioPath, buildWavBuffer(
          { audioFormat: 'pcm', channels: 1, sampleRate: 48_000, bitsPerSample: 16, frames: outputSamples.length },
          outputSamples
        ))

        // 1. Pure TypeScript latency analysis finds the 512-sample delay
        //    (recommended one less, as the standard NAM trainer does).
        const latency = await analyzeWavLatency(inputAudioPath, outputAudioPath)
        expect(latency.ok).toBe(true)
        expect(latency.inputVersion).toBe('v3.0.0')
        expect(latency.recommendedLatency).toBe(delaySamples - 1)

        // 2. Job preparation validates the pair and writes the aligned WAVs.
        const workspaceDir = join(workRoot, 'workspace')
        const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
        const job = {
          ...structuredClone(defaultJobSpec),
          id: 'smoke-job',
          createdAt: '2026-12-23T10:00:00.000Z',
          updatedAt: '2026-12-23T10:00:00.000Z',
          name: 'Smoke Job',
          inputAudioPath,
          outputAudioPath,
          outputRootDir: join(workRoot, 'output'),
          metadata: {
            ...defaultJobSpec.metadata,
            name: 'Smoke Amp',
            modeledBy: 'NAM-BOT smoke test',
            gearType: 'amp' as const,
            toneType: 'clean' as const
          },
          stopping: { mode: 'fixed' as const, level: 'balanced' as const, maxEpochs: null },
          trainingOverrides: { ...defaultJobSpec.trainingOverrides, epochs: 3 }
        }
        const settings = {
          ...defaultSettings,
          trainingBackend: 'nam-cpu-trainer' as const,
          namCpuTrainerPath: binaryPath!,
          namCpuTrainerComputeDevice: 'cpu' as const
        }
        const preparation = await prepareNamCpuTrainerJob(job, preset, settings, workspaceDir, latency.recommendedLatency ?? 0)
        expect(existsSync(preparation.alignedInputPath)).toBe(true)
        expect(existsSync(preparation.alignedOutputPath)).toBe(true)
        expect(preparation.plan.channels).toEqual([3, 8])
        expect(preparation.plan.argv).toContain('--cpu')

        // 3. Run the real trainer through the runner.
        const exitCode = await new Promise<number | null>((resolve, reject) => {
          void runNamCpuTrainer(
            {
              binaryPath: binaryPath!,
              plan: preparation.plan,
              workspaceDir,
              runDirectory: preparation.runDirectory,
              stopFilePath: preparation.stopFilePath,
              trainerOutputWavPath: preparation.trainerOutputWavPath
            },
            {
              onTerminalData: () => undefined,
              onStarted: () => undefined,
              onExit: resolve,
              onError: reject
            }
          )
        })
        expect(exitCode).toBe(0)

        // 4. The model exists, parses, and carries the mapped metadata.
        const modelPath = join(preparation.runDirectory, 'model.nam')
        expect(existsSync(modelPath)).toBe(true)
        const model = JSON.parse(readFileSync(modelPath, 'utf-8')) as Record<string, unknown>
        expect(typeof model.architecture).toBe('string')
        expect(Array.isArray(model.weights)).toBe(true)
        const metadata = model.metadata as Record<string, unknown>
        expect(metadata.name).toBe('Smoke Amp')
        expect(metadata.modeled_by).toBe('NAM-BOT smoke test')
        expect(metadata.gear_type).toBe('amp')
        expect(metadata.tone_type).toBe('clean')
        expect(metadata.nam_cpu_trainer).toBeDefined()

        // 5. The workspace artifacts the UI and reports consume are all there.
        const history = readFileSync(join(workspaceDir, 'esr-history.jsonl'), 'utf-8').trim().split('\n')
        expect(history.length).toBe(6)
        const packedBest = JSON.parse(readFileSync(join(preparation.runDirectory, 'packed_best.json'), 'utf-8'))
        expect(packedBest.submodels).toHaveLength(2)
        const evidence = JSON.parse(readFileSync(join(workspaceDir, 'final-report-evidence.json'), 'utf-8'))
        expect(evidence.metrics).toHaveLength(2)
        expect(evidence.convergence.completionReason).toBe('epoch_limit')

        // 6. The stop file never lingers.
        expect(existsSync(preparation.stopFilePath)).toBe(false)
      } finally {
        rmSync(workRoot, { recursive: true, force: true })
      }
    },
    420_000
  )
})
