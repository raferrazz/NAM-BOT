import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'fs'
import { randomUUID } from 'node:crypto'
import { tmpdir } from 'os'
import { join } from 'path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { runNamCpuTrainer, type NamCpuTrainerProgressEvent } from './runner'
import { buildNamCpuTrainerPlan } from './cliMapper'
import { normalizeConvergenceStatus } from '../../../shared/convergence'
import { defaultJobSpec, builtInTrainingPresets, DEFAULT_PRESET_ID } from '../../../shared/training'
import { defaultSettings } from '../../types'
import { EsrHistoryReader } from '../../jobs/esr-history'

let tempRoot: string

beforeEach(() => {
  tempRoot = mkdtempSync(join(tmpdir(), 'nam-bot-runner-'))
})

afterEach(() => {
  rmSync(tempRoot, { recursive: true, force: true })
})

/**
 * A faithful stand-in for the nam-cpu-trainer executable: it parses the same
 * flags, prints the same console format (including packed submodel headers,
 * epoch lines and --patience stops), honors --stop-file between epochs and
 * writes the .nam beside the -o WAV path.
 */
function writeMockTrainer(options: { epochDelayMs?: number; esr?: (model: number, epoch: number) => number } = {}): string {
  const epochDelayMs = options.epochDelayMs ?? 4
  const esr = options.esr ?? ((model: number, epoch: number) => 0.05 / (epoch + 1) + model * 0.001)
  const script = `#!/usr/bin/env node
const args = process.argv.slice(2)
const value = (flag) => { const i = args.indexOf(flag); return i >= 0 ? args[i + 1] : null }
const assignment = (option) => { const found = args.find((a) => a.startsWith(option + '=')); return found ? found.slice(option.length + 1) : null }

if (args.includes('--version')) { console.log('nam-cpu-trainer v9.9.9-test'); process.exit(0) }
if (args.includes('--gpu-check')) { console.log('The GPU matches the CPU.'); process.exit(0) }

const input = value('-i')
const output = value('-o')
const channels = (value('-c') || '3,8').split(',').map(Number)
const epochs = Number(value('-e') || '4')
const patience = Number(value('--patience') || '0')
const stopFile = value('--stop-file')
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function main() {
  console.log('Training NAM A2 with ' + channels.join(', ') + ' channels' + (channels.length > 1 ? ' (packed into one model)' : ''))
  console.log('Loss: mse:1,mrstft:0.0005')
  if (patience > 0) console.log('Patience: ' + patience + ' epochs without a new best validation ESR')
  const esr = ${esr.toString()}
  let best = null
  let bestEpoch = 0
  for (let model = 0; model < channels.length; model += 1) {
    if (channels.length > 1) {
      console.log('')
      console.log('=== ' + channels[model] + ' channels (model ' + (model + 1) + ' of ' + channels.length + ') ===')
    }
    best = null
    bestEpoch = 0
    for (let epoch = 1; epoch <= epochs; epoch += 1) {
      const value = esr(model, epoch)
      const isBest = best === null || value < best
      if (isBest) { best = value; bestEpoch = epoch }
      console.log('Epoch ' + String(epoch).padStart(3) + ': 0.05s LR: 0.00400 mse/mrstft: ' + value.toFixed(8) + ' esr: ' + value.toFixed(8) + (isBest ? ' *' : ''))
      await sleep(${epochDelayMs})
      if (patience > 0 && epoch - bestEpoch >= patience) {
        console.log('')
        console.log('No improvement in ' + (epoch - bestEpoch) + ' epochs (--patience ' + patience + '): stopping, keeping the best epoch.')
        break
      }
      if (stopFile) {
        const fs = require('node:fs')
        if (fs.existsSync(stopFile)) {
          console.log('')
          console.log('Found the stop file: stopping (keeping the best epoch so far, and skipping any remaining model sizes).')
          try { fs.unlinkSync(stopFile) } catch {}
          return finish(channels.slice(0, model + 1))
        }
      }
    }
  }
  return finish(channels)
}

function finish(trainedChannels) {
  const fs = require('node:fs')
  console.log('')
  console.log('Best ESR: 0.01000000')
  const namPath = output.replace(/\\.wav$/i, '.nam')
  fs.writeFileSync(namPath, JSON.stringify({ architecture: 'WaveNet', weights: [0.5, -0.5], metadata: {} }))
  console.log('Wrote ' + (trainedChannels.length > 1 ? 'packed model' : 'model') + ' (' + trainedChannels.join(', ') + ' channels) to ' + namPath)
}

main().then(() => process.exit(0)).catch((error) => { console.error(String(error)); process.exit(1) })
`
  const path = join(tempRoot, 'mock-nam-cpu-trainer')
  writeFileSync(path, script, 'utf-8')
  chmodSync(path, 0o755)
  return path
}

interface RunHarness {
  workspaceDir: string
  runDirectory: string
  binaryPath: string
  controller: import('../adapter').TrainingProcessController
  exitCode: number | null
  progress: NamCpuTrainerProgressEvent[]
  exited: Promise<number | null>
}

async function launchMockRun(options: {
  trainer?: ReturnType<typeof writeMockTrainer>
  stopping?: import('../../../shared/convergence').TrainingStoppingPolicy
  epochs?: number
  packed?: boolean
  epochDelayMs?: number
  /** Trainer version passed to the plan builder, enabling --patience when >= 0.5.0. */
  trainerVersion?: string
}): Promise<RunHarness> {
  const binaryPath = options.trainer ?? writeMockTrainer({ epochDelayMs: options.epochDelayMs })
  const workspaceDir = join(tempRoot, 'workspace')
  const runDirectory = join(tempRoot, 'output', '2026-12-23-10-00-00')
  mkdirSync(workspaceDir, { recursive: true })
  mkdirSync(runDirectory, { recursive: true })

  const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
  const job = {
    ...structuredClone(defaultJobSpec),
    id: 'job-runner-1',
    createdAt: '2026-12-23T10:00:00.000Z',
    updatedAt: '2026-12-23T10:00:00.000Z',
    inputAudioPath: '/audio/input.wav',
    outputAudioPath: '/audio/output.wav',
    outputRootDir: join(tempRoot, 'output'),
    ...(options.stopping ? { stopping: options.stopping } : {}),
    ...(options.packed === false
      ? { trainingOverrides: { ...defaultJobSpec.trainingOverrides, packedSubmodels: [{ submodelIndex: 0, submodelName: 'channels_3' }] } }
      : {})
  }
  const settings = { ...defaultSettings, trainingBackend: 'nam-cpu-trainer' as const, namCpuTrainerPath: binaryPath }
  const stopFilePath = join(workspaceDir, 'nam-cpu-trainer-stop.flag')
  const trainerOutputWavPath = join(runDirectory, 'model.wav')
  const plan = buildNamCpuTrainerPlan(job, preset, settings, {
    inputWavPath: join(workspaceDir, 'aligned_input.wav'),
    outputWavPath: trainerOutputWavPath,
    stopFilePath
  }, { trainerVersion: options.trainerVersion ?? null })
  if (options.epochs != null) {
    const epochIndex = plan.argv.indexOf('-e')
    plan.argv[epochIndex + 1] = String(options.epochs)
    plan.perModelEpochs = options.epochs
    plan.totalPlannedEpochs = options.epochs * plan.channels.length
  }

  const harness: RunHarness = {
    workspaceDir,
    runDirectory,
    binaryPath,
    controller: null as unknown as RunHarness['controller'],
    exitCode: null,
    progress: [],
    exited: Promise.resolve(null)
  }

  const exited = new Promise<number | null>((resolve) => {
    void runNamCpuTrainer(
      {
        binaryPath,
        plan,
        workspaceDir,
        runDirectory,
        stopFilePath,
        trainerOutputWavPath
      },
      {
        onTerminalData: () => undefined,
        onStarted: () => undefined,
        onExit: (code) => {
          harness.exitCode = code
          resolve(code)
        },
        onError: (error) => {
          harness.exitCode = -1
          resolve(-1)
          throw error
        },
        onProgress: (event) => {
          harness.progress.push(event)
        }
      }
    ).then((controller) => {
      harness.controller = controller
    })
  })
  harness.exited = exited
  return harness
}

describe('runNamCpuTrainer', () => {
  it.skipIf(process.platform === 'win32')('bridges a packed run into NAM-BOT artifacts', async () => {
    const harness = await launchMockRun({
      epochs: 3,
      stopping: { mode: 'fixed', level: 'balanced', maxEpochs: null }
    })
    const code = await harness.exited
    expect(code).toBe(0)

    // ESR history uses global epoch numbering with per-submodel records.
    const reader = new EsrHistoryReader(join(harness.workspaceDir, 'esr-history.jsonl'))
    const records = reader.read()
    expect(records).toHaveLength(6)
    expect(records.map((record) => record.epoch)).toEqual([1, 2, 3, 4, 5, 6])
    expect(records[0].models[0]).toMatchObject({ submodelIndex: 0, submodelName: 'A2 Lite (3 ch)' })
    expect(records[3].models[0]).toMatchObject({ submodelIndex: 1, submodelName: 'A2 Full (8 ch)' })

    // The convergence status file matches the shared normalizer.
    const convergence = JSON.parse(readFileSync(join(harness.workspaceDir, 'training-controls', 'convergence.json'), 'utf-8'))
    expect(normalizeConvergenceStatus(convergence)).toBeDefined()
    expect(convergence.completionReason).toBe('epoch_limit')
    expect(convergence.phase).toBe('finished')
    expect(convergence.policy.mode).toBe('fixed')

    // Packed best metadata feeds the checkpoint summary and ESR file naming.
    const packedBest = JSON.parse(readFileSync(join(harness.runDirectory, 'packed_best.json'), 'utf-8'))
    expect(packedBest.submodels).toHaveLength(2)
    expect(packedBest.submodels[0]).toMatchObject({ submodel_index: 0, submodel_name: 'A2 Lite (3 ch)', checkpoint_path: null })
    expect(typeof packedBest.submodels[0].best_metric).toBe('number')

    // Final report evidence mirrors the Python trainer's artifact.
    const evidence = JSON.parse(readFileSync(join(harness.workspaceDir, 'final-report-evidence.json'), 'utf-8'))
    expect(evidence.history).toHaveLength(6)
    expect(evidence.metrics).toHaveLength(2)
    expect(evidence.metrics[1]).toMatchObject({ submodelIndex: 1, submodelName: 'A2 Full (8 ch)', epoch: 3 })

    // The trainer's model lands in the run directory as model.nam.
    const modelPath = join(harness.runDirectory, 'model.nam')
    expect(existsSync(modelPath)).toBe(true)
    const model = JSON.parse(readFileSync(modelPath, 'utf-8'))
    expect(model.architecture).toBe('WaveNet')
    expect(Array.isArray(model.weights)).toBe(true)

    // Controls were ready from the start, and the stop file is cleaned up.
    expect(existsSync(join(harness.workspaceDir, 'training-controls', 'ready.json'))).toBe(true)
    expect(existsSync(join(harness.workspaceDir, 'nam-cpu-trainer-stop.flag'))).toBe(false)

    // Structured progress carried global epochs and both submodels, plus the
    // per-epoch timing the trainer prints (feeding the speed/ETA estimate).
    const epochEvents = harness.progress.filter((event) => event.type === 'epoch')
    expect(epochEvents).toHaveLength(6)
    expect(epochEvents[5]).toMatchObject({ globalEpoch: 6, localEpoch: 3, submodelIndex: 1 })
    expect(epochEvents.every((event) => event.epochSeconds === 0.05)).toBe(true)
    const submodelEvents = harness.progress.filter((event) => event.type === 'submodel')
    expect(submodelEvents).toHaveLength(2)
  }, 30_000)

  it.skipIf(process.platform === 'win32')('stops at convergence and records the reason', async () => {
    // Slowly settling ESR for both models; balanced convergence has a 150
    // epoch minimum, so use a policy with a low enough max and slow decay.
    // The decay is slow enough that model one never reaches the stricter
    // thorough threshold during its 600 epochs, so the achieved level stays
    // at the selected (balanced) one. --patience never fires because every
    // epoch improves on the last.
    //
    // The trainer checks its stop file once per epoch, so the runner must
    // process an epoch line and write the stop file well before the trainer
    // outruns the decision: balanced qualification lands around epoch 487 of
    // model one's 600, leaving ~113 epochs of slack. The 2ms epoch pacing
    // keeps the mock trainer far slower than the runner's per-epoch work
    // (which throttles its status-file writes), so the stop file always
    // lands inside that window even on a fully loaded CI runner.
    const trainer = writeMockTrainer({
      epochDelayMs: 2,
      esr: (model: number, epoch: number) => 0.01 + 0.5 * Math.exp(-epoch / 50) + model * 0.001
    })
    const harness = await launchMockRun({
      trainer,
      epochs: 600,
      stopping: { mode: 'convergence', level: 'balanced', maxEpochs: 1200 },
      trainerVersion: '0.5.0'
    })
    const code = await harness.exited
    expect(code).toBe(0)

    const convergence = JSON.parse(readFileSync(join(harness.workspaceDir, 'training-controls', 'convergence.json'), 'utf-8'))
    expect(convergence.completionReason).toBe('convergence')
    expect(convergence.achievedLevel).toBe('balanced')
    expect(normalizeConvergenceStatus(convergence)).toBeDefined()
    expect(existsSync(join(harness.runDirectory, 'model.nam'))).toBe(true)

    // The run stopped before the epoch cap.
    const reader = new EsrHistoryReader(join(harness.workspaceDir, 'esr-history.jsonl'))
    const records = reader.read()
    expect(records.length).toBeGreaterThan(0)
    expect(records.length).toBeLessThan(1200)
  }, 60_000)

  it.skipIf(process.platform === 'win32')('keeps monitoring after a patience stop and ends the run when the last size settles', async () => {
    // The regression behind "0.00% recent improvement but it never stopped":
    // with --patience (balanced = 100), the first packed size stops itself
    // after 100 epochs without a new best ESR. That patience stop used to
    // freeze the run-level stopping flag, so the last size trained to the
    // epoch cap with no convergence monitoring at all. Now the second size
    // still gets monitored, and its own patience stop ends the whole run.
    //
    // The ESR settles hard at epoch 7 (a floor plus a constant offset), so
    // each size's last new best is epoch 7 and --patience 100 stops it at
    // epoch 107 - long before windowed qualification could (its 150-epoch
    // minimum has not even been reached), which makes the patience path the
    // one under test.
    const trainer = writeMockTrainer({
      epochDelayMs: 1,
      esr: (model: number, epoch: number) => (0.01 + model * 0.001) + Math.max(0.0005, 0.5 * Math.exp(-epoch))
    })
    const harness = await launchMockRun({
      trainer,
      epochs: 2000,
      stopping: { mode: 'convergence', level: 'balanced', maxEpochs: 2000 },
      trainerVersion: '0.5.0'
    })
    const code = await harness.exited
    expect(code).toBe(0)

    // Both sizes settled by patience at epoch 107 (best at epoch 7), so the
    // run ended far below the 2000-epoch cap.
    const reader = new EsrHistoryReader(join(harness.workspaceDir, 'esr-history.jsonl'))
    const records = reader.read()
    expect(records).toHaveLength(214)
    expect(records[106].models[0]).toMatchObject({ submodelIndex: 0, submodelName: 'A2 Lite (3 ch)' })
    expect(records[107].models[0]).toMatchObject({ submodelIndex: 1, submodelName: 'A2 Full (8 ch)' })

    const convergence = JSON.parse(readFileSync(join(harness.workspaceDir, 'training-controls', 'convergence.json'), 'utf-8'))
    expect(convergence.completionReason).toBe('convergence')
    expect(convergence.phase).toBe('finished')
    expect(convergence.message).toContain('settled')
    expect(normalizeConvergenceStatus(convergence)).toBeDefined()
    expect(existsSync(join(harness.runDirectory, 'model.nam'))).toBe(true)

    // The monitor saw the second size's epochs (validatedEpochs is per size).
    expect(convergence.validatedEpochs).toBe(107)
  }, 60_000)

  it.skipIf(process.platform === 'win32')('honors a finish control request from the training-controls protocol', async () => {
    const harness = await launchMockRun({ epochs: 400, epochDelayMs: 8 })
    try {
      // Wait for the run to make progress, then request a graceful finish.
      await new Promise<void>((resolve) => {
        const check = () => {
          if (harness.progress.some((event) => event.type === 'epoch' && event.globalEpoch != null && event.globalEpoch >= 3)) {
            resolve()
          } else {
            setTimeout(check, 10)
          }
        }
        check()
      })

      const id = randomUUID()
      const controlDir = join(harness.workspaceDir, 'training-controls')
      writeFileSync(
        join(controlDir, 'request.json'),
        JSON.stringify({ id, action: 'finish', expiresAt: (Date.now() + 60_000) / 1000 }),
        'utf-8'
      )

      const started = Date.now()
      let response: Record<string, unknown> | null = null
      while (Date.now() - started < 30_000) {
        if (existsSync(join(controlDir, `${id}.json`))) {
          response = JSON.parse(readFileSync(join(controlDir, `${id}.json`), 'utf-8'))
          break
        }
        await new Promise((resolve) => setTimeout(resolve, 50))
      }
      expect(response).not.toBeNull()
      expect(response!.ok).toBe(true)
      expect(typeof response!.epoch).toBe('number')

      const code = await harness.exited
      expect(code).toBe(0)
      expect(existsSync(join(harness.runDirectory, 'model.nam'))).toBe(true)
    } finally {
      await harness.controller.forceKill()
    }
  }, 60_000)

  it.skipIf(process.platform === 'win32')('exports a mid-run model by finishing the run, like the real trainer must', async () => {
    const harness = await launchMockRun({ epochs: 400, epochDelayMs: 8 })
    try {
      await new Promise<void>((resolve) => {
        const check = () => {
          if (harness.progress.some((event) => event.type === 'epoch' && (event.globalEpoch ?? 0) >= 3)) {
            resolve()
          } else {
            setTimeout(check, 10)
          }
        }
        check()
      })

      const id = randomUUID()
      const controlDir = join(harness.workspaceDir, 'training-controls')
      writeFileSync(
        join(controlDir, 'request.json'),
        JSON.stringify({ id, action: 'export', expiresAt: (Date.now() + 60_000) / 1000 }),
        'utf-8'
      )

      const started = Date.now()
      let response: Record<string, unknown> | null = null
      while (Date.now() - started < 30_000) {
        if (existsSync(join(controlDir, `${id}.json`))) {
          response = JSON.parse(readFileSync(join(controlDir, `${id}.json`), 'utf-8'))
          break
        }
        await new Promise((resolve) => setTimeout(resolve, 50))
      }
      expect(response).not.toBeNull()
      expect(response!.ok).toBe(true)
      expect(response!.reportEvidence).toBeDefined()
      expect(existsSync(join(controlDir, id, 'model.nam'))).toBe(true)
      const exported = JSON.parse(readFileSync(join(controlDir, id, 'model.nam'), 'utf-8'))
      expect(exported.architecture).toBe('WaveNet')

      const code = await harness.exited
      expect(code).toBe(0)
    } finally {
      await harness.controller.forceKill()
    }
  }, 60_000)

  it.skipIf(process.platform === 'win32')('force-kills the process tree when asked', async () => {
    const harness = await launchMockRun({ epochs: 2000, epochDelayMs: 20 })
    await new Promise<void>((resolve) => {
      const check = () => {
        if (harness.progress.some((event) => event.type === 'epoch')) {
          resolve()
        } else {
          setTimeout(check, 10)
        }
      }
      check()
    })
    const killed = await harness.controller.forceKill()
    expect(killed).toBe(true)
    const code = await harness.exited
    expect(code).not.toBe(0)
    expect(existsSync(join(harness.runDirectory, 'model.nam'))).toBe(false)
  }, 30_000)
})
