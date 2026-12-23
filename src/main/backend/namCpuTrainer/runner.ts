// The nam-cpu-trainer process runner: spawns the native binary, translates its
// console output into NAM-BOT's live job state, writes every workspace/run
// artifact the app expects (esr-history.jsonl, training-controls, packed_best,
// final-report-evidence.json, model.nam) and terminates the process tree
// reliably on every platform.

import { ChildProcess, execFileSync, spawn } from 'child_process'
import { appendFileSync, copyFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'fs'
import { join } from 'path'
import log from 'electron-log/main'
import type { RunHooks, TrainingProcessController } from '../adapter'
import { atomicWriteJsonSync } from '../../persistence/atomicFile'
import { TRAINING_METRICS_FILENAME } from '../training-metrics-script'
import type { JobEsrEpoch } from '../../../shared/training'
import type { TrainingCompletionReason } from '../../../shared/convergence'
import { NamCpuTrainerConvergenceMonitor } from './convergenceMonitor'
import { parseTrainerLine, splitTrainerChunk, TrainerLineUpdate } from './progressParser'
import type { NamCpuTrainerPlan } from './cliMapper'

export type NamCpuTrainerHooks = RunHooks & {
  /** Structured progress parsed from the trainer's output, after onTerminalData. */
  onProgress?: (event: NamCpuTrainerProgressEvent) => void
}

export interface NamCpuTrainerProgressEvent {
  type: 'epoch' | 'submodel' | 'device' | 'complete' | 'stopping' | 'notice'
  /** Run-wide epoch counter (packed runs train sizes one after another). */
  globalEpoch?: number
  totalEpochs?: number | null
  /** The epoch number as printed for the model currently training. */
  localEpoch?: number
  /** Wall-clock seconds the trainer reported for this epoch, when printed. */
  epochSeconds?: number | null
  esr?: number | null
  newBest?: boolean
  submodelIndex?: number | null
  submodelName?: string | null
  message?: string
  device?: 'gpu' | 'cpu'
  deviceDetail?: string
  /** For notices: which trainer condition was spotted (e.g. the --tune hint). */
  notice?: 'tune-warning'
}

export interface NamCpuTrainerRunArgs {
  binaryPath: string
  plan: NamCpuTrainerPlan
  workspaceDir: string
  runDirectory: string
  stopFilePath: string
  /** The aligned capture WAV passed to -o; the trainer writes its .nam beside it. */
  trainerOutputWavPath: string
  cwd?: string
}

const CONTROL_POLL_INTERVAL_MS = 250
/** Keep answering control requests briefly after the trainer exits, so an
 * export followed by "finish training" gets its confirmation. */
const CONTROL_GRACE_PERIOD_MS = 120_000
/**
 * Live status files are coalesced to this cadence. The queue manager polls
 * training-controls/convergence.json and packed_best.json on a 2 second timer,
 * while every atomic write costs two fsyncs (the temp file plus the .bak), so
 * writing both on every epoch line can make the runner fall behind a fast
 * trainer: nam-cpu-trainer checks its stop file once per epoch, and a runner
 * that lags by more epochs than remain cannot stop the run at convergence.
 * Transitions (model changes, qualification, patience stops, finishes) always
 * flush immediately, and finalizeArtifacts() forces a final write of both.
 */
const STATUS_WRITE_INTERVAL_MS = 500

interface PendingControlRequest {
  id: string
  action: 'export' | 'finish'
  expiresAtMs: number
}

// ---------------------------------------------------------------------------
// Cross-platform process termination (mirrors the Conda PTY helpers)
// ---------------------------------------------------------------------------

function taskkill(pid: number): boolean {
  try {
    execFileSync('taskkill', ['/PID', String(pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
    return true
  } catch (error) {
    log.warn('taskkill failed:', error)
    return false
  }
}

function forceKillProcessTree(proc: ChildProcess): boolean {
  if (!proc.pid) {
    return true
  }
  if (process.platform === 'win32') {
    return taskkill(proc.pid)
  }
  try {
    process.kill(-proc.pid, 'SIGKILL')
    return true
  } catch (error) {
    log.warn('Failed to SIGKILL process group, falling back to child.kill():', error)
    try {
      return proc.kill('SIGKILL')
    } catch (innerError) {
      log.warn('Failed to SIGKILL child process:', innerError)
      return false
    }
  }
}

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

export function runNamCpuTrainer(
  args: NamCpuTrainerRunArgs,
  hooks: NamCpuTrainerHooks,
  signal?: AbortSignal
): Promise<TrainingProcessController> {
  return new Promise((resolve, reject) => {
    const { plan, workspaceDir, runDirectory } = args
    const controlDir = join(workspaceDir, 'training-controls')
    const historyPath = join(workspaceDir, TRAINING_METRICS_FILENAME)
    const packedBestPath = join(runDirectory, 'packed_best.json')
    const evidencePath = join(workspaceDir, 'final-report-evidence.json')

    const models = plan.submodels.map((submodel, index) => ({
      key: String(submodel.submodelIndex),
      name: submodel.submodelName ?? `Model ${index + 1}`
    }))
    const monitor = new NamCpuTrainerConvergenceMonitor(
      models,
      {
        ...plan.stopping,
        maxEpochs: plan.stopping.mode === 'convergence'
          ? (plan.stopping.maxEpochs ?? plan.perModelEpochs) * Math.max(1, plan.submodels.length)
          : plan.stopping.maxEpochs
      },
      plan.stopping.mode === 'fixed' ? plan.totalPlannedEpochs : null
    )

    // --- live run state -----------------------------------------------------
    let activeSubmodelIndex = 0
    let completedEpochsByEarlierModels = 0
    let activeLocalEpoch = 0
    let stepCounter = 0
    const esrHistory: JobEsrEpoch[] = []
    const bestBySubmodel = new Map<string, { esr: number; localEpoch: number; step: number }>()
    let bestEsrOverall: number | null = null
    let writtenModelPath: string | null = null
    let stopping = false
    let controlTimer: NodeJS.Timeout | null = null
    let pendingExport: PendingControlRequest | null = null
    let child: ChildProcess | null = null
    let trainerExited = false
    let controlGraceTimer: NodeJS.Timeout | null = null

    const submodelPlan = (index: number) => plan.submodels[Math.min(index, plan.submodels.length - 1)]

    /**
     * Map a trainer submodel header onto the plan's submodel with the same
     * channel count (the trainer prints its own training order, smallest
     * first, which may differ from the plan's order). Falls back to position.
     */
    const submodelIndexForHeader = (position: number, channels: number): number => {
      const byChannels = plan.submodels.findIndex((submodel) => submodel.channels === channels)
      return byChannels >= 0 ? byChannels : Math.min(position, plan.submodels.length - 1)
    }

    let lastConvergenceWriteAt = 0
    let lastPackedBestWriteAt = 0

    const writeConvergenceStatus = (force = false): void => {
      if (!force && Date.now() - lastConvergenceWriteAt < STATUS_WRITE_INTERVAL_MS) {
        return
      }
      try {
        mkdirSync(controlDir, { recursive: true })
        atomicWriteJsonSync(join(controlDir, 'convergence.json'), monitor.status())
        lastConvergenceWriteAt = Date.now()
      } catch (error) {
        log.warn('Could not write convergence status:', error)
      }
    }

    const writePackedBest = (force = false): void => {
      if (!force && Date.now() - lastPackedBestWriteAt < STATUS_WRITE_INTERVAL_MS) {
        return
      }
      const submodels = plan.submodels.map((submodel) => {
        const key = String(submodel.submodelIndex)
        const best = bestBySubmodel.get(key)
        return {
          submodel_index: submodel.submodelIndex,
          submodel_name: submodel.submodelName,
          best_metric: best ? best.esr : null,
          epoch: best ? best.localEpoch - 1 : null,
          step: best ? best.step : null,
          checkpoint_path: null
        }
      })
      try {
        atomicWriteJsonSync(packedBestPath, { submodels })
        lastPackedBestWriteAt = Date.now()
      } catch (error) {
        log.warn('Could not write packed best metadata:', error)
      }
    }

    const appendHistoryRecord = (record: JobEsrEpoch): void => {
      esrHistory.push(record)
      try {
        appendFileSync(historyPath, `${JSON.stringify(record)}\n`, 'utf-8')
      } catch (error) {
        log.warn('Could not append to ESR history:', error)
      }
    }

    const requestGracefulStop = (): void => {
      stopping = true
      try {
        writeFileSync(args.stopFilePath, '', 'utf-8')
      } catch (error) {
        log.warn('Could not create the stop file; sending SIGINT instead:', error)
        try {
          child?.kill('SIGINT')
        } catch (innerError) {
          log.warn('SIGINT fallback failed:', innerError)
        }
      }
    }

    const respondControl = (id: string, payload: Record<string, unknown>): void => {
      try {
        atomicWriteJsonSync(join(controlDir, `${id}.json`), payload)
      } catch (error) {
        log.warn('Could not write training control response:', error)
      }
    }

    const reportEvidence = (): Record<string, unknown> => ({
      capturedAt: new Date().toISOString(),
      history: esrHistory,
      metrics: plan.submodels.flatMap((submodel) => {
        const best = bestBySubmodel.get(String(submodel.submodelIndex))
        if (!best) {
          return []
        }
        return [{
          submodelIndex: plan.packed ? submodel.submodelIndex : null,
          submodelName: plan.packed ? submodel.submodelName : null,
          epoch: best.localEpoch,
          esr: best.esr
        }]
      }),
      convergence: monitor.status()
    })

    const finalizeArtifacts = (exitCode: number | null): void => {
      trainerExited = true
      // Keep the control poll for a grace period so a "finish" request that
      // follows an export still gets its confirmation.
      if (controlTimer) {
        if (controlGraceTimer) clearTimeout(controlGraceTimer)
        controlGraceTimer = setTimeout(stopControlPolling, CONTROL_GRACE_PERIOD_MS)
      }

      if (monitor.status().completionReason == null) {
        const limit = plan.stopping.mode === 'fixed'
          ? plan.totalPlannedEpochs
          : (plan.stopping.maxEpochs ?? plan.perModelEpochs) * Math.max(1, plan.submodels.length)
        const globalEpoch = completedEpochsByEarlierModels + activeLocalEpoch
        const reason: TrainingCompletionReason = exitCode === 0 && limit != null && globalEpoch >= limit
          ? (plan.stopping.mode === 'fixed' ? 'epoch_limit' : 'safety_cap')
          : 'trainer'
        monitor.finish(reason)
      }
      monitor.markFinished()
      writeConvergenceStatus(true)
      writePackedBest(true)

      try {
        atomicWriteJsonSync(evidencePath, reportEvidence())
      } catch (error) {
        log.warn('Could not write final report evidence:', error)
      }

      // Locate the model the trainer wrote (beside the -o WAV) and publish it
      // into the run directory as model.nam, the name NAM-BOT's publisher expects.
      const expectedModelPath = `${args.trainerOutputWavPath.replace(/\.wav$/i, '')}.nam`
      const sourceModelPath = existsSync(expectedModelPath) ? expectedModelPath : writtenModelPath
      if (sourceModelPath && existsSync(sourceModelPath)) {
        const publishedModelPath = join(runDirectory, 'model.nam')
        try {
          if (sourceModelPath !== publishedModelPath) {
            if (existsSync(publishedModelPath)) {
              rmSync(publishedModelPath, { force: true })
            }
            renameSync(sourceModelPath, publishedModelPath)
          }
          writtenModelPath = publishedModelPath
        } catch (error) {
          log.warn('Could not move the trained model into the run directory:', error)
          writtenModelPath = sourceModelPath
        }
      } else {
        writtenModelPath = sourceModelPath ?? writtenModelPath
      }

      if (pendingExport && writtenModelPath) {
        const exportDir = join(controlDir, pendingExport.id)
        try {
          mkdirSync(exportDir, { recursive: true })
          copyFileSync(writtenModelPath, join(exportDir, 'model.nam'))
          respondControl(pendingExport.id, {
            ok: true,
            epoch: completedEpochsByEarlierModels + activeLocalEpoch,
            reportEvidence: reportEvidence()
          })
        } catch (error) {
          respondControl(pendingExport.id, {
            ok: false,
            error: `The model could not be copied for the export: ${error instanceof Error ? error.message : String(error)}`
          })
        }
        pendingExport = null
      }

      rmSync(args.stopFilePath, { force: true })
    }

    const handleControlRequests = (): void => {
      const requestPath = join(controlDir, 'request.json')
      if (!existsSync(requestPath)) {
        return
      }
      let request: PendingControlRequest | null = null
      try {
        const parsed = JSON.parse(readFileSync(requestPath, 'utf-8')) as Record<string, unknown>
        rmSync(requestPath, { force: true })
        if (typeof parsed.id === 'string' && /^[0-9a-f-]{36}$/i.test(parsed.id)
          && (parsed.action === 'export' || parsed.action === 'finish')) {
          request = {
            id: parsed.id,
            action: parsed.action,
            expiresAtMs: typeof parsed.expiresAt === 'number' ? parsed.expiresAt * 1000 : Date.now() + 180_000
          }
        }
      } catch (error) {
        log.warn('Could not read training control request:', error)
        return
      }
      if (!request) {
        return
      }
      if (Date.now() > request.expiresAtMs) {
        respondControl(request.id, { ok: false, error: 'The training command expired. Please try again.' })
        return
      }

      if (request.action === 'finish') {
        if (trainerExited) {
          respondControl(request.id, { ok: true, epoch: completedEpochsByEarlierModels + activeLocalEpoch })
          return
        }
        monitor.finish('manual')
        writeConvergenceStatus(true)
        requestGracefulStop()
        respondControl(request.id, { ok: true, epoch: completedEpochsByEarlierModels + activeLocalEpoch })
        hooks.onProgress?.({
          type: 'stopping',
          message: 'nam-cpu-trainer will finish after the current epoch and keep the best model so far.'
        })
        return
      }

      // Export: nam-cpu-trainer only writes its model when training ends, so a
      // mid-run export finishes the run (with the best epoch) and publishes it.
      if (pendingExport) {
        respondControl(request.id, { ok: false, error: 'Another export is already finishing this run.' })
        return
      }
      if (trainerExited) {
        respondControl(request.id, { ok: false, error: 'Training has already ended; use the final model in the output folder.' })
        return
      }
      pendingExport = request
      monitor.finish('manual')
      writeConvergenceStatus(true)
      requestGracefulStop()
      hooks.onProgress?.({
        type: 'stopping',
        message: 'nam-cpu-trainer writes its model when training ends. The run is finishing now to export the best model so far.'
      })
    }

    const stopControlPolling = (): void => {
      if (controlTimer) {
        clearInterval(controlTimer)
        controlTimer = null
      }
      if (controlGraceTimer) {
        clearTimeout(controlGraceTimer)
        controlGraceTimer = null
      }
    }

    const applyTrainerUpdate = (update: TrainerLineUpdate): void => {
      if (update.kind === 'submodel') {
        // Map the trainer's header onto the plan submodel with the same channel
        // count: the trainer trains smallest-first, which usually matches the
        // plan's order but need not (custom presets may list sizes differently).
        const mappedIndex = submodelIndexForHeader(update.submodelPosition - 1, update.channels)
        if (mappedIndex !== activeSubmodelIndex) {
          completedEpochsByEarlierModels += activeLocalEpoch
          activeSubmodelIndex = mappedIndex
          activeLocalEpoch = 0
        }
        const submodel = submodelPlan(activeSubmodelIndex)
        monitor.beginModel(String(submodel.submodelIndex))
        writeConvergenceStatus(true)
        hooks.onProgress?.({
          type: 'submodel',
          submodelIndex: plan.packed ? submodel.submodelIndex : null,
          submodelName: plan.packed ? submodel.submodelName : null,
          message: plan.packed
            ? `Training ${submodel.submodelName ?? `model ${activeSubmodelIndex + 1}`} (${submodel.channels} channels), model ${update.submodelPosition} of ${update.totalSubmodels}.`
            : undefined
        })
        return
      }

      if (update.kind === 'epoch') {
        activeLocalEpoch = Math.max(activeLocalEpoch, update.epoch)
        const globalEpoch = completedEpochsByEarlierModels + update.epoch
        const submodel = submodelPlan(activeSubmodelIndex)
        const key = String(submodel.submodelIndex)
        stepCounter += 1

        if (update.validationEsr != null) {
          const record: JobEsrEpoch = {
            epoch: globalEpoch,
            step: stepCounter,
            models: [{
              submodelIndex: plan.packed ? submodel.submodelIndex : null,
              submodelName: plan.packed ? submodel.submodelName : null,
              esr: update.validationEsr
            }]
          }
          appendHistoryRecord(record)

          const currentBest = bestBySubmodel.get(key)
          if (!currentBest || update.validationEsr < currentBest.esr) {
            bestBySubmodel.set(key, { esr: update.validationEsr, localEpoch: update.epoch, step: stepCounter })
            writePackedBest()
          }
          bestEsrOverall = bestEsrOverall == null ? update.validationEsr : Math.min(bestEsrOverall, update.validationEsr)

          if (!stopping && !monitor.isFinished) {
            const shouldStop = monitor.observe(globalEpoch, key, update.epoch, update.validationEsr)
            if (shouldStop) {
              monitor.finish('convergence')
              writeConvergenceStatus(true)
              writePackedBest(true)
              requestGracefulStop()
              hooks.onProgress?.({
                type: 'stopping',
                message: 'Convergence reached. nam-cpu-trainer will finish after the current epoch, keeping the best model.'
              })
            } else {
              writeConvergenceStatus()
            }
          }
        }

        hooks.onProgress?.({
          type: 'epoch',
          globalEpoch,
          localEpoch: update.epoch,
          totalEpochs: plan.totalPlannedEpochs,
          epochSeconds: update.epochSeconds,
          esr: update.validationEsr,
          newBest: update.newBest,
          submodelIndex: plan.packed ? submodel.submodelIndex : null,
          submodelName: plan.packed ? submodel.submodelName : null
        })
        return
      }

      if (update.kind === 'device') {
        hooks.onProgress?.({
          type: 'device',
          device: update.device,
          deviceDetail: update.detail,
          message: update.detail
        })
        return
      }

      if (update.kind === 'complete') {
        if (update.bestEsr != null) {
          bestEsrOverall = bestEsrOverall == null ? update.bestEsr : Math.min(bestEsrOverall, update.bestEsr)
        }
        if (update.modelPath) {
          writtenModelPath = update.modelPath
        }
        hooks.onProgress?.({
          type: 'complete',
          message: update.modelPath ? `nam-cpu-trainer wrote the model to ${update.modelPath}` : undefined
        })
        return
      }

      if (update.kind === 'stopping') {
        if (update.reason === 'patience') {
          // A patience stop only ends the size currently training; the trainer
          // keeps going with any remaining sizes. It must NOT set the run-level
          // `stopping` flag: that flag disables convergence monitoring for the
          // rest of the run, which is exactly what made auto-convergence runs
          // keep training to the epoch cap after the first size settled.
          const submodel = submodelPlan(activeSubmodelIndex)
          const submodelName = submodel.submodelName ?? `model ${activeSubmodelIndex + 1}`
          const endsRun = monitor.notePatienceStop()
          if (endsRun && plan.stopping.mode === 'convergence' && !monitor.isFinished) {
            const epochs = update.epochsWithoutImprovement
            monitor.finish(
              'convergence',
              `${submodelName} settled${epochs != null ? ` (no new best validation ESR in ${epochs} epochs)` : ''}; ` +
                'this was the last model size, so the run finishes here, keeping the best models.'
            )
          }
          writeConvergenceStatus(true)
          hooks.onProgress?.({
            type: 'stopping',
            message: endsRun
              ? `${submodelName} settled with no new best validation ESR; the run is finishing and the best models are kept.`
              : `${submodelName} settled early (patience); nam-cpu-trainer moves on to the next model size.`
          })
          return
        }
        stopping = true
        return
      }

      if (update.kind === 'notice' && update.notice === 'tune-warning') {
        hooks.onProgress?.({
          type: 'notice',
          notice: 'tune-warning',
          message: 'nam-cpu-trainer has not been tuned for this computer yet, so training may be slower than it could be. ' +
            'Run "Tune for this computer" under Settings > Training engine (about 20 seconds) to find the fastest setup.'
        })
        return
      }
    }

    // --- launch -------------------------------------------------------------
    mkdirSync(controlDir, { recursive: true })
    try {
      atomicWriteJsonSync(join(controlDir, 'ready.json'), { ready: true })
      writeConvergenceStatus(true)
      writePackedBest(true)
    } catch (error) {
      log.warn('Could not initialize training controls:', error)
    }

    try {
      rmSync(args.stopFilePath, { force: true })
      log.info('Running nam-cpu-trainer:', args.binaryPath, plan.argv.join(' '))
      child = spawn(args.binaryPath, plan.argv, {
        shell: false,
        windowsHide: true,
        cwd: args.cwd ?? args.workspaceDir,
        detached: process.platform !== 'win32'
      })
    } catch (error) {
      const runtimeError = error instanceof Error ? error : new Error('The nam-cpu-trainer process could not be started.')
      hooks.onError(runtimeError)
      reject(runtimeError)
      return
    }

    if (child.pid) {
      hooks.onStarted(child.pid)
    }

    let stdoutPending = ''
    let stderrPending = ''
    let exited = false

    const handleStreamChunk = (chunk: string, stream: 'stdout' | 'stderr'): void => {
      hooks.onTerminalData(chunk)
      const pending = stream === 'stdout' ? stdoutPending : stderrPending
      const { lines, pending: nextPending } = splitTrainerChunk(chunk, pending)
      if (stream === 'stdout') {
        stdoutPending = nextPending
      } else {
        stderrPending = nextPending
      }
      for (const line of lines) {
        const update = parseTrainerLine(line)
        if (update) {
          applyTrainerUpdate(update)
        }
      }
    }

    child.stdout?.on('data', (data: Buffer | string) => handleStreamChunk(data.toString(), 'stdout'))
    child.stderr?.on('data', (data: Buffer | string) => handleStreamChunk(data.toString(), 'stderr'))

    controlTimer = setInterval(handleControlRequests, CONTROL_POLL_INTERVAL_MS)

    const flushPendingLines = (): void => {
      for (const [pending, stream] of [[stdoutPending, 'stdout'], [stderrPending, 'stderr']] as const) {
        if (pending) {
          const update = parseTrainerLine(pending)
          if (update) {
            applyTrainerUpdate(update)
          }
          if (stream === 'stdout') stdoutPending = ''
          else stderrPending = ''
        }
      }
    }

    child.on('error', (error: Error) => {
      if (exited) return
      exited = true
      log.error('nam-cpu-trainer process error:', error)
      finalizeArtifacts(null)
      hooks.onError(error)
    })

    child.on('close', (code: number | null) => {
      if (exited) return
      exited = true
      flushPendingLines()
      finalizeArtifacts(code)
      log.info(`nam-cpu-trainer exited for workspace ${workspaceDir} with code ${code}`)
      hooks.onExit(code)
    })

    const handleAbort = (): void => {
      if (child && !exited) {
        forceKillProcessTree(child)
      }
    }
    signal?.addEventListener('abort', handleAbort, { once: true })

    resolve({
      cancel: () => {
        log.info('Requesting graceful stop for the nam-cpu-trainer process')
        if (!trainerExited) {
          requestGracefulStop()
        }
      },
      forceKill: () => {
        log.info('Force-killing the nam-cpu-trainer process tree')
        if (!child || exited) return Promise.resolve(true)
        return Promise.resolve(forceKillProcessTree(child))
      },
      forceKillSync: () => {
        log.info('Synchronously force-killing the nam-cpu-trainer process tree')
        if (child && !exited) {
          forceKillProcessTree(child)
        }
      }
    })
  })
}
