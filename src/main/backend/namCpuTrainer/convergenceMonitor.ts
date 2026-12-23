// TypeScript port of NAM-BOT's ConvergenceMonitor (src/main/backend/convergence-script.ts),
// adapted for nam-cpu-trainer. The Python trainer trains every packed submodel
// each epoch, so its monitor only stops once every model has settled. nam-cpu-
// trainer trains model sizes one after another, and its stop file ends the
// whole run while skipping any remaining sizes, so this port:
//   - evaluates convergence for the model CURRENTLY training (earlier sizes
//     are frozen once the trainer moves on; later sizes are not penalized for
//     not having started),
//   - tracks the actively-training size explicitly (set by beginModel() when
//     the trainer announces a size, and by observe() as a fallback), because
//     the trainer's training order (smallest first) need not match the plan's
//     submodel order,
//   - stops the run through the stop file only when the LAST size converges
//     (writing it earlier would skip sizes that have not trained yet); "last"
//     means every planned size has started, so the current one must be final,
//   - relies on the trainer's --patience (passed by the CLI mapper when the
//     trainer supports it) to stop each earlier size on its own; a patience
//     stop is reported through notePatienceStop() and counts as that size
//     converging, and when it lands on the final size the whole run is over.

import {
  CONVERGENCE_CONFIRMATIONS,
  CONVERGENCE_RULES,
  CONVERGENCE_VERSION,
  type ConvergenceLevel,
  type ConvergenceLevelStatus,
  type ConvergenceStatus,
  type TrainingCompletionReason,
  type TrainingStoppingPolicy
} from '../../../shared/convergence'

export interface ConvergenceModelRef {
  key: string
  name: string
}

interface ModelRow {
  esr: number
  best: number
}

/** How a model's training ended, once the trainer moved past it (or stopped). */
type ModelCompletion = 'advanced' | 'patience' | 'run-end'

interface ModelState {
  ref: ConvergenceModelRef
  /** Zero-based position in the trainer's training order. */
  position: number
  localEpoch: number
  validated: number
  best: number
  rows: ModelRow[]
  /** True once the trainer began training this size (heard its header or an epoch). */
  started: boolean
  /** Set when the trainer moved on from this size. */
  completedBy: ModelCompletion | null
  /** Whether this model was stopped early by --patience (per-model auto-stop). */
  patienceStopped: boolean
  /** Per-level confirmations/qualification observed while this model trained. */
  levelConfirmations: Record<ConvergenceLevel, number>
  levelQualified: Record<ConvergenceLevel, boolean>
  /** First global epoch at which each level qualified while this model trained. */
  levelFirstReachedEpoch: Record<ConvergenceLevel, number | null>
}

function median(values: number[]): number {
  if (values.length === 0) {
    return 0
  }
  const sorted = [...values].sort((left, right) => left - right)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
}

function improvement(before: number, after: number): number {
  return before > 0 ? Math.max(0, (before - after) / before) : 0
}

const MAX_WINDOW = Math.max(...Object.values(CONVERGENCE_RULES).map((rule) => rule.window))

export class NamCpuTrainerConvergenceMonitor {
  private readonly models: Map<string, ModelState>
  /** Training order; models[0] trains first, the last entry trains last. */
  private readonly order: ModelState[]
  private readonly levels: Record<ConvergenceLevel, ConvergenceLevelStatus & { firstReachedEpoch: number | null }>
  private readonly policy: TrainingStoppingPolicy
  private readonly originalEpochLimit: number | null
  private readonly changes: Array<{ epoch: number; policy: TrainingStoppingPolicy }>
  private epoch = 0
  private phase: ConvergenceStatus['phase'] = 'warming'
  private message: string | null = null
  /** True while `message` explains a reached-threshold-but-more-sizes state. */
  private thresholdMessageActive = false
  private reason: TrainingCompletionReason | null = null
  /** Key of the size currently training; maintained by beginModel()/observe(). */
  private activeKey: string | null = null

  constructor(
    models: ConvergenceModelRef[],
    policy: TrainingStoppingPolicy,
    originalEpochLimit: number | null
  ) {
    const emptyLevels = {} as Record<ConvergenceLevel, ConvergenceLevelStatus & { firstReachedEpoch: number | null }>
    for (const level of Object.keys(CONVERGENCE_RULES) as ConvergenceLevel[]) {
      emptyLevels[level] = {
        level,
        confirmations: 0,
        qualified: false,
        firstReachedEpoch: null,
        waitingModels: [],
        recentImprovement: null,
        observationCount: 0
      }
    }
    this.levels = emptyLevels
    this.policy = { ...policy }
    this.originalEpochLimit = policy.mode === 'fixed' ? originalEpochLimit : null
    this.changes = [{ epoch: 0, policy: { ...policy } }]

    this.models = new Map()
    this.order = []
    models.forEach((ref, position) => {
      const levelConfirmations = {} as Record<ConvergenceLevel, number>
      const levelQualified = {} as Record<ConvergenceLevel, boolean>
      const levelFirstReachedEpoch = {} as Record<ConvergenceLevel, number | null>
      for (const level of Object.keys(CONVERGENCE_RULES) as ConvergenceLevel[]) {
        levelConfirmations[level] = 0
        levelQualified[level] = false
        levelFirstReachedEpoch[level] = null
      }
      const state: ModelState = {
        ref,
        position,
        localEpoch: 0,
        validated: 0,
        best: Number.POSITIVE_INFINITY,
        rows: [],
        started: false,
        completedBy: null,
        patienceStopped: false,
        levelConfirmations,
        levelQualified,
        levelFirstReachedEpoch
      }
      this.models.set(ref.key, state)
      this.order.push(state)
    })
    this.activeKey = models.length === 1 ? models[0].key : null
  }

  get isFinished(): boolean {
    return this.reason != null
  }

  /** The model currently being trained. */
  private activeModel(): ModelState {
    const active = this.activeKey != null ? this.models.get(this.activeKey) : null
    if (active) {
      return active
    }
    // Nothing announced yet: fall back to the newest size that started.
    for (let index = this.order.length - 1; index >= 0; index -= 1) {
      if (this.order[index].started) {
        return this.order[index]
      }
    }
    return this.order[0]
  }

  /**
   * True when the size currently training is the last one the trainer will
   * train. The trainer announces and trains every planned size exactly once,
   * so once all sizes have started, the current one must be the final size.
   */
  private isLastModel(): boolean {
    return this.order.every((model) => model.started)
  }

  /** The trainer only trains one size at a time: any other started size has been passed. */
  private markOthersAdvanced(active: ModelState): void {
    for (const other of this.order) {
      if (other !== active && other.started && other.completedBy == null) {
        other.completedBy = 'advanced'
      }
    }
  }

  /** Largest relative best-ESR gain or median trend for a model over a level window. */
  private evaluateModelLevel(model: ModelState, level: ConvergenceLevel): { ready: boolean; waiting: boolean; improvementValue: number } {
    const rule = CONVERGENCE_RULES[level]
    const window = rule.window
    const ready = model.validated >= rule.minimum && model.rows.length > window
    if (!ready) {
      return { ready: false, waiting: false, improvementValue: 0 }
    }

    const baseline = model.rows[model.rows.length - window - 1].best
    const recent = model.rows.slice(-window)
    const split = Math.floor((window + 1) / 2)
    const gain = improvement(baseline, model.best)
    const trend = improvement(
      median(recent.slice(0, split).map((row) => row.esr)),
      median(recent.slice(split).map((row) => row.esr))
    )
    return {
      ready: true,
      waiting: gain >= rule.tolerance || trend >= rule.tolerance,
      improvementValue: Math.max(gain, trend)
    }
  }

  /**
   * Record one model's validation ESR for one of its epochs.
   * `globalEpoch` is the run-wide epoch counter the runner maintains.
   * Returns true when the run should stop: the model currently training is
   * the last one and it has qualified for the selected convergence level.
   */
  observe(globalEpoch: number, modelKey: string, localEpoch: number, esr: number): boolean {
    if (this.reason != null) {
      return false
    }
    const model = this.models.get(modelKey)
    if (!model || !Number.isFinite(esr) || esr < 0) {
      return false
    }
    if (localEpoch <= model.localEpoch) {
      return false
    }

    // A size the runner has not announced yet starts training now; any other
    // started size was passed (the trainer trains sizes one at a time).
    if (!model.started) {
      model.started = true
    }
    if (this.activeKey !== modelKey) {
      this.markOthersAdvanced(model)
      this.activeKey = modelKey
    }

    model.localEpoch = localEpoch
    model.validated += 1
    model.best = Math.min(model.best, esr)
    model.rows.push({ esr, best: model.best })
    if (model.rows.length > MAX_WINDOW + 1) {
      model.rows = model.rows.slice(-(MAX_WINDOW + 1))
    }

    this.epoch = Math.max(this.epoch, globalEpoch)
    const active = this.activeModel()
    const minimumRule = Math.min(...Object.values(CONVERGENCE_RULES).map((rule) => rule.minimum))
    if (this.phase !== 'unavailable') {
      this.phase = active.validated >= minimumRule ? 'monitoring' : 'warming'
      if (this.thresholdMessageActive && !(this.policy.mode === 'convergence' && this.levels[this.policy.level].qualified)) {
        this.message = null
        this.thresholdMessageActive = false
      }
    }

    for (const level of Object.keys(CONVERGENCE_RULES) as ConvergenceLevel[]) {
      const state = this.levels[level]
      const evaluation = this.evaluateModelLevel(active, level)
      const waiting: string[] = []
      let improvementValue: number | null = null

      if (evaluation.ready) {
        improvementValue = evaluation.improvementValue
        if (evaluation.waiting) {
          waiting.push(active.ref.name)
          active.levelConfirmations[level] = 0
        } else {
          active.levelConfirmations[level] = Math.min(CONVERGENCE_CONFIRMATIONS, active.levelConfirmations[level] + 1)
        }
      } else {
        active.levelConfirmations[level] = 0
      }
      active.levelQualified[level] = active.levelConfirmations[level] >= CONVERGENCE_CONFIRMATIONS
      if (active.levelQualified[level] && active.levelFirstReachedEpoch[level] == null) {
        active.levelFirstReachedEpoch[level] = globalEpoch
      }

      state.confirmations = active.levelConfirmations[level]
      state.qualified = active.levelQualified[level]
      state.waitingModels = waiting
      state.recentImprovement = improvementValue
      state.observationCount = Math.min(active.rows.length, CONVERGENCE_RULES[level].window + 1)
      if (state.qualified && state.firstReachedEpoch == null) {
        state.firstReachedEpoch = active.levelFirstReachedEpoch[level]
      }
    }

    // Frozen earlier models may have qualified while they trained: report the
    // earliest epoch any model reached each level (for achievedLevel display).
    for (const level of Object.keys(CONVERGENCE_RULES) as ConvergenceLevel[]) {
      const state = this.levels[level]
      for (const other of this.order) {
        const reached = other.levelFirstReachedEpoch[level]
        if (reached != null && (state.firstReachedEpoch == null || reached < state.firstReachedEpoch)) {
          state.firstReachedEpoch = reached
        }
      }
    }

    const selected = this.levels[this.policy.level]
    const isLastModel = this.isLastModel()
    const converged = this.policy.mode === 'convergence' && selected.qualified && isLastModel
    if (this.policy.mode === 'convergence' && selected.qualified && !isLastModel) {
      const remaining = this.order.filter((model) => !model.started).length
      this.message = `${active.ref.name} reached the ${this.policy.level} convergence threshold; ` +
        `${remaining} more model ${remaining === 1 ? 'size trains' : 'sizes train'} after this one.`
      this.thresholdMessageActive = true
    }
    return converged
  }

  /** The trainer started training another size: it becomes the active model. */
  beginModel(modelKey: string): void {
    const model = this.models.get(modelKey)
    if (!model) {
      return
    }
    model.started = true
    if (this.activeKey !== modelKey) {
      this.markOthersAdvanced(model)
      this.activeKey = modelKey
    }
    if (this.reason == null && this.phase !== 'unavailable') {
      this.thresholdMessageActive = false
      const remaining = this.order.filter((entry) => !entry.started).length
      this.message = remaining === 0
        ? `Training the last model size (${model.ref.name}); convergence can now stop the whole run.`
        : `Training model ${this.order.length - remaining} of ${this.order.length} (${model.ref.name}); ${remaining} more model ${remaining === 1 ? 'size trains' : 'sizes train'} after this one.`
    }
  }

  /**
   * The trainer stopped the model currently training via --patience (no new
   * best validation ESR for the patience's epochs). That model converged.
   * Returns true when the stopped size was the last one, i.e. the whole run
   * is about to end (the trainer exits after the final size).
   */
  notePatienceStop(): boolean {
    const active = this.activeModel()
    active.patienceStopped = true
    if (active.completedBy == null) {
      active.completedBy = 'patience'
    }
    const endsRun = this.isLastModel()
    if (this.reason == null && this.phase !== 'unavailable') {
      this.thresholdMessageActive = false
      const remaining = this.order.filter((model) => !model.started).length
      this.message = remaining > 0
        ? `${active.ref.name} stopped early by patience, keeping its best epoch; ${remaining} more model ${remaining === 1 ? 'size trains' : 'sizes train'}.`
        : `${active.ref.name} stopped early by patience, keeping its best epoch.`
    }
    return endsRun
  }

  /** True when any model in the run stopped early via --patience. */
  anyPatienceStop(): boolean {
    return this.order.some((model) => model.patienceStopped)
  }

  unavailable(message: string): void {
    for (const state of Object.values(this.levels)) {
      state.confirmations = 0
      state.qualified = false
      state.waitingModels = []
      state.recentImprovement = null
      state.observationCount = 0
    }
    for (const model of this.models.values()) {
      model.rows = []
      model.validated = 0
      for (const level of Object.keys(CONVERGENCE_RULES) as ConvergenceLevel[]) {
        model.levelConfirmations[level] = 0
        model.levelQualified[level] = false
      }
    }
    this.phase = 'unavailable'
    this.message = message
    this.thresholdMessageActive = false
  }

  finish(reason: TrainingCompletionReason, message?: string): void {
    this.reason = reason
    this.phase = 'stopping'
    this.thresholdMessageActive = false
    if (message != null) {
      this.message = message
    } else if (reason === 'convergence') {
      this.message = 'Convergence reached; training stops after the current epoch, keeping the best model.'
    } else if (reason === 'manual') {
      this.message = null
    }
  }

  /** Training has fully ended; keep the reason, move to the final phase. */
  markFinished(): void {
    if (this.reason != null) {
      this.phase = 'finished'
    }
    for (const model of this.order) {
      if (model.started && model.completedBy == null) {
        model.completedBy = 'run-end'
      }
    }
  }

  status(): ConvergenceStatus {
    const active = this.activeModel()
    const achievedLevel = (Object.keys(CONVERGENCE_RULES) as ConvergenceLevel[])
      .filter((level) => this.levels[level].firstReachedEpoch != null)
      .pop() ?? null
    return {
      version: CONVERGENCE_VERSION,
      policy: { ...this.policy },
      originalEpochLimit: this.originalEpochLimit,
      epoch: this.epoch,
      /** Per-model count for the size currently training (sizes train in sequence). */
      validatedEpochs: active.validated,
      phase: this.phase,
      levels: Object.values(this.levels).map((state) => ({
        level: state.level,
        confirmations: state.confirmations,
        qualified: state.qualified,
        firstReachedEpoch: state.firstReachedEpoch,
        waitingModels: state.waitingModels,
        recentImprovement: state.recentImprovement,
        observationCount: state.observationCount
      })),
      achievedLevel,
      completionReason: this.reason,
      message: this.message,
      changes: this.changes.map((change) => ({ epoch: change.epoch, policy: { ...change.policy } }))
    }
  }
}
