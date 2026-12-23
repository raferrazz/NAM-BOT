import { describe, expect, it } from 'vitest'
import { NamCpuTrainerConvergenceMonitor } from './convergenceMonitor'
import {
  CONVERGENCE_CONFIRMATIONS,
  CONVERGENCE_RULES,
  normalizeConvergenceStatus,
  type TrainingStoppingPolicy
} from '../../../shared/convergence'

const fixedPolicy: TrainingStoppingPolicy = { mode: 'fixed', level: 'balanced', maxEpochs: null }
const balancedPolicy: TrainingStoppingPolicy = { mode: 'convergence', level: 'balanced', maxEpochs: 2000 }

function decayedEsr(epoch: number, floor: number, rate: number): number {
  return floor + Math.exp(-epoch * rate)
}

describe('NamCpuTrainerConvergenceMonitor', () => {
  it('stays warming until the minimum observation count', () => {
    const monitor = new NamCpuTrainerConvergenceMonitor([{ key: '0', name: 'channels_3' }], balancedPolicy, null)
    for (let epoch = 1; epoch <= 50; epoch += 1) {
      expect(monitor.observe(epoch, '0', epoch, decayedEsr(epoch, 0.01, 0.001))).toBe(false)
    }
    const status = monitor.status()
    expect(status.phase).toBe('warming')
    expect(status.policy.mode).toBe('convergence')
    expect(normalizeConvergenceStatus(status)).toBeDefined()
  })

  it('does not stop in fixed mode even when ESR plateaus', () => {
    const monitor = new NamCpuTrainerConvergenceMonitor([{ key: '0', name: 'channels_3' }], fixedPolicy, 500)
    let stopped = false
    for (let epoch = 1; epoch <= 800; epoch += 1) {
      if (monitor.observe(epoch, '0', epoch, 0.01)) {
        stopped = true
        break
      }
    }
    expect(stopped).toBe(false)
    expect(monitor.status().levels.find((level) => level.level === 'balanced')?.qualified).toBe(true)
  })

  it('stops a converging single model once the balanced level qualifies', () => {
    const monitor = new NamCpuTrainerConvergenceMonitor([{ key: '0', name: 'channels_3' }], balancedPolicy, null)
    let stopEpoch: number | null = null
    for (let epoch = 1; epoch <= 2000; epoch += 1) {
      if (monitor.observe(epoch, '0', epoch, decayedEsr(epoch, 0.01, 0.02))) {
        stopEpoch = epoch
        break
      }
    }
    expect(stopEpoch).not.toBeNull()
    const status = monitor.status()
    expect(status.phase).toBe('monitoring')
    expect(status.levels.find((level) => level.level === 'balanced')?.qualified).toBe(true)
    monitor.finish('convergence')
    monitor.markFinished()
    const finished = monitor.status()
    expect(finished.phase).toBe('finished')
    expect(finished.completionReason).toBe('convergence')
    expect(finished.achievedLevel).toBe('balanced')
    expect(normalizeConvergenceStatus(finished)).toBeDefined()
  })

  it('requires every sequential model to settle before stopping a packed run', () => {
    const monitor = new NamCpuTrainerConvergenceMonitor(
      [
        { key: '0', name: 'channels_3' },
        { key: '1', name: 'channels_8' }
      ],
      balancedPolicy,
      null
    )

    // Model one settles quickly, but the packed run cannot stop while model
    // two has not trained at all.
    let globalEpoch = 0
    for (let epoch = 1; epoch <= 400; epoch += 1) {
      globalEpoch += 1
      expect(monitor.observe(globalEpoch, '0', epoch, decayedEsr(epoch, 0.01, 0.05))).toBe(false)
    }

    // Model two improves forever (hyperbolically, above the balanced
    // tolerance in every window): the run still must not stop.
    for (let epoch = 1; epoch <= 600; epoch += 1) {
      globalEpoch += 1
      expect(monitor.observe(globalEpoch, '1', epoch, 0.005 + 0.5 / (epoch + 10))).toBe(false)
    }
    const stuck = monitor.status()
    const balancedStuck = stuck.levels.find((level) => level.level === 'balanced')
    expect(balancedStuck?.qualified).toBe(false)
    expect(balancedStuck?.waitingModels).toEqual(['channels_8'])
    expect(stuck.epoch).toBe(globalEpoch)
    expect(normalizeConvergenceStatus(stuck)).toBeDefined()

    // A run whose second model also settles stops while that model trains.
    // Model one trains 320 epochs: enough to reach the balanced threshold
    // (so the run proves it holds back while more sizes remain) but not the
    // 300-validated/150-window thorough threshold, keeping the achieved level
    // at the selected one.
    const settling = new NamCpuTrainerConvergenceMonitor(
      [
        { key: '0', name: 'channels_3' },
        { key: '1', name: 'channels_8' }
      ],
      balancedPolicy,
      null
    )
    let stopEpoch: number | null = null
    globalEpoch = 0
    for (let epoch = 1; epoch <= 320 && stopEpoch == null; epoch += 1) {
      globalEpoch += 1
      if (settling.observe(globalEpoch, '0', epoch, decayedEsr(epoch, 0.01, 0.05))) {
        stopEpoch = globalEpoch
      }
    }
    expect(stopEpoch).toBeNull()
    for (let epoch = 1; epoch <= 2000 && stopEpoch == null; epoch += 1) {
      globalEpoch += 1
      if (settling.observe(globalEpoch, '1', epoch, decayedEsr(epoch, 0.005, 0.02))) {
        stopEpoch = globalEpoch
      }
    }
    expect(stopEpoch).not.toBeNull()
    settling.finish('convergence')
    settling.markFinished()
    const finished = settling.status()
    expect(finished.phase).toBe('finished')
    expect(finished.completionReason).toBe('convergence')
    expect(finished.achievedLevel).toBe('balanced')
    expect(normalizeConvergenceStatus(finished)).toBeDefined()
  })

  it('ignores duplicate or regressing epoch numbers per model', () => {
    const monitor = new NamCpuTrainerConvergenceMonitor([{ key: '0', name: 'channels_3' }], balancedPolicy, null)
    monitor.observe(1, '0', 1, 0.5)
    expect(monitor.observe(1, '0', 1, 0.4)).toBe(false)
    const status = monitor.status()
    expect(status.validatedEpochs).toBe(1)
  })

  it('resets observations when unavailable', () => {
    const monitor = new NamCpuTrainerConvergenceMonitor([{ key: '0', name: 'channels_3' }], balancedPolicy, null)
    for (let epoch = 1; epoch <= 120; epoch += 1) {
      monitor.observe(epoch, '0', epoch, decayedEsr(epoch, 0.01, 0.02))
    }
    monitor.unavailable('Validation ESR unavailable')
    const status = monitor.status()
    expect(status.phase).toBe('unavailable')
    expect(status.message).toBe('Validation ESR unavailable')
    expect(status.validatedEpochs).toBe(0)
    expect(status.levels.every((level) => level.confirmations === 0)).toBe(true)
    expect(normalizeConvergenceStatus(status)).toBeDefined()
  })

  it('reports a status that the shared normalizer accepts unchanged', () => {
    const monitor = new NamCpuTrainerConvergenceMonitor([{ key: '0', name: 'channels_3' }], balancedPolicy, null)
    for (let epoch = 1; epoch <= 10; epoch += 1) {
      monitor.observe(epoch, '0', epoch, 0.1 / epoch)
    }
    const status = monitor.status()
    const normalized = normalizeConvergenceStatus(status)
    expect(normalized).toBeDefined()
    expect(normalized!.epoch).toBe(10)
    expect(normalized!.validatedEpochs).toBe(10)
    expect(normalized!.levels).toHaveLength(3)
    expect(normalized!.changes).toEqual([{ epoch: 0, policy: balancedPolicy }])
  })

  it('uses the same fixed rules as the Python monitor', () => {
    expect(CONVERGENCE_RULES.balanced).toEqual({ minimum: 150, window: 75, tolerance: 0.01 })
    expect(CONVERGENCE_CONFIRMATIONS).toBe(5)
  })

  it('reports whether a patience stop ends the whole run', () => {
    const monitor = new NamCpuTrainerConvergenceMonitor(
      [
        { key: '0', name: 'channels_3' },
        { key: '1', name: 'channels_8' }
      ],
      balancedPolicy,
      null
    )
    // The trainer trains the 3-channel size first; it settles by patience.
    monitor.beginModel('0')
    for (let epoch = 1; epoch <= 120; epoch += 1) {
      expect(monitor.observe(epoch, '0', epoch, decayedEsr(epoch, 0.01, 0.05))).toBe(false)
    }
    expect(monitor.notePatienceStop()).toBe(false)
    expect(monitor.anyPatienceStop()).toBe(true)

    // The 8-channel size is the last one: its patience stop ends the run.
    monitor.beginModel('1')
    expect(monitor.status().message).toContain('last model size')
    for (let epoch = 1; epoch <= 120; epoch += 1) {
      expect(monitor.observe(120 + epoch, '1', epoch, decayedEsr(epoch, 0.005, 0.05))).toBe(false)
    }
    expect(monitor.notePatienceStop()).toBe(true)
    monitor.finish('convergence', 'channels_8 settled; the run finishes here.')
    monitor.markFinished()
    const finished = monitor.status()
    expect(finished.completionReason).toBe('convergence')
    expect(finished.phase).toBe('finished')
    expect(finished.message).toBe('channels_8 settled; the run finishes here.')
    expect(normalizeConvergenceStatus(finished)).toBeDefined()
  })

  it('tracks the actively training size even when plan order differs from training order', () => {
    // The plan lists the 8-channel size first, but the trainer trains the
    // 3-channel size first (smallest first). The monitor must evaluate the
    // size that is actually training, not the first entry in plan order.
    const monitor = new NamCpuTrainerConvergenceMonitor(
      [
        { key: '0', name: 'channels_8' },
        { key: '1', name: 'channels_3' }
      ],
      balancedPolicy,
      null
    )
    monitor.beginModel('1')
    // The 3-channel size converges quickly, but the 8-channel size (key '0')
    // has not started, so this is not the last size: no stop.
    let stopEpoch: number | null = null
    for (let epoch = 1; epoch <= 400 && stopEpoch == null; epoch += 1) {
      if (monitor.observe(epoch, '1', epoch, decayedEsr(epoch, 0.01, 0.05))) {
        stopEpoch = epoch
      }
    }
    expect(stopEpoch).toBeNull()
    const afterFirst = monitor.status()
    expect(afterFirst.validatedEpochs).toBe(400)
    expect(afterFirst.message).toContain('more model size trains after this one')

    // The 8-channel size trains last and settles: now the run can stop.
    monitor.beginModel('0')
    for (let epoch = 1; epoch <= 2000 && stopEpoch == null; epoch += 1) {
      if (monitor.observe(400 + epoch, '0', epoch, decayedEsr(epoch, 0.005, 0.02))) {
        stopEpoch = 400 + epoch
      }
    }
    expect(stopEpoch).not.toBeNull()
    expect(normalizeConvergenceStatus(monitor.status())).toBeDefined()
  })
})
