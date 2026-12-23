import { describe, expect, it } from 'vitest'
import { parseTrainerLine, splitTrainerChunk } from './progressParser'

describe('parseTrainerLine', () => {
  it('parses an epoch line with the default joint loss and a new-best marker', () => {
    const update = parseTrainerLine('Epoch  12: 1.05s LR: 0.00372 mse/mrstft: 0.00123456 esr: 0.00210223 *')
    expect(update).toEqual({
      kind: 'epoch',
      epoch: 12,
      epochSeconds: 1.05,
      learningRate: 0.00372,
      validationEsr: 0.00210223,
      trainingLoss: 0.00123456,
      newBest: true
    })
  })

  it('parses an epoch line without the best marker and with plain MSE loss', () => {
    const update = parseTrainerLine('Epoch   3: 0.98s LR: 0.00400 mse: 0.01987654 esr: 0.01540122')
    expect(update).toMatchObject({
      kind: 'epoch',
      epoch: 3,
      validationEsr: 0.01540122,
      trainingLoss: 0.01987654,
      newBest: false
    })
  })

  it('parses an epoch line whose training loss is itself ESR', () => {
    const update = parseTrainerLine('Epoch   7: 2.50s LR: 0.00391 esr: 0.00091827')
    expect(update).toMatchObject({
      kind: 'epoch',
      epoch: 7,
      validationEsr: 0.00091827,
      trainingLoss: 0.00091827,
      newBest: false
    })
  })

  it('parses packed submodel headers', () => {
    const update = parseTrainerLine('=== 3 channels (model 1 of 2) ===')
    expect(update).toEqual({
      kind: 'submodel',
      channels: 3,
      submodelPosition: 1,
      totalSubmodels: 2
    })
  })

  it('parses device selection lines', () => {
    expect(parseTrainerLine('Training on the GPU: --tune found it faster for 3 channels'))
      .toMatchObject({ kind: 'device', device: 'gpu' })
    expect(parseTrainerLine('Not training on the GPU (no Vulkan driver), so training on the CPU'))
      .toMatchObject({ kind: 'device', device: 'cpu' })
  })

  it('parses completion lines', () => {
    expect(parseTrainerLine('Best ESR: 0.00210223')).toMatchObject({
      kind: 'complete',
      bestEsr: 0.00210223
    })
    expect(parseTrainerLine('Wrote packed model (3, 8 channels) to /out/2026-12-23-10-00-00/model.nam')).toMatchObject({
      kind: 'complete',
      modelPath: '/out/2026-12-23-10-00-00/model.nam',
      packed: true,
      channels: '3, 8 channels'
    })
    expect(parseTrainerLine('Wrote model (8 channels) to /out/run/model.nam')).toMatchObject({
      kind: 'complete',
      modelPath: '/out/run/model.nam',
      packed: false
    })
  })

  it('parses stop notices', () => {
    expect(parseTrainerLine('Found the stop file: stopping (keeping the best epoch so far, and skipping any remaining model sizes).'))
      .toEqual({ kind: 'stopping', reason: 'stop-file', epochsWithoutImprovement: null })
    expect(parseTrainerLine('Stopping after the current epoch (keeping the best epoch so far).'))
      .toEqual({ kind: 'stopping', reason: 'ctrl-c', epochsWithoutImprovement: null })
    expect(parseTrainerLine('No improvement in 50 epochs (--patience 50): stopping, keeping the best epoch.'))
      .toEqual({ kind: 'stopping', reason: 'patience', epochsWithoutImprovement: 50 })
  })

  it('returns null for informational lines', () => {
    expect(parseTrainerLine('Delay: 0 samples (--delay 0)')).toBeNull()
    expect(parseTrainerLine('Training section: 0 s to 171 s (171 s)')).toBeNull()
    expect(parseTrainerLine('Loss: mse:1,mrstft:0.0005')).toBeNull()
    expect(parseTrainerLine('Random seed: 1234567')).toBeNull()
    expect(parseTrainerLine('')).toBeNull()
  })
})

describe('splitTrainerChunk', () => {
  it('splits on newlines and carriage returns, keeping the trailing partial line', () => {
    const first = splitTrainerChunk('Epoch   1: 1.00s LR: 0.00400 mse: 0.1\rEpoch   2', '')
    expect(first.lines).toEqual(['Epoch   1: 1.00s LR: 0.00400 mse: 0.1'])
    expect(first.pending).toBe('Epoch   2')

    const second = splitTrainerChunk(' esr: 0.05 *\nEpoch   3', first.pending)
    expect(second.lines).toEqual(['Epoch   2 esr: 0.05 *'])
    expect(second.pending).toBe('Epoch   3')
  })

  it('handles CRLF pairs without emitting empty lines', () => {
    const result = splitTrainerChunk('a\r\nb\r\nc', '')
    expect(result.lines).toEqual(['a', 'b'])
    expect(result.pending).toBe('c')
  })
})
