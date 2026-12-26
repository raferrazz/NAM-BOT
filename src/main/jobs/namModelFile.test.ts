import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { readNamModelMetadata, writeNamModelWithMetadata } from './namModelFile'

let tempDirs: string[] = []

afterEach(() => {
  for (const dir of tempDirs) {
    rmSync(dir, { recursive: true, force: true })
  }
  tempDirs = []
})

function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'nam-model-file-'))
  tempDirs.push(dir)
  return dir
}

// Shaped like a nam-cpu-trainer v0.6.0 file: floats carry a decimal point,
// weights stay exactly as written, and the metadata member sits mid-file.
const TRAINER_MODEL = [
  '{',
  '  "version": "0.6.0",',
  '  "architecture": "WaveNet",',
  '  "metadata": {',
  '    "name": "Test Amp",',
  '    "trained_by": "someone",',
  '    "date": {"year": 2026, "month": 12, "day": 24}',
  '  },',
  '  "sample_rate": 48000.0,',
  '  "loudness": -12.0,',
  '  "config": {"layers": [{"head_scale": 1.0}], "scales": [2.0, 1.0]},',
  '  "weights": [0.5, -0.25, 1.0, 0.0]',
  '}'
].join('\n')

describe('writeNamModelWithMetadata', () => {
  it('replaces the metadata member and preserves every other byte', () => {
    const dir = makeTempDir()
    const source = join(dir, 'model.nam')
    writeFileSync(source, TRAINER_MODEL)

    writeNamModelWithMetadata(source, source, { name: 'Renamed' })

    const text = readFileSync(source, 'utf8')
    expect(text).toContain('"metadata": {"name":"Renamed"}')
    // Float formatting the trainer guarantees must survive untouched.
    expect(text).toContain('"sample_rate": 48000.0')
    expect(text).toContain('"loudness": -12.0')
    expect(text).toContain('"head_scale": 1.0')
    expect(text).toContain('"weights": [0.5, -0.25, 1.0, 0.0]')
    expect(text).toContain('"version": "0.6.0"')
    // Valid JSON overall.
    expect(() => JSON.parse(text)).not.toThrow()
    expect(JSON.parse(text).metadata).toEqual({ name: 'Renamed' })
  })

  it('inserts metadata when the model has none, without a trailing comma error', () => {
    const dir = makeTempDir()
    const source = join(dir, 'model.nam')
    const withoutMetadata = TRAINER_MODEL.replace(/\n  "metadata": \{[\s\S]*?\n  \},/, '')
    expect(withoutMetadata).not.toContain('"metadata"')
    expect(() => JSON.parse(withoutMetadata)).not.toThrow()
    writeFileSync(source, withoutMetadata)

    writeNamModelWithMetadata(source, source, { name: 'Added' })

    const text = readFileSync(source, 'utf8')
    expect(text).toContain('"metadata": {"name":"Added"}')
    expect(text).toContain('"sample_rate": 48000.0')
    expect(() => JSON.parse(text)).not.toThrow()
    expect(JSON.parse(text).metadata).toEqual({ name: 'Added' })
  })

  it('inserts metadata into an empty root object', () => {
    const dir = makeTempDir()
    const source = join(dir, 'model.nam')
    writeFileSync(source, '{}')

    writeNamModelWithMetadata(source, source, { name: 'Empty' })

    expect(JSON.parse(readFileSync(source, 'utf8'))).toEqual({ metadata: { name: 'Empty' } })
  })

  it('ignores "metadata" keys inside strings and nested objects', () => {
    const dir = makeTempDir()
    const source = join(dir, 'model.nam')
    const tricky = [
      '{',
      '  "notes": "the word \\"metadata\\" appears here, and so does \\"sample_rate\\": 96000.0",',
      '  "config": {"metadata": {"nested": true}, "layers": []},',
      '  "sample_rate": 48000.0',
      '}'
    ].join('\n')
    writeFileSync(source, tricky)

    writeNamModelWithMetadata(source, source, { name: 'Top' })

    const parsed = JSON.parse(readFileSync(source, 'utf8'))
    expect(parsed.metadata).toEqual({ name: 'Top' })
    expect(parsed.config.metadata).toEqual({ nested: true })
    expect(parsed.notes).toContain('"metadata"')
    expect(parsed.sample_rate).toBe(48000)
    expect(readFileSync(source, 'utf8')).toContain('"sample_rate": 48000.0')
  })

  it('writes to a different destination and leaves the source untouched', () => {
    const dir = makeTempDir()
    const source = join(dir, 'model.nam')
    const destination = join(dir, 'export.nam')
    writeFileSync(source, TRAINER_MODEL)

    writeNamModelWithMetadata(source, destination, { name: 'Exported' })

    expect(readNamModelMetadata(source)).toEqual({ name: 'Test Amp', trained_by: 'someone', date: { year: 2026, month: 12, day: 24 } })
    expect(readNamModelMetadata(destination)).toEqual({ name: 'Exported' })
  })

  it('handles escaped characters inside the metadata it replaces', () => {
    const dir = makeTempDir()
    const source = join(dir, 'model.nam')
    writeFileSync(source, TRAINER_MODEL)

    writeNamModelWithMetadata(source, source, { name: 'Quote " and \\ back', note: 'Line\nbreak' })

    expect(JSON.parse(readFileSync(source, 'utf8')).metadata).toEqual({
      name: 'Quote " and \\ back',
      note: 'Line\nbreak'
    })
  })
})

describe('readNamModelMetadata', () => {
  it('reads metadata from a trainer-written model', () => {
    const dir = makeTempDir()
    const source = join(dir, 'model.nam')
    writeFileSync(source, TRAINER_MODEL)

    expect(readNamModelMetadata(source)).toEqual({
      name: 'Test Amp',
      trained_by: 'someone',
      date: { year: 2026, month: 12, day: 24 }
    })
  })

  it('returns null when the file has no metadata member', () => {
    const dir = makeTempDir()
    const source = join(dir, 'model.nam')
    writeFileSync(source, '{"sample_rate": 48000.0}')

    expect(readNamModelMetadata(source)).toBeNull()
  })

  it('returns null for unreadable or invalid files', () => {
    const dir = makeTempDir()
    expect(readNamModelMetadata(join(dir, 'missing.nam'))).toBeNull()
    const invalid = join(dir, 'invalid.nam')
    writeFileSync(invalid, 'not json {')
    expect(readNamModelMetadata(invalid)).toBeNull()
  })
})
