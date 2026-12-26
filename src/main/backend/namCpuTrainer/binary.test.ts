import { chmodSync, existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  discoverNamCpuTrainerBinarySync,
  parseTrainerVersion,
  resolveNamCpuTrainerBinaryPath,
  supportsAnySampleRate,
  validateNamCpuTrainerBackend,
  verifyNamCpuTrainerBinary
} from './binary'
import { defaultSettings, type AppSettings } from '../../types'

let tempDir: string
let previousPath: string | undefined

beforeEach(() => {
  tempDir = mkdtempSync(join(tmpdir(), 'nam-bot-binary-'))
  previousPath = process.env.PATH
})

afterEach(() => {
  if (previousPath !== undefined) {
    process.env.PATH = previousPath
  }
  rmSync(tempDir, { recursive: true, force: true })
})

/** A stand-in executable that answers --version and --gpu-check like the real trainer. */
function writeFakeTrainer(options: { version?: string; gpuMatches?: boolean; exitCode?: number } = {}): string {
  const version = options.version ?? '1.8.2'
  const gpuMatches = options.gpuMatches ?? true
  const script = [
    '#!/usr/bin/env node',
    `const args = process.argv.slice(2)`,
    `if (args.includes('--version')) { console.log('nam-cpu-trainer v${version}'); process.exit(0) }`,
    `if (args.includes('--gpu-check')) {`,
    `  console.log('Checking the trainer against the CPU, on one mini-batch.')`,
    options.gpuMatches === false
      ? `  console.log('No GPU to use: this machine has no Vulkan driver'); process.exit(1)`
      : `  console.log('GPU: Fake Radeon RX 6700 (discrete, 8.0 GB)')`,
    `  console.log('The GPU matches the CPU.'); process.exit(0)`,
    `}`,
    `console.error('unsupported arguments'); process.exit(${options.exitCode ?? 2})`,
    ''
  ].join('\n')
  const path = join(tempDir, process.platform === 'win32' ? 'nam-cpu-trainer.exe' : 'nam-cpu-trainer')
  writeFileSync(path, script, 'utf-8')
  chmodSync(path, 0o755)
  return path
}

describe('parseTrainerVersion', () => {
  it('extracts the version line', () => {
    expect(parseTrainerVersion('nam-cpu-trainer v1.8.2')).toBe('1.8.2')
    expect(parseTrainerVersion('\nnam-cpu-trainer v0.9.0-rc1\n')).toBe('0.9.0-rc1')
    expect(parseTrainerVersion('0.5.0')).toBe('0.5.0')
    expect(parseTrainerVersion('something else')).toBeNull()
  })
})

describe('supportsAnySampleRate', () => {
  it('is true for v0.6.0 and newer, false below it or unknown', () => {
    expect(supportsAnySampleRate('0.6.0')).toBe(true)
    expect(supportsAnySampleRate('0.7.1')).toBe(true)
    expect(supportsAnySampleRate('1.0.0')).toBe(true)
    expect(supportsAnySampleRate('0.5.0')).toBe(false)
    expect(supportsAnySampleRate('0.4.2')).toBe(false)
    expect(supportsAnySampleRate(null)).toBe(false)
    expect(supportsAnySampleRate(undefined)).toBe(false)
  })
})

describe('discoverNamCpuTrainerBinarySync', () => {
  it('finds the binary on PATH', () => {
    const binaryPath = writeFakeTrainer()
    process.env.PATH = tempDir
    expect(discoverNamCpuTrainerBinarySync()).toBe(binaryPath)
  })

  it('returns null when the binary is absent', () => {
    process.env.PATH = tempDir
    expect(discoverNamCpuTrainerBinarySync()).toBeNull()
  })

  it('prefers the explicitly configured path over discovery', () => {
    const binaryPath = writeFakeTrainer()
    const settings: AppSettings = {
      ...defaultSettings,
      trainingBackend: 'nam-cpu-trainer',
      namCpuTrainerPath: binaryPath
    }
    expect(resolveNamCpuTrainerBinaryPath(settings)).toBe(binaryPath)

    const unset: AppSettings = { ...settings, namCpuTrainerPath: null }
    process.env.PATH = tempDir
    expect(resolveNamCpuTrainerBinaryPath(unset)).toBe(binaryPath)
  })
})

describe('verifyNamCpuTrainerBinary', () => {
  it.skipIf(process.platform === 'win32')('reports version and GPU capability for a working binary', async () => {
    const binaryPath = writeFakeTrainer()
    const result = await verifyNamCpuTrainerBinary(binaryPath)
    expect(result.pathExists).toBe(true)
    expect(result.pathExecutable).toBe(true)
    expect(result.versionOk).toBe(true)
    expect(result.version).toBe('1.8.2')
    expect(result.gpuCheck.ran).toBe(true)
    expect(result.gpuCheck.gpuAvailable).toBe(true)
    expect(result.gpuCheck.gpuName).toBe('Fake Radeon RX 6700')
    expect(result.errorMessage).toBeNull()
  })

  it.skipIf(process.platform === 'win32')('reports a CPU-only machine without failing', async () => {
    const binaryPath = writeFakeTrainer({ gpuMatches: false })
    const result = await verifyNamCpuTrainerBinary(binaryPath)
    expect(result.versionOk).toBe(true)
    expect(result.gpuCheck.gpuAvailable).toBe(false)
  })

  it('fails clearly for a missing path', async () => {
    const result = await verifyNamCpuTrainerBinary(join(tempDir, 'does-not-exist'))
    expect(result.versionOk).toBe(false)
    expect(result.errorMessage).toContain('was not found')
  })
})

describe('validateNamCpuTrainerBackend', () => {
  it.skipIf(process.platform === 'win32')('passes with no Conda, Python or PyTorch installed', async () => {
    // The entire point of the native backend: nothing Conda-related is probed.
    const binaryPath = writeFakeTrainer()
    const settings: AppSettings = {
      ...defaultSettings,
      trainingBackend: 'nam-cpu-trainer',
      namCpuTrainerPath: binaryPath,
      condaExecutablePath: null,
      backendMode: 'conda-name',
      environmentName: null,
      environmentPrefixPath: null
    }
    const summary = await validateNamCpuTrainerBackend(settings)
    expect(summary.overallOk).toBe(true)
    expect(summary.condaReachable.ok).toBe(true)
    expect(summary.condaReachable.code).toBe('nam_cpu_trainer_ok')
    expect(summary.condaReachable.message).toContain('1.8.2')
    expect(summary.environmentReachable.ok).toBe(true)
    expect(summary.environmentReachable.code).toBe('not_required_for_nam_cpu_trainer')
    expect(summary.pythonReachable.ok).toBe(true)
    expect(summary.namInstalled.ok).toBe(true)
    expect(summary.namFullAvailable.ok).toBe(true)
  })

  it('fails with a suggestion when the binary is not configured', async () => {
    const settings: AppSettings = {
      ...defaultSettings,
      trainingBackend: 'nam-cpu-trainer',
      namCpuTrainerPath: null
    }
    process.env.PATH = tempDir
    const summary = await validateNamCpuTrainerBackend(settings)
    expect(summary.overallOk).toBe(false)
    expect(summary.condaReachable.ok).toBe(false)
    expect(summary.condaReachable.code).toBe('nam_cpu_trainer_not_found')
    expect(summary.condaReachable.suggestion).toContain('Settings')
  })

  it('fails when the configured path does not exist', async () => {
    const settings: AppSettings = {
      ...defaultSettings,
      trainingBackend: 'nam-cpu-trainer',
      namCpuTrainerPath: join(tempDir, 'missing-trainer')
    }
    const summary = await validateNamCpuTrainerBackend(settings)
    expect(summary.overallOk).toBe(false)
    expect(summary.condaReachable.code).toBe('nam_cpu_trainer_not_found')
  })

  it.skipIf(process.platform === 'win32')('fails with an upgrade suggestion when the binary is older than v0.4.0', async () => {
    const binaryPath = writeFakeTrainer({ version: '0.3.2' })
    const settings: AppSettings = {
      ...defaultSettings,
      trainingBackend: 'nam-cpu-trainer',
      namCpuTrainerPath: binaryPath
    }
    const summary = await validateNamCpuTrainerBackend(settings)
    expect(summary.overallOk).toBe(false)
    expect(summary.condaReachable.code).toBe('nam_cpu_trainer_version_too_old')
    expect(summary.condaReachable.message).toContain('0.3.2')
    expect(summary.condaReachable.suggestion).toContain('Download & Install')

    const verification = await verifyNamCpuTrainerBinary(binaryPath)
    expect(verification.versionOk).toBe(true)
    expect(verification.versionWarning).toContain('too old')
  })
})

describe('workspace probe in launch diagnostics', () => {
  it.skipIf(process.platform === 'win32')('checks the workspace is writable', async () => {
    const { inspectNamCpuTrainerTrainingLaunchDiagnostics } = await import('./binary')
    const binaryPath = writeFakeTrainer()
    const settings: AppSettings = {
      ...defaultSettings,
      trainingBackend: 'nam-cpu-trainer',
      namCpuTrainerPath: binaryPath
    }
    const workspaceRoot = join(tempDir, 'workspaces')
    const summary = await inspectNamCpuTrainerTrainingLaunchDiagnostics(settings, { workspaceRootPath: workspaceRoot })
    expect(summary.status).toBe('ready')
    expect(summary.checks.map((check) => check.code)).toContain('nam_cpu_trainer_version_ok')
    expect(existsSync(workspaceRoot)).toBe(true)
    expect(summary.checks.every((check) => check.status !== 'fail')).toBe(true)
  })
})
