import { chmodSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync, existsSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'
import { execFile } from 'child_process'
import { promisify } from 'util'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('electron', () => ({ app: undefined, net: undefined }))
vi.mock('electron-log/main', () => ({
  default: { info: vi.fn(), warn: vi.fn(), error: vi.fn() }
}))

import {
  downloadNamCpuTrainerBackend,
  fetchLatestNamCpuTrainerRelease,
  findNamCpuTrainerBinaryInDirectory,
  parseReleaseTagVersion,
  selectNamCpuTrainerAsset
} from './backendSetup'
import { compareVersionStrings, isSupportedTrainerVersion } from './binary'

const execFileAsync = promisify(execFile)

let tempDir: string
let previousInstallRoot: string | undefined

beforeEach(() => {
  tempDir = mkdtempSync(join(tmpdir(), 'nam-bot-backend-setup-'))
  process.env.NAM_BOT_BACKEND_INSTALL_ROOT = join(tempDir, 'backend-cache')
  previousInstallRoot = process.env.NAM_BOT_BACKEND_INSTALL_ROOT
})

afterEach(() => {
  vi.unstubAllGlobals()
  delete process.env.NAM_BOT_BACKEND_INSTALL_ROOT
  rmSync(tempDir, { recursive: true, force: true })
})

describe('parseReleaseTagVersion', () => {
  it('strips the v prefix', () => {
    expect(parseReleaseTagVersion('v0.5.0')).toBe('0.5.0')
    expect(parseReleaseTagVersion('0.4.0')).toBe('0.4.0')
  })

  it('returns null for non-version tags', () => {
    expect(parseReleaseTagVersion('latest')).toBeNull()
    expect(parseReleaseTagVersion('')).toBeNull()
    expect(parseReleaseTagVersion(null)).toBeNull()
  })
})

describe('compareVersionStrings / isSupportedTrainerVersion', () => {
  it('compares numerically, not lexically', () => {
    expect(compareVersionStrings('0.10.0', '0.9.1')).toBe(1)
    expect(compareVersionStrings('0.4.0', '0.4.0')).toBe(0)
    expect(compareVersionStrings('0.3.9', '0.4.0')).toBe(-1)
    expect(compareVersionStrings('1.0.0', '0.9.9')).toBe(1)
  })

  it('accepts the versions NAM-BOT can drive', () => {
    expect(isSupportedTrainerVersion('0.4.0')).toBe(true)
    expect(isSupportedTrainerVersion('0.5.0')).toBe(true)
    expect(isSupportedTrainerVersion('1.8.2')).toBe(true)
    expect(isSupportedTrainerVersion('0.3.2')).toBe(false)
    expect(isSupportedTrainerVersion(null)).toBe(false)
  })
})

describe('selectNamCpuTrainerAsset', () => {
  const release = {
    tag_name: 'v0.5.0',
    assets: [
      { name: 'nam-cpu-trainer-0.5.0-linux-x64v3.tgz', browser_download_url: 'https://example.com/linux.tgz', size: 111 },
      { name: 'nam-cpu-trainer-0.5.0-win-x64v3.zip', browser_download_url: 'https://example.com/win.zip', size: 222 },
      { name: 'nam-cpu-trainer-0.5.0-win-x64v3-setup.exe', browser_download_url: 'https://example.com/setup.exe', size: 333 },
      { name: 'nam-cpu-trainer-0.5.0-mac-arm64.tgz', browser_download_url: 'https://example.com/mac.tgz', size: 444 },
      { name: 'nam-cpu-trainer-0.5.0-mac-arm64.dmg', browser_download_url: 'https://example.com/mac.dmg', size: 555 }
    ]
  }

  it('picks the Windows zip for win32 x64', () => {
    expect(selectNamCpuTrainerAsset(release, 'win32', 'x64')).toMatchObject({ name: 'nam-cpu-trainer-0.5.0-win-x64v3.zip', sizeBytes: 222 })
  })

  it('picks the Linux tgz for linux x64', () => {
    expect(selectNamCpuTrainerAsset(release, 'linux', 'x64')).toMatchObject({ name: 'nam-cpu-trainer-0.5.0-linux-x64v3.tgz' })
  })

  it('picks the arm64 tgz for Apple Silicon Macs', () => {
    expect(selectNamCpuTrainerAsset(release, 'darwin', 'arm64')).toMatchObject({ name: 'nam-cpu-trainer-0.5.0-mac-arm64.tgz' })
  })

  it('returns null for Intel Macs (no prebuilt upstream asset)', () => {
    expect(selectNamCpuTrainerAsset(release, 'darwin', 'x64')).toBeNull()
  })

  it('falls back to loosely matching asset names', () => {
    const renamed = {
      assets: [
        { name: 'nam-cpu-trainer-0.6.0-windows-x64.zip', browser_download_url: 'https://example.com/w.zip', size: 1 },
        { name: 'source.tar.gz', browser_download_url: 'https://example.com/src', size: 2 }
      ]
    }
    expect(selectNamCpuTrainerAsset(renamed, 'win32', 'x64')).toMatchObject({ name: 'nam-cpu-trainer-0.6.0-windows-x64.zip' })
  })
})

describe('findNamCpuTrainerBinaryInDirectory', () => {
  it('finds the binary in the tgz layout (nested folder)', () => {
    const nested = join(tempDir, 'nested', 'nam-cpu-trainer')
    mkdirSync(nested, { recursive: true })
    writeFileSync(join(nested, 'nam-cpu-trainer'), '#!/bin/sh\n', 'utf-8')
    expect(findNamCpuTrainerBinaryInDirectory(join(tempDir, 'nested'))).toBe(join(nested, 'nam-cpu-trainer'))
  })

  it('finds the binary in the flat Windows zip layout', () => {
    const flat = join(tempDir, 'flat')
    mkdirSync(flat, { recursive: true })
    const binaryName = process.platform === 'win32' ? 'nam-cpu-trainer.exe' : 'nam-cpu-trainer'
    writeFileSync(join(flat, binaryName), 'stub', 'utf-8')
    expect(findNamCpuTrainerBinaryInDirectory(flat)).toBe(join(flat, binaryName))
  })

  it('returns null when the archive has no trainer', () => {
    const empty = join(tempDir, 'empty')
    mkdirSync(empty, { recursive: true })
    expect(findNamCpuTrainerBinaryInDirectory(empty)).toBeNull()
  })
})

function githubReleaseJson(tag: string, assets: Array<{ name: string; url: string; size: number }>): unknown {
  return {
    tag_name: tag,
    html_url: `https://github.com/mikeoliphant/nam-cpu-trainer/releases/tag/${tag}`,
    published_at: '2026-01-15T00:00:00Z',
    draft: false,
    prerelease: false,
    assets: assets.map((asset) => ({ name: asset.name, browser_download_url: asset.url, size: asset.size }))
  }
}

describe('fetchLatestNamCpuTrainerRelease', () => {
  it('maps the release and selects this platform asset', async () => {
    const fetchStub = vi.fn(async () => new Response(JSON.stringify(githubReleaseJson('v0.5.0', [
      { name: `nam-cpu-trainer-0.5.0-${process.platform === 'win32' ? 'win-x64v3.zip' : process.platform === 'darwin' ? 'mac-arm64.tgz' : 'linux-x64v3.tgz'}`, url: 'https://example.com/asset', size: 12345 },
      { name: 'nam-cpu-trainer-0.5.0-win-x64v3-setup.exe', url: 'https://example.com/setup', size: 1 }
    ])), { status: 200, headers: { 'content-type': 'application/json' } }))
    vi.stubGlobal('fetch', fetchStub)

    const info = await fetchLatestNamCpuTrainerRelease()
    expect(info.checkStatus).toBe('ok')
    expect(info.version).toBe('0.5.0')
    expect(info.tag).toBe('v0.5.0')
    expect(info.assetUrl).toBe('https://example.com/asset')
    expect(info.assetSizeBytes).toBe(12345)
    expect(fetchStub).toHaveBeenCalledWith(
      'https://api.github.com/repos/mikeoliphant/nam-cpu-trainer/releases/latest',
      expect.objectContaining({ headers: expect.objectContaining({ Accept: 'application/vnd.github+json' }) })
    )
  })

  it('reports rate limiting', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('rate limited', { status: 403 })))
    const info = await fetchLatestNamCpuTrainerRelease()
    expect(info.checkStatus).toBe('rate_limited')
    expect(info.errorMessage).toContain('rate-limiting')
  })

  it('reports offline network failures', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('fetch failed') }))
    const info = await fetchLatestNamCpuTrainerRelease()
    expect(info.checkStatus).toBe('offline')
  })
})

/** Build a release-like tgz whose trainer is a script answering --version. */
async function buildFakeReleaseArchive(version: string): Promise<{ path: string; size: number }> {
  const stage = join(tempDir, 'stage', 'nam-cpu-trainer')
  mkdirSync(stage, { recursive: true })
  const script = [
    '#!/usr/bin/env node',
    'const args = process.argv.slice(2)',
    `if (args.includes('--version')) { console.log('nam-cpu-trainer v${version}'); process.exit(0) }`,
    'if (args.includes(\'--gpu-check\')) { console.log(\'GPU: Fake GPU (discrete, 8.0 GB)\'); console.log(\'The GPU matches the CPU.\'); process.exit(0) }',
    'console.error(\'unsupported arguments\'); process.exit(2)',
    ''
  ].join('\n')
  const binaryName = process.platform === 'win32' ? 'nam-cpu-trainer.exe' : 'nam-cpu-trainer'
  writeFileSync(join(stage, binaryName), script, 'utf-8')
  chmodSync(join(stage, binaryName), 0o755)
  writeFileSync(join(stage, 'LICENSE'), 'GPL-3.0-only\n', 'utf-8')
  const archivePath = join(tempDir, 'stage', `nam-cpu-trainer-${version}-linux-x64v3.tgz`)
  await execFileAsync('tar', ['-czf', archivePath, '-C', join(tempDir, 'stage'), 'nam-cpu-trainer'])
  const { statSync } = await import('fs')
  return { path: archivePath, size: statSync(archivePath).size }
}

describe('downloadNamCpuTrainerBackend', () => {
  it.skipIf(process.platform === 'win32')('downloads, unpacks, verifies and prunes old versions', async () => {
    const archive = await buildFakeReleaseArchive('0.5.0')
    const installRoot = process.env.NAM_BOT_BACKEND_INSTALL_ROOT!
    // An old managed install that should be pruned after the new one lands.
    mkdirSync(join(installRoot, 'v0.4.0', 'nam-cpu-trainer'), { recursive: true })
    writeFileSync(join(installRoot, 'v0.4.0', 'nam-cpu-trainer', 'nam-cpu-trainer'), 'old', 'utf-8')
    // A stray non-version folder that must survive pruning.
    mkdirSync(join(installRoot, 'user-notes'), { recursive: true })

    const fetchStub = vi.fn(async (url: string | URL | Request) => {
      const target = typeof url === 'string' ? url : url.toString()
      if (target.includes('/releases/latest')) {
        return new Response(JSON.stringify(githubReleaseJson('v0.5.0', [
          { name: 'nam-cpu-trainer-0.5.0-linux-x64v3.tgz', url: 'https://example.com/asset.tgz', size: archive.size }
        ])), { status: 200, headers: { 'content-type': 'application/json' } })
      }
      const { readFileSync } = await import('fs')
      const bytes = readFileSync(archive.path)
      return new Response(new Uint8Array(bytes), { status: 200, headers: { 'content-length': String(bytes.byteLength) } })
    })
    vi.stubGlobal('fetch', fetchStub)

    const phases: Array<string | null> = []
    const result = await downloadNamCpuTrainerBackend((progress) => {
      phases.push(progress.phase)
      expect(progress.message == null || typeof progress.message === 'string').toBe(true)
    })

    expect(result.ok).toBe(true)
    expect(result.version).toBe('0.5.0')
    expect(result.releaseTag).toBe('v0.5.0')
    expect(result.installedPath).toBe(join(installRoot, 'v0.5.0', 'nam-cpu-trainer', 'nam-cpu-trainer'))
    expect(existsSync(result.installedPath!)).toBe(true)
    expect(phases[0]).toBe('checking')
    expect(phases).toContain('downloading')
    expect(phases).toContain('extracting')
    expect(phases).toContain('verifying')
    expect(phases[phases.length - 1]).toBe('done')

    // The old version was pruned; the non-version folder survives.
    expect(existsSync(join(installRoot, 'v0.4.0'))).toBe(false)
    expect(existsSync(join(installRoot, 'user-notes'))).toBe(true)
    expect(readdirSync(join(installRoot))).toContain('v0.5.0')

    // A second run reuses the install instead of re-downloading.
    const again = await downloadNamCpuTrainerBackend()
    expect(again.ok).toBe(true)
    expect(again.installedPath).toBe(result.installedPath)
    expect(fetchStub).toHaveBeenCalledTimes(3) // release info + download + release info (second run)
  })

  it.skipIf(process.platform === 'win32')('fails cleanly when the binary is missing from the archive', async () => {
    const stage = join(tempDir, 'bad-stage', 'nam-cpu-trainer')
    mkdirSync(stage, { recursive: true })
    writeFileSync(join(stage, 'README.txt'), 'no binary here', 'utf-8')
    const archivePath = join(tempDir, 'bad-stage', 'bad.tgz')
    await execFileAsync('tar', ['-czf', archivePath, '-C', join(tempDir, 'bad-stage'), 'nam-cpu-trainer'])

    vi.stubGlobal('fetch', vi.fn(async (url: string | URL | Request) => {
      const target = typeof url === 'string' ? url : url.toString()
      if (target.includes('/releases/latest')) {
        return new Response(JSON.stringify(githubReleaseJson('v0.5.0', [
          { name: 'nam-cpu-trainer-0.5.0-linux-x64v3.tgz', url: 'https://example.com/asset.tgz', size: 100 }
        ])), { status: 200, headers: { 'content-type': 'application/json' } })
      }
      const { readFileSync } = await import('fs')
      const bytes = readFileSync(archivePath)
      return new Response(new Uint8Array(bytes), { status: 200, headers: { 'content-length': String(bytes.byteLength) } })
    }))

    const result = await downloadNamCpuTrainerBackend()
    expect(result.ok).toBe(false)
    expect(result.errorMessage).toContain('did not contain')
  })
})
