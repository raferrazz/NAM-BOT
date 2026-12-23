// Automatic download and setup of the nam-cpu-trainer backend.
//
// NAM-BOT (MIT) does not bundle nam-cpu-trainer (GPL-3.0-only, by Mike
// Oliphant): the user's machine fetches the official release archive from
// GitHub on demand, so the two programs stay separate distributions. The
// archive is unpacked into NAM-BOT's own cache folder, the trainer binary is
// verified with --version, and its path is returned for Settings to use.
//
// Asset names follow nam-cpu-trainer's release workflow (.github/workflows/
// release.yml): nam-cpu-trainer-<version>-win-x64v3.zip, -linux-x64v3.tgz and
// -mac-arm64.tgz. The Windows zip unpacks its files at the archive root; the
// tgz archives unpack into a nam-cpu-trainer/ folder. Extraction uses the
// system tar (bsdtar on Windows 10+ handles zip; GNU/BSD tar handles tgz),
// with a PowerShell Expand-Archive fallback on Windows.

import { execFile } from 'child_process'
import { chmodSync, createWriteStream, existsSync, mkdirSync, mkdtempSync, readdirSync, renameSync, rmSync, statSync } from 'fs'
import { homedir, tmpdir } from 'os'
import { basename, join } from 'path'
import { promisify } from 'util'
import log from 'electron-log/main'
import type { NamCpuTrainerDownloadProgress, NamCpuTrainerReleaseInfo, NamCpuTrainerSetupResult } from '../../types'
import { NAM_CPU_TRAINER_BINARY_NAME, isSupportedTrainerVersion, verifyNamCpuTrainerBinary } from './binary'

const execFileAsync = promisify(execFile)

/** Upstream project the releases are downloaded from. */
export const NAM_CPU_TRAINER_REPO = 'mikeoliphant/nam-cpu-trainer'
const RELEASES_API_URL = `https://api.github.com/repos/${NAM_CPU_TRAINER_REPO}/releases`
const RELEASE_LIST_TIMEOUT_MS = 30_000
const DOWNLOAD_TIMEOUT_MS = 15 * 60_000
const USER_AGENT = 'NAM-BOT backend setup'

interface GithubReleaseAsset {
  name?: unknown
  browser_download_url?: unknown
  size?: unknown
}

interface GithubRelease {
  tag_name?: unknown
  html_url?: unknown
  published_at?: unknown
  draft?: unknown
  prerelease?: unknown
  assets?: unknown
}

/** Minimal shape of Electron used here, so tests without a full mock still run. */
interface LazyElectron {
  app?: { getPath?: (name: string) => string }
  net?: { fetch?: typeof fetch }
}

let cachedElectron: LazyElectron | null = null

async function loadElectron(): Promise<LazyElectron> {
  cachedElectron ??= await import('electron') as unknown as LazyElectron
  return cachedElectron
}

/** Read app.getPath('userData') without assuming the Electron module is complete (tests mock it). */
async function electronUserDataPath(): Promise<string | null> {
  try {
    const electron = await loadElectron()
    const userData = electron.app?.getPath?.('userData')
    return typeof userData === 'string' && userData.length > 0 ? userData : null
  } catch {
    return null
  }
}

/** fetch that prefers Electron's net (system proxy support) and falls back to Node's. */
async function fetchWithElectronNet(url: string, init?: RequestInit): Promise<Response> {
  let netFetch: typeof fetch | undefined
  try {
    const electron = await loadElectron()
    netFetch = electron.net?.fetch
  } catch {
    // Electron module unavailable or partial (tests): use Node's fetch.
    netFetch = undefined
  }
  if (typeof netFetch === 'function') {
    try {
      return await netFetch(url, init)
    } catch (error) {
      log.warn(`Electron net.fetch failed for ${url}; retrying with Node fetch:`, error)
    }
  }
  return fetch(url, init)
}

/**
 * Where downloaded backends live. Tests can point it elsewhere with the
 * NAM_BOT_BACKEND_INSTALL_ROOT environment variable.
 */
export async function getBackendInstallRoot(): Promise<string> {
  const override = process.env.NAM_BOT_BACKEND_INSTALL_ROOT
  if (override) {
    return override
  }
  const userData = await electronUserDataPath()
  if (userData) {
    return join(userData, 'backend-cache', 'nam-cpu-trainer')
  }
  return join(homedir(), '.nam-bot', 'backend-cache', 'nam-cpu-trainer')
}

/** 'v0.5.0' -> '0.5.0'; returns null for tags without a version. */
export function parseReleaseTagVersion(tag: string | null | undefined): string | null {
  if (typeof tag !== 'string' || tag.length === 0) {
    return null
  }
  const match = /^v?(\d+(?:\.\d+)*)/.exec(tag.trim())
  return match ? match[1] : null
}

export interface SelectedReleaseAsset {
  name: string
  url: string
  sizeBytes: number | null
}

/** Asset naming rules, per nam-cpu-trainer's release workflow. */
function platformAssetPatterns(platform: string, arch: string): Array<{ preferred: RegExp; fallback: RegExp }> {
  if (platform === 'win32' && arch === 'x64') {
    return [{ preferred: /-win-x64v3\.zip$/i, fallback: /win[^/]*x64[^/]*\.zip$/i }]
  }
  if (platform === 'linux' && arch === 'x64') {
    return [{ preferred: /-linux-x64v3\.t?gz$/i, fallback: /linux[^/]*x64[^/]*\.t?gz$/i }]
  }
  if (platform === 'darwin' && arch === 'arm64') {
    return [{ preferred: /-mac-arm64\.t?gz$/i, fallback: /mac[^/]*arm64[^/]*\.t?gz$/i }]
  }
  return []
}

/** Human explanation for platforms without a prebuilt release asset. */
export function noAssetExplanation(platform: string, arch: string): string {
  if (platform === 'darwin' && arch !== 'arm64') {
    return 'nam-cpu-trainer publishes prebuilt releases for Apple Silicon Macs only. Build it from source (github.com/mikeoliphant/nam-cpu-trainer) and point the path at the binary.'
  }
  return `nam-cpu-trainer does not publish a release archive for this system (${platform} ${arch}). Build it from source and point the path at the binary.`
}

/** Pick this platform's archive out of a GitHub release, or null when there is none. */
export function selectNamCpuTrainerAsset(release: GithubRelease, platform: string, arch: string): SelectedReleaseAsset | null {
  const assets = Array.isArray(release.assets) ? release.assets as GithubReleaseAsset[] : []
  const named: SelectedReleaseAsset[] = []
  for (const asset of assets) {
    const name = typeof asset.name === 'string' ? asset.name : null
    const url = typeof asset.browser_download_url === 'string' ? asset.browser_download_url : null
    if (name == null || url == null) {
      continue
    }
    named.push({
      name,
      url,
      sizeBytes: typeof asset.size === 'number' && Number.isFinite(asset.size) ? asset.size : null
    })
  }

  for (const { preferred } of platformAssetPatterns(platform, arch)) {
    const exact = named.find((asset) => preferred.test(asset.name))
    if (exact) {
      return exact
    }
  }
  for (const { fallback } of platformAssetPatterns(platform, arch)) {
    const loose = named.find((asset) => fallback.test(asset.name))
    if (loose) {
      return loose
    }
  }
  return null
}

function isGithubRelease(value: unknown): value is GithubRelease {
  return typeof value === 'object' && value !== null
}

async function fetchJson(url: string): Promise<{ status: number; body: unknown; rateLimited: boolean }> {
  const response = await fetchWithElectronNet(url, {
    headers: { Accept: 'application/vnd.github+json', 'User-Agent': USER_AGENT },
    signal: AbortSignal.timeout(RELEASE_LIST_TIMEOUT_MS)
  })
  const rateLimited = response.status === 403 || response.status === 429
  let body: unknown = null
  try {
    body = await response.json()
  } catch {
    body = null
  }
  return { status: response.status, body, rateLimited }
}

function offlineError(error: unknown): boolean {
  return error instanceof TypeError || (error instanceof Error && /fetch|network|ENOTFOUND|ECONNREFUSED|ETIMEDOUT|abort/i.test(error.message))
}

/** Look up the latest published nam-cpu-trainer release and this platform's asset. */
export async function fetchLatestNamCpuTrainerRelease(): Promise<NamCpuTrainerReleaseInfo> {
  const checkedAt = new Date().toISOString()
  try {
    let release: GithubRelease | null = null
    let latest = await fetchJson(`${RELEASES_API_URL}/latest`)
    if (latest.status === 404) {
      // No fully "latest" release (only drafts/prereleases): take the newest non-draft.
      const list = await fetchJson(`${RELEASES_API_URL}?per_page=20`)
      if (list.status === 200 && Array.isArray(list.body)) {
        release = (list.body as unknown[]).find((entry) => isGithubRelease(entry) && entry.draft !== true) ?? null
      }
    } else if (latest.status === 200 && isGithubRelease(latest.body)) {
      release = latest.body
    }
    if (release == null) {
      return {
        checkedAt,
        version: null,
        tag: null,
        releaseUrl: `https://github.com/${NAM_CPU_TRAINER_REPO}/releases`,
        publishedAt: null,
        assetName: null,
        assetUrl: null,
        assetSizeBytes: null,
        checkStatus: latest.rateLimited ? 'rate_limited' : 'error',
        errorMessage: latest.rateLimited
          ? 'GitHub is rate-limiting API requests from this network. Try again in a few minutes.'
          : `No published nam-cpu-trainer release was found (GitHub answered ${latest.status}).`
      }
    }

    const tag = typeof release.tag_name === 'string' ? release.tag_name : null
    const asset = selectNamCpuTrainerAsset(release, process.platform, process.arch)
    if (!asset) {
      return {
        checkedAt,
        version: parseReleaseTagVersion(tag),
        tag,
        releaseUrl: typeof release.html_url === 'string' ? release.html_url : `https://github.com/${NAM_CPU_TRAINER_REPO}/releases`,
        publishedAt: typeof release.published_at === 'string' ? release.published_at : null,
        assetName: null,
        assetUrl: null,
        assetSizeBytes: null,
        checkStatus: 'no_asset_for_platform',
        errorMessage: noAssetExplanation(process.platform, process.arch)
      }
    }

    return {
      checkedAt,
      version: parseReleaseTagVersion(tag),
      tag,
      releaseUrl: typeof release.html_url === 'string' ? release.html_url : `https://github.com/${NAM_CPU_TRAINER_REPO}/releases`,
      publishedAt: typeof release.published_at === 'string' ? release.published_at : null,
      assetName: asset.name,
      assetUrl: asset.url,
      assetSizeBytes: asset.sizeBytes,
      checkStatus: 'ok',
      errorMessage: null
    }
  } catch (error) {
    return {
      checkedAt,
      version: null,
      tag: null,
      releaseUrl: `https://github.com/${NAM_CPU_TRAINER_REPO}/releases`,
      publishedAt: null,
      assetName: null,
      assetUrl: null,
      assetSizeBytes: null,
      checkStatus: offlineError(error) ? 'offline' : 'error',
      errorMessage: error instanceof Error ? error.message : 'The release check failed.'
    }
  }
}

/** Find the trainer binary inside an extracted archive (root or nam-cpu-trainer/ subfolder). */
export function findNamCpuTrainerBinaryInDirectory(root: string, maxDepth = 3): string | null {
  const binaryName = process.platform === 'win32' ? 'nam-cpu-trainer.exe' : 'nam-cpu-trainer'
  const visit = (directory: string, depth: number): string | null => {
    let entries
    try {
      entries = readdirSync(directory, { withFileTypes: true })
    } catch {
      return null
    }
    for (const entry of entries) {
      const entryPath = join(directory, entry.name)
      if (entry.isFile() && entry.name === binaryName) {
        return entryPath
      }
    }
    if (depth <= 0) {
      return null
    }
    for (const entry of entries) {
      if (entry.isDirectory() && entry.name !== '.git') {
        const found = visit(join(directory, entry.name), depth - 1)
        if (found) {
          return found
        }
      }
    }
    return null
  }
  return visit(root, maxDepth)
}

/** Unpack the release archive with the system tar; PowerShell fallback for Windows zips. */
async function extractReleaseArchive(archivePath: string, targetDir: string): Promise<void> {
  const isZip = /\.zip$/i.test(archivePath)
  const tarArgs = isZip ? ['-xf', archivePath, '-C', targetDir] : ['-xzf', archivePath, '-C', targetDir]
  try {
    await execFileAsync('tar', tarArgs, { timeout: 300_000, windowsHide: true })
    return
  } catch (tarError) {
    if (process.platform !== 'win32' || !isZip) {
      throw new Error(`Could not unpack ${basename(archivePath)}: ${tarError instanceof Error ? tarError.message : String(tarError)}`)
    }
  }
  // Windows without bsdtar: Expand-Archive (PowerShell 5+).
  const command = [
    '$ErrorActionPreference = \'Stop\'',
    `Expand-Archive -LiteralPath '${archivePath.replace(/'/g, '\'\'')}' -DestinationPath '${targetDir.replace(/'/g, '\'\'')}' -Force`
  ].join('; ')
  try {
    await execFileAsync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', command], { timeout: 300_000, windowsHide: true })
  } catch (powerShellError) {
    throw new Error(`Neither tar nor PowerShell could unpack ${basename(archivePath)}: ${powerShellError instanceof Error ? powerShellError.message : String(powerShellError)}`)
  }
}

/** Make the trainer (and companion tools) executable on macOS/Linux. */
function makeExtractedBinariesExecutable(extractDir: string): void {
  if (process.platform === 'win32') {
    return
  }
  for (const name of ['nam-cpu-trainer', 'nam-eval', 'NamTrainerGui']) {
    const path = join(extractDir, name)
    try {
      const stats = statSync(path)
      if (stats.isFile()) {
        chmodSync(path, 0o755)
      }
    } catch {
      // Not in this archive layout; fine.
    }
  }
}

/** Version-tag-shaped directory names (v0.4.0, 0.5.0), so pruning never removes stray files. */
function isVersionDirectoryName(name: string): boolean {
  return /^v?\d+(\.\d+)+$/.test(name)
}

/** Remove previously downloaded versions, keeping the directory just installed. */
function pruneOldInstalls(installRoot: string, keepDirectoryName: string): void {
  try {
    for (const entry of readdirSync(installRoot, { withFileTypes: true })) {
      if (entry.isDirectory() && isVersionDirectoryName(entry.name) && entry.name !== keepDirectoryName) {
        rmSync(join(installRoot, entry.name), { recursive: true, force: true })
      }
    }
  } catch (error) {
    log.warn('Could not prune old nam-cpu-trainer installs:', error)
  }
}

function downloadProgress(phase: NamCpuTrainerDownloadProgress['phase'], version: string | null, receivedBytes: number | null = null, totalBytes: number | null = null, message: string | null = null): NamCpuTrainerDownloadProgress {
  return { phase, version, receivedBytes, totalBytes, message }
}

function formatMib(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`
}

/** True when a version directory already holds a working, supported binary. */
async function isUsableInstall(binaryPath: string): Promise<boolean> {
  if (!existsSync(binaryPath)) {
    return false
  }
  const verification = await verifyNamCpuTrainerBinary(binaryPath)
  return verification.versionOk && isSupportedTrainerVersion(verification.version)
}

/**
 * Download and set up the latest nam-cpu-trainer release for this platform.
 * Reports progress through onProgress; resolves with the install result.
 */
export async function downloadNamCpuTrainerBackend(
  onProgress: (progress: NamCpuTrainerDownloadProgress) => void = () => undefined
): Promise<NamCpuTrainerSetupResult> {
  const failure = (errorMessage: string, tag: string | null = null): NamCpuTrainerSetupResult => {
    onProgress(downloadProgress('error', parseReleaseTagVersion(tag), null, null, errorMessage))
    return { ok: false, version: null, releaseTag: tag, installedPath: null, installDirectory: null, errorMessage }
  }

  onProgress(downloadProgress('checking', null, null, null, 'Checking the latest nam-cpu-trainer release...'))
  const release = await fetchLatestNamCpuTrainerRelease()
  if (release.checkStatus !== 'ok' || !release.assetUrl || !release.tag) {
    return failure(release.errorMessage ?? 'The latest nam-cpu-trainer release could not be determined.', release.tag)
  }

  const version = release.version ?? release.tag
  const installRoot = await getBackendInstallRoot()
  const installDirName = release.tag.replace(/[^A-Za-z0-9._-]/g, '')
  const installDir = join(installRoot, installDirName)

  // Already downloaded (e.g. a repeated click): reuse it after re-verifying.
  // The archive layout differs by platform (tgz unpacks into nam-cpu-trainer/,
  // the Windows zip unpacks flat), so search for the binary.
  const existingBinary = findNamCpuTrainerBinaryInDirectory(installDir)
  if (existingBinary != null && await isUsableInstall(existingBinary)) {
    const message = `nam-cpu-trainer ${version} is already installed here.`
    onProgress(downloadProgress('done', version, null, null, message))
    return { ok: true, version, releaseTag: release.tag, installedPath: existingBinary, installDirectory: installDir, errorMessage: null }
  }

  // Download the archive to a temp file, streaming progress.
  onProgress(downloadProgress('downloading', version, 0, release.assetSizeBytes, `Downloading ${release.assetName}...`))
  let tempArchivePath: string | null = null
  try {
    mkdirSync(installRoot, { recursive: true })
    tempArchivePath = join(mkdtempSync(join(tmpdir(), 'nam-bot-backend-')), `archive${release.assetName != null && /\.zip$/i.test(release.assetName) ? '.zip' : '.tgz'}`)

    const response = await fetchWithElectronNet(release.assetUrl, {
      headers: { 'User-Agent': USER_AGENT },
      signal: AbortSignal.timeout(DOWNLOAD_TIMEOUT_MS)
    })
    if (!response.ok || response.body == null) {
      throw new Error(`The download failed (HTTP ${response.status}).`)
    }
    const totalBytes = Number(response.headers.get('content-length')) || release.assetSizeBytes
    const reader = response.body.getReader()
    const output = createWriteStream(tempArchivePath)
    let receivedBytes = 0
    let lastReportAt = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done) {
        break
      }
      if (value != null) {
        receivedBytes += value.byteLength
        output.write(value)
        const now = Date.now()
        if (now - lastReportAt > 200) {
          lastReportAt = now
          onProgress(downloadProgress('downloading', version, receivedBytes, totalBytes, `Downloading ${release.assetName}...`))
        }
      }
    }
    await new Promise<void>((resolve, reject) => {
      output.end((error?: Error | null) => (error ? reject(error) : resolve()))
    })
    onProgress(downloadProgress('downloading', version, receivedBytes, totalBytes, `Downloaded ${formatMib(receivedBytes)}.`))

    // Unpack into a staging folder, then swap it into place.
    onProgress(downloadProgress('extracting', version, null, null, 'Unpacking the release archive...'))
    rmSync(installDir, { recursive: true, force: true })
    const stagingDir = join(mkdtempSync(join(tmpdir(), 'nam-bot-backend-extract-')), 'content')
    mkdirSync(stagingDir, { recursive: true })
    try {
      await extractReleaseArchive(tempArchivePath, stagingDir)
      makeExtractedBinariesExecutable(stagingDir)
      renameSync(stagingDir, installDir)
    } catch (error) {
      rmSync(stagingDir, { recursive: true, force: true })
      rmSync(installDir, { recursive: true, force: true })
      throw error
    }

    // Locate the trainer in whatever layout the archive used.
    const extractedBinary = findNamCpuTrainerBinaryInDirectory(installDir)
    if (extractedBinary == null) {
      rmSync(installDir, { recursive: true, force: true })
      throw new Error(`The ${release.assetName} archive did not contain a ${NAM_CPU_TRAINER_BINARY_NAME} program.`)
    }

    // Verify the binary actually runs.
    onProgress(downloadProgress('verifying', version, null, null, `Verifying nam-cpu-trainer ${version}...`))
    const verification = await verifyNamCpuTrainerBinary(extractedBinary)
    if (!verification.versionOk) {
      rmSync(installDir, { recursive: true, force: true })
      throw new Error(`The downloaded binary did not pass verification: ${verification.errorMessage ?? 'it did not answer --version.'}`)
    }
    if (!isSupportedTrainerVersion(verification.version)) {
      rmSync(installDir, { recursive: true, force: true })
      throw new Error(`The latest release reports version ${verification.version}, which is older than NAM-BOT supports.`)
    }

    pruneOldInstalls(installRoot, installDirName)

    const message = `nam-cpu-trainer ${verification.version} is installed and ready.`
    onProgress(downloadProgress('done', verification.version, null, null, message))
    log.info('Downloaded and installed nam-cpu-trainer:', { version: verification.version, path: extractedBinary })
    return {
      ok: true,
      version: verification.version,
      releaseTag: release.tag,
      installedPath: extractedBinary,
      installDirectory: installDir,
      errorMessage: null
    }
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'The download failed.'
    log.error('nam-cpu-trainer download failed:', error)
    return failure(errorMessage, release.tag)
  } finally {
    if (tempArchivePath != null) {
      try {
        rmSync(tempArchivePath, { recursive: true, force: true })
        rmSync(join(tempArchivePath, '..'), { recursive: true, force: true })
      } catch {
        // Best-effort temp cleanup.
      }
    }
  }
}
