// Discovery, verification and diagnostics for the nam-cpu-trainer executable.
//
// The nam-cpu-trainer backend must work without Conda, Python or PyTorch, so
// these checks probe the native binary directly: PATH and standard install
// locations for discovery, `--version` and `--gpu-check` for verification.

import { execFile, execFileSync, spawn } from 'child_process'
import { existsSync, statSync } from 'fs'
import { homedir } from 'os'
import { join } from 'path'
import log from 'electron-log/main'
import type {
  AcceleratorDiagnosticsSummary,
  AppSettings,
  BackendCheckResult,
  BackendValidationSummary,
  NamCpuTrainerBinaryCheckResult,
  NamCpuTrainerBinaryDiscoverySummary,
  TrainingLaunchCheckResult,
  TrainingLaunchDiagnosticsIssue,
  TrainingLaunchDiagnosticsStatus,
  TrainingLaunchDiagnosticsSummary
} from '../../types'

export const NAM_CPU_TRAINER_BINARY_NAME = process.platform === 'win32' ? 'nam-cpu-trainer.exe' : 'nam-cpu-trainer'
const VERSION_TIMEOUT_MS = 15_000
const GPU_CHECK_TIMEOUT_MS = 120_000

/**
 * Oldest nam-cpu-trainer release NAM-BOT can drive: v0.4.0 introduced
 * --train-section / --validation-section, which every mapped command line
 * relies on. v0.5.0 adds --delay/--patience; NAM-BOT uses --patience for
 * per-model auto-stopping when the trainer is new enough (see
 * supportsPatienceFlag) and falls back to the shared flag set on v0.4.0.
 */
export const MINIMUM_NAM_CPU_TRAINER_VERSION = '0.4.0'

/** First nam-cpu-trainer release with --patience (per-model early stopping). */
export const PATIENCE_MIN_TRAINER_VERSION = '0.5.0'

/** True when the trainer's version accepts --patience (v0.5.0 and newer). */
export function supportsPatienceFlag(version: string | null | undefined): boolean {
  if (version == null) {
    return false
  }
  return compareVersionStrings(version, PATIENCE_MIN_TRAINER_VERSION) >= 0
}

/** Loose semver compare ('0.10.0' > '0.9.1' > '0.9.0-rc1'): -1, 0 or 1. */
export function compareVersionStrings(a: string, b: string): number {
  const split = (value: string): number[] => value.split(/[.+-]/).map((part) => Number.parseInt(part, 10)).map((part) => (Number.isFinite(part) ? part : 0))
  const left = split(a)
  const right = split(b)
  const length = Math.max(left.length, right.length)
  for (let index = 0; index < length; index += 1) {
    const delta = (left[index] ?? 0) - (right[index] ?? 0)
    if (delta !== 0) {
      return delta < 0 ? -1 : 1
    }
  }
  return 0
}

/** True when a trainer version supports every flag the CLI mapper passes. */
export function isSupportedTrainerVersion(version: string | null): boolean {
  if (version == null) {
    return false
  }
  return compareVersionStrings(version, MINIMUM_NAM_CPU_TRAINER_VERSION) >= 0
}

function isExecutableFile(path: string): boolean {
  try {
    const stats = statSync(path)
    if (!stats.isFile()) {
      return false
    }
    if (process.platform === 'win32') {
      return true
    }
    return (stats.mode & 0o111) !== 0
  } catch {
    return false
  }
}

/** Standard install locations, per nam-cpu-trainer's release packages. */
function standardBinaryLocations(): string[] {
  const home = homedir()
  const locations: string[] = []
  if (process.platform === 'win32') {
    locations.push(
      join(process.env.LOCALAPPDATA ?? join(home, 'AppData', 'Local'), 'Programs', 'nam-cpu-trainer', NAM_CPU_TRAINER_BINARY_NAME),
      join(process.env.ProgramFiles ?? 'C:\\Program Files', 'nam-cpu-trainer', NAM_CPU_TRAINER_BINARY_NAME),
      join(process.env['ProgramFiles(x86)'] ?? 'C:\\Program Files (x86)', 'nam-cpu-trainer', NAM_CPU_TRAINER_BINARY_NAME)
    )
  } else if (process.platform === 'darwin') {
    locations.push(
      '/usr/local/bin/nam-cpu-trainer',
      '/opt/homebrew/bin/nam-cpu-trainer',
      join(home, 'bin', 'nam-cpu-trainer'),
      join(home, '.local/bin/nam-cpu-trainer')
    )
  } else {
    locations.push(
      '/usr/local/bin/nam-cpu-trainer',
      '/usr/bin/nam-cpu-trainer',
      '/opt/nam-cpu-trainer/nam-cpu-trainer',
      join(home, '.local/bin/nam-cpu-trainer'),
      join(home, 'bin', 'nam-cpu-trainer')
    )
  }
  return locations
}

function pathEntries(): string[] {
  const pathValue = process.env.PATH ?? ''
  return pathValue.split(process.platform === 'win32' ? ';' : ':').filter((entry) => entry.trim().length > 0)
}

/** Fast, synchronous discovery: PATH directories plus standard locations. */
export function discoverNamCpuTrainerBinarySync(): string | null {
  const candidates = [
    ...pathEntries().map((entry) => join(entry, NAM_CPU_TRAINER_BINARY_NAME)),
    ...standardBinaryLocations()
  ]
  for (const candidate of candidates) {
    if (isExecutableFile(candidate)) {
      return candidate
    }
  }
  return null
}

export function discoverNamCpuTrainerBinary(): NamCpuTrainerBinaryDiscoverySummary {
  const searchedLocations = [
    ...pathEntries().map((entry) => join(entry, NAM_CPU_TRAINER_BINARY_NAME)),
    ...standardBinaryLocations()
  ]
  const resolvedPath = discoverNamCpuTrainerBinarySync()
  return {
    checkedAt: new Date().toISOString(),
    isOnPath: resolvedPath != null && pathEntries().some((entry) => join(entry, NAM_CPU_TRAINER_BINARY_NAME) === resolvedPath),
    resolvedPath,
    searchedLocations
  }
}

/** Resolve the effective binary path for a settings object (explicit path wins). */
export function resolveNamCpuTrainerBinaryPath(settings: AppSettings): string | null {
  const configured = settings.namCpuTrainerPath?.trim()
  if (configured) {
    return configured
  }
  return discoverNamCpuTrainerBinarySync()
}

export function parseTrainerVersion(output: string): string | null {
  // Current builds print "nam-cpu-trainer v1.8.2"; the argparse --version
  // action in older builds prints a bare "0.5.0" line.
  const match = /(?:nam-cpu-trainer\s+v|^)\s*([0-9][0-9A-Za-z.+-]*)\s*$/m.exec(output.trim())
  return match ? match[1] : null
}

const SYNC_VERSION_TIMEOUT_MS = 5_000
const SYNC_VERSION_CACHE_MS = 5 * 60_000
const syncVersionCache = new Map<string, { version: string | null; probedAt: number }>()

/**
 * Synchronous `--version` probe with a short cache, used at job-launch time to
 * decide version-gated flags like --patience. A null version (probe failed or
 * binary missing) makes the CLI mapper fall back to the flags every release
 * accepts, so a failed probe never blocks a run.
 */
export function probeNamCpuTrainerVersionSync(binaryPath: string | null | undefined): string | null {
  if (!binaryPath) {
    return null
  }
  const cached = syncVersionCache.get(binaryPath)
  if (cached && Date.now() - cached.probedAt < SYNC_VERSION_CACHE_MS) {
    return cached.version
  }
  let version: string | null = null
  try {
    const output = execFileSync(binaryPath, ['--version'], {
      timeout: SYNC_VERSION_TIMEOUT_MS,
      windowsHide: true,
      encoding: 'utf-8',
      stdio: ['ignore', 'pipe', 'pipe']
    })
    version = parseTrainerVersion(output)
  } catch (error) {
    log.warn('Could not probe the nam-cpu-trainer version at launch:', error)
  }
  syncVersionCache.set(binaryPath, { version, probedAt: Date.now() })
  return version
}

interface CommandResult {
  ok: boolean
  output: string
  exitCode: number | null
  timedOut: boolean
  errorMessage: string | null
}

function runBinary(binaryPath: string, args: string[], timeoutMs: number): Promise<CommandResult> {
  return new Promise((resolve) => {
    let child
    try {
      child = spawn(binaryPath, args, { windowsHide: true, shell: false })
    } catch (error) {
      resolve({
        ok: false,
        output: '',
        exitCode: null,
        timedOut: false,
        errorMessage: error instanceof Error ? error.message : 'The trainer binary could not be started.'
      })
      return
    }

    let output = ''
    let settled = false
    let timeout: NodeJS.Timeout | null = null
    const settle = (result: CommandResult): void => {
      if (settled) return
      settled = true
      if (timeout) clearTimeout(timeout)
      resolve(result)
    }

    child.stdout?.on('data', (data: Buffer | string) => { output += data.toString() })
    child.stderr?.on('data', (data: Buffer | string) => { output += data.toString() })
    child.on('error', (error: Error) => settle({ ok: false, output, exitCode: null, timedOut: false, errorMessage: error.message }))
    child.on('close', (code: number | null) => settle({ ok: code === 0, output, exitCode: code, timedOut: false, errorMessage: null }))

    timeout = setTimeout(() => {
      try {
        if (process.platform === 'win32') {
          execFile('taskkill', ['/PID', String(child.pid), '/T', '/F'], () => undefined)
        } else if (child.pid) {
          process.kill(-child.pid, 'SIGKILL')
        } else {
          child.kill('SIGKILL')
        }
      } catch {
        child.kill('SIGKILL')
      }
      settle({ ok: false, output, exitCode: null, timedOut: true, errorMessage: 'The trainer binary did not respond in time.' })
    }, timeoutMs)
  })
}

interface CachedVersion {
  path: string
  mtimeMs: number
  version: string | null
}

/**
 * Recent --version answers, keyed by resolved path. Job launches ask for the
 * version before building the command line (to decide on --patience), so the
 * probe is cached per binary and invalidated when the file changes.
 */
const versionProbeCache = new Map<string, CachedVersion>()
const inFlightVersionProbes = new Map<string, Promise<string | null>>()

/**
 * Fast version probe for launch-time decisions: runs only --version (no GPU
 * check), caches by path and file mtime, and resolves null on any failure
 * (callers fall back to the conservative v0.4.0 flag set).
 */
export async function getNamCpuTrainerVersion(binaryPath: string): Promise<string | null> {
  let mtimeMs = 0
  try {
    mtimeMs = statSync(binaryPath).mtimeMs
  } catch {
    return null
  }
  const cached = versionProbeCache.get(binaryPath)
  if (cached && cached.mtimeMs === mtimeMs) {
    return cached.version
  }
  const inFlight = inFlightVersionProbes.get(binaryPath)
  if (inFlight) {
    return inFlight
  }
  const probe = (async (): Promise<string | null> => {
    const result = await runBinary(binaryPath, ['--version'], VERSION_TIMEOUT_MS)
    if (!result.ok) {
      // Transient failure (or a broken binary): don't cache, so the next
      // launch retries and can pick up --patience support again.
      return null
    }
    const version = parseTrainerVersion(result.output)
    versionProbeCache.set(binaryPath, { path: binaryPath, mtimeMs, version })
    return version
  })()
  inFlightVersionProbes.set(binaryPath, probe)
  try {
    return await probe
  } finally {
    inFlightVersionProbes.delete(binaryPath)
  }
}

/** Test hook: forget cached --version answers. */
export function clearNamCpuTrainerVersionCache(): void {
  versionProbeCache.clear()
}

/** "Test / Verify Binary": --version plus an optional GPU-vs-CPU check. */
export async function verifyNamCpuTrainerBinary(binaryPathInput: string | null): Promise<NamCpuTrainerBinaryCheckResult> {
  const binaryPath = binaryPathInput?.trim() || null
  const base: NamCpuTrainerBinaryCheckResult = {
    checkedAt: new Date().toISOString(),
    path: binaryPath,
    pathExists: false,
    pathExecutable: false,
    versionOk: false,
    version: null,
    versionOutput: null,
    gpuCheck: { ran: false, ok: null, gpuAvailable: null, gpuName: null, output: '', errorMessage: null },
    errorMessage: null
  }

  if (!binaryPath) {
    return { ...base, errorMessage: 'No nam-cpu-trainer executable is configured. Browse for it or run Auto-detect.' }
  }

  const pathExists = existsSync(binaryPath)
  const pathExecutable = isExecutableFile(binaryPath)
  if (!pathExists && !binaryPath.includes('\\') && !binaryPath.includes('/')) {
    // A bare command name: it may still resolve through PATH when spawned.
    const resolved = discoverNamCpuTrainerBinarySync()
    if (resolved) {
      return verifyNamCpuTrainerBinary(resolved)
    }
  }
  if (!pathExists) {
    return { ...base, pathExists: false, errorMessage: `The file was not found: ${binaryPath}` }
  }
  if (!pathExecutable) {
    return { ...base, pathExists: true, pathExecutable: false, errorMessage: 'The file exists but is not executable. Check its permissions.' }
  }

  const versionResult = await runBinary(binaryPath, ['--version'], VERSION_TIMEOUT_MS)
  const version = parseTrainerVersion(versionResult.output)
  if (!versionResult.ok || !version) {
    return {
      ...base,
      pathExists: true,
      pathExecutable: true,
      versionOutput: versionResult.output.trim() || null,
      errorMessage: versionResult.timedOut
        ? 'The binary started but did not answer --version in time.'
        : `The binary did not report a nam-cpu-trainer version. ${versionResult.errorMessage ?? versionResult.output.trim().slice(0, 400)}`
    }
  }

  const versionWarning = isSupportedTrainerVersion(version)
    ? null
    : `nam-cpu-trainer ${version} is too old: NAM-BOT needs ${MINIMUM_NAM_CPU_TRAINER_VERSION} or newer (it uses the --train-section / --validation-section options). Use "Download & Install" in Settings to get the latest release, or update your copy.`

  const gpuResult = await runBinary(binaryPath, ['--gpu-check'], GPU_CHECK_TIMEOUT_MS)
  const gpuAvailable = /The GPU matches the CPU\./.test(gpuResult.output)
  const gpuFailed = /No GPU to use|The GPU failed|doesn't match the CPU|no GPU support/i.test(gpuResult.output)
  const gpuNameMatch = /GPU:\s*(.+?)(?:\s+\(|$)/m.exec(gpuResult.output)

  return {
    checkedAt: new Date().toISOString(),
    path: binaryPath,
    pathExists: true,
    pathExecutable: true,
    versionOk: true,
    version,
    versionWarning,
    versionOutput: versionResult.output.trim(),
    gpuCheck: {
      ran: true,
      ok: gpuResult.ok,
      gpuAvailable: gpuResult.ok && gpuAvailable ? true : gpuFailed ? false : null,
      gpuName: gpuNameMatch ? gpuNameMatch[1].trim() : null,
      output: gpuResult.output.trim(),
      errorMessage: gpuResult.errorMessage
    },
    errorMessage: null
  }
}

function createCheck(ok: boolean, code: string, title: string, message: string, detail?: string, suggestion?: string): BackendCheckResult {
  return { ok, code, title, message, detail, suggestion }
}

function notRequiredCheck(title: string, message: string): BackendCheckResult {
  return createCheck(true, 'not_required_for_nam_cpu_trainer', title, message)
}

/**
 * Backend validation for nam-cpu-trainer mode. The Conda/Python rows become
 * informational passes: they must neither block queueing nor raise warnings.
 */
export async function validateNamCpuTrainerBackend(settings: AppSettings): Promise<BackendValidationSummary> {
  const binaryPath = resolveNamCpuTrainerBinaryPath(settings)
  let binaryCheck: BackendCheckResult

  if (!binaryPath) {
    binaryCheck = createCheck(
      false,
      'nam_cpu_trainer_not_found',
      'nam-cpu-trainer Executable',
      'The nam-cpu-trainer executable was not found',
      'NAM-BOT looked on PATH and in standard install locations.',
      'Install nam-cpu-trainer, or set its path in Settings. It can be downloaded from the nam-cpu-trainer GitHub releases.'
    )
  } else {
    const verification = await verifyNamCpuTrainerBinary(binaryPath)
    if (!verification.pathExists) {
      binaryCheck = createCheck(
        false,
        'nam_cpu_trainer_not_found',
        'nam-cpu-trainer Executable',
        `The nam-cpu-trainer executable was not found: ${binaryPath}`,
        verification.errorMessage ?? undefined,
        'Fix the path in Settings or run Auto-detect.'
      )
    } else if (!verification.pathExecutable) {
      binaryCheck = createCheck(
        false,
        'nam_cpu_trainer_not_executable',
        'nam-cpu-trainer Executable',
        'The nam-cpu-trainer executable does not have run permissions',
        binaryPath,
        process.platform === 'win32'
          ? 'Check the file permissions and that it is the nam-cpu-trainer.exe from the release package.'
          : 'Run chmod +x on the binary, or re-install it.'
      )
    } else if (!verification.versionOk) {
      binaryCheck = createCheck(
        false,
        'nam_cpu_trainer_probe_failed',
        'nam-cpu-trainer Executable',
        'The executable was found but did not answer --version',
        verification.errorMessage ?? undefined,
        'Make sure this file is the nam-cpu-trainer program from the release package.'
      )
    } else {
      const gpuNote = verification.gpuCheck.gpuAvailable
        ? ' Vulkan GPU training is available.'
        : verification.gpuCheck.gpuAvailable === false
          ? ' No usable Vulkan GPU was detected; training will use the CPU.'
          : ''
      if (!isSupportedTrainerVersion(verification.version)) {
        binaryCheck = createCheck(
          false,
          'nam_cpu_trainer_version_too_old',
          'nam-cpu-trainer Executable',
          `nam-cpu-trainer ${verification.version} is too old for NAM-BOT`,
          `NAM-BOT needs nam-cpu-trainer ${MINIMUM_NAM_CPU_TRAINER_VERSION} or newer. Found ${verification.version} at ${binaryPath}.`,
          'Use "Download & Install" in Settings to fetch the latest nam-cpu-trainer release automatically, or update your copy from the nam-cpu-trainer GitHub releases.'
        )
      } else {
        binaryCheck = createCheck(
          true,
          'nam_cpu_trainer_ok',
          'nam-cpu-trainer Executable',
          `nam-cpu-trainer ${verification.version ?? ''} is ready.${gpuNote}`,
          binaryPath
        )
      }
    }
  }

  const notRequired = notRequiredCheck(
    'Conda / Python',
    'Not required for the nam-cpu-trainer engine. No Conda environment, Python or PyTorch is used.'
  )

  return {
    checkedAt: new Date().toISOString(),
    condaReachable: binaryCheck,
    environmentReachable: notRequired,
    pythonReachable: notRequired,
    namInstalled: notRequired,
    namFullAvailable: notRequired,
    overallOk: binaryCheck.ok
  }
}

function createAcceleratorSummary(
  status: AcceleratorDiagnosticsSummary['status'],
  issue: AcceleratorDiagnosticsSummary['issue'],
  headline: string,
  detail: string,
  extras?: Partial<Omit<AcceleratorDiagnosticsSummary, 'checkedAt' | 'status' | 'issue' | 'headline' | 'detail'>>
): AcceleratorDiagnosticsSummary {
  return {
    checkedAt: new Date().toISOString(),
    status,
    issue,
    headline,
    detail,
    suggestion: extras?.suggestion,
    pythonVersion: null,
    pythonExecutable: null,
    pythonPlatform: null,
    torchImportOk: null,
    torchVersion: null,
    torchCudaVersion: null,
    hipVersion: null,
    namVersion: null,
    lightningPackage: null,
    lightningVersion: null,
    cudaAvailable: extras?.cudaAvailable ?? null,
    cudaDeviceCount: extras?.cudaDeviceCount ?? null,
    deviceName: extras?.deviceName ?? null,
    mpsAvailable: null,
    namImportOk: null,
    lightningImportOk: null,
    lightningCudaAvailable: null,
    hostNvidiaSmiAvailable: extras?.hostNvidiaSmiAvailable ?? null,
    hostNvidiaGpuName: extras?.hostNvidiaGpuName ?? null,
    hostDriverVersion: extras?.hostDriverVersion ?? null,
    errors: extras?.errors ?? []
  }
}

/** Accelerator diagnostics for nam-cpu-trainer: the binary's own GPU check. */
export async function inspectNamCpuTrainerAcceleratorDiagnostics(settings: AppSettings): Promise<AcceleratorDiagnosticsSummary> {
  const binaryPath = resolveNamCpuTrainerBinaryPath(settings)
  if (!binaryPath) {
    return createAcceleratorSummary(
      'not_checked',
      'nam_cpu_trainer_not_configured',
      'GPU diagnostics unavailable',
      'Set the nam-cpu-trainer executable path in Settings before checking compute devices.',
      { suggestion: 'Open Settings, point the nam-cpu-trainer path at the binary, and try again.' }
    )
  }

  const verification = await verifyNamCpuTrainerBinary(binaryPath)
  if (!verification.versionOk) {
    return createAcceleratorSummary(
      'error',
      'nam_cpu_trainer_probe_failed',
      'GPU diagnostics unavailable',
      `nam-cpu-trainer could not be verified: ${verification.errorMessage ?? 'unknown error'}`,
      { suggestion: 'Fix the executable path in Settings, then re-run Diagnostics.' }
    )
  }

  const gpuCheck = verification.gpuCheck
  const gpuName = gpuCheck.gpuName
  if (gpuCheck.gpuAvailable === true) {
    return createAcceleratorSummary(
      'ready',
      'vulkan_gpu_ready',
      'Vulkan GPU training is available',
      gpuName
        ? `nam-cpu-trainer verified the GPU against the CPU: ${gpuName}.`
        : 'nam-cpu-trainer verified the GPU against the CPU. Training can use Vulkan.',
      { deviceName: gpuName, cudaAvailable: false }
    )
  }

  if (gpuCheck.gpuAvailable === false) {
    return createAcceleratorSummary(
      'cpu_only',
      'vulkan_no_gpu',
      'No usable Vulkan GPU',
      gpuCheck.errorMessage
        ? `nam-cpu-trainer will train on the CPU. ${gpuCheck.errorMessage}`
        : 'nam-cpu-trainer will train on the CPU; no usable Vulkan GPU was found.',
      { suggestion: 'Install or update your GPU driver (Vulkan 1.2 or newer), or keep training on the CPU.' }
    )
  }

  return createAcceleratorSummary(
    'advisory',
    'nam_cpu_trainer_probe_failed',
    'GPU check inconclusive',
    'nam-cpu-trainer did not report a definite GPU result. Training will pick the device automatically.',
    { errors: [gpuCheck.output.slice(0, 2000)] }
  )
}

function createLaunchCheck(
  status: TrainingLaunchCheckResult['status'],
  code: string,
  title: string,
  message: string,
  extras?: Partial<Omit<TrainingLaunchCheckResult, 'status' | 'code' | 'title' | 'message'>>
): TrainingLaunchCheckResult {
  return {
    status,
    code,
    title,
    message,
    detail: extras?.detail,
    suggestion: extras?.suggestion,
    command: extras?.command,
    outputTail: extras?.outputTail
  }
}

function resolveWorkspaceRootForLaunchCheck(settings: AppSettings): string {
  const configured = settings.defaultWorkspaceRoot?.trim()
  return configured && configured.length > 0 ? configured : '<app data>/workspaces'
}

/** Training-launch diagnostics for nam-cpu-trainer: binary, spawn, workspace. */
export async function inspectNamCpuTrainerTrainingLaunchDiagnostics(
  settings: AppSettings,
  options?: { workspaceRootPath?: string }
): Promise<TrainingLaunchDiagnosticsSummary> {
  const checks: TrainingLaunchCheckResult[] = []
  const errors: string[] = []
  let status: TrainingLaunchDiagnosticsStatus = 'ready'
  let issue: TrainingLaunchDiagnosticsIssue = 'ready'
  let headline = 'nam-cpu-trainer is ready to launch training.'
  let detail = 'The executable, the compute check and the workspace all passed.'

  const binaryPath = resolveNamCpuTrainerBinaryPath(settings)
  if (!binaryPath) {
    return {
      checkedAt: new Date().toISOString(),
      status: 'error',
      issue: 'nam_cpu_trainer_not_configured',
      headline: 'Training cannot launch',
      detail: 'The nam-cpu-trainer executable is not configured.',
      suggestion: 'Open Settings and set the nam-cpu-trainer executable path.',
      workspaceRoot: null,
      workspacePath: null,
      appExecutablePath: process.execPath,
      processArch: process.arch,
      nodePtyHelperPath: null,
      nodePtyHelperExists: null,
      nodePtyHelperExecutable: null,
      nodePtyHelperMode: null,
      nodePtyHelperError: null,
      checks: [
        createLaunchCheck('fail', 'nam_cpu_trainer_not_configured', 'Trainer executable', 'No nam-cpu-trainer executable is configured.', {
          suggestion: 'Install nam-cpu-trainer and set its path in Settings.'
        })
      ],
      errors: ['nam-cpu-trainer executable not configured']
    }
  }

  checks.push(createLaunchCheck(
    existsSync(binaryPath) ? 'pass' : 'fail',
    existsSync(binaryPath) ? 'nam_cpu_trainer_binary_exists' : 'nam_cpu_trainer_unreachable',
    'Trainer executable',
    existsSync(binaryPath) ? `Found ${binaryPath}` : `The configured executable does not exist: ${binaryPath}`,
    { detail: binaryPath }
  ))

  const versionResult = await runBinary(binaryPath, ['--version'], VERSION_TIMEOUT_MS)
  const versionOk = versionResult.ok && parseTrainerVersion(versionResult.output) != null
  checks.push(createLaunchCheck(
    versionOk ? 'pass' : 'fail',
    versionOk ? 'nam_cpu_trainer_version_ok' : 'nam_cpu_trainer_probe_failed',
    'Trainer response',
    versionOk
      ? `nam-cpu-trainer answered --version (${parseTrainerVersion(versionResult.output)}).`
      : 'The executable did not answer --version.',
    versionOk ? undefined : { outputTail: versionResult.output.trim().slice(-800) || versionResult.errorMessage || undefined }
  ))

  const workspaceRoot = options?.workspaceRootPath ?? resolveWorkspaceRootForLaunchCheck(settings)
  const workspacePath = join(workspaceRoot, 'launch-diagnostics-probe')
  let workspaceWritable = false
  try {
    const { mkdirSync, writeFileSync, rmSync } = await import('fs')
    mkdirSync(workspaceRoot, { recursive: true })
    writeFileSync(workspacePath, 'ok', 'utf-8')
    workspaceWritable = true
    rmSync(workspacePath, { force: true })
  } catch (error) {
    errors.push(`Workspace probe failed: ${error instanceof Error ? error.message : String(error)}`)
  }
  checks.push(createLaunchCheck(
    workspaceWritable ? 'pass' : 'fail',
    workspaceWritable ? 'workspace_writable' : 'workspace_unwritable',
    'Workspace',
    workspaceWritable ? `Training workspace is writable: ${workspaceRoot}` : `The workspace folder is not writable: ${workspaceRoot}`,
    { detail: workspaceRoot }
  ))

  if (!versionOk || !workspaceWritable) {
    status = 'error'
    issue = !existsSync(binaryPath)
      ? 'nam_cpu_trainer_unreachable'
      : !versionOk
        ? 'nam_cpu_trainer_probe_failed'
        : 'workspace_unwritable'
    headline = 'Training cannot launch'
    detail = 'One or more launch checks failed. See the list below.'
  }

  log.info('nam-cpu-trainer launch diagnostics complete:', { status, issue })
  return {
    checkedAt: new Date().toISOString(),
    status,
    issue,
    headline,
    detail,
    workspaceRoot,
    workspacePath: null,
    appExecutablePath: process.execPath,
    processArch: process.arch,
    nodePtyHelperPath: null,
    nodePtyHelperExists: null,
    nodePtyHelperExecutable: null,
    nodePtyHelperMode: null,
    nodePtyHelperError: 'Not used by the nam-cpu-trainer backend (no PTY is spawned).',
    checks,
    errors
  }
}
