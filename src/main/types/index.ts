import { DEFAULT_PRESET_ID } from '../../shared/training'
import { areDesktopNotificationsAvailable } from '../../shared/notifications'

export type BackendMode = 'conda-name' | 'conda-prefix'

/** Which trainer executes jobs: the native nam-cpu-trainer binary or the Conda/Python NAM environment. */
export type TrainingBackendKind = 'nam-cpu-trainer' | 'conda'

export type NamCpuTrainerComputeDevice = 'auto' | 'gpu' | 'cpu'

export interface AppSettings {
  condaExecutablePath: string | null
  backendMode: BackendMode
  environmentName: string | null
  environmentPrefixPath: string | null
  trainingBackend: TrainingBackendKind
  namCpuTrainerPath: string | null
  namCpuTrainerComputeDevice: NamCpuTrainerComputeDevice
  namCpuTrainerThreads: number | null
  defaultOutputRoot: string | null
  defaultWorkspaceRoot: string | null
  defaultPresetId: string
  autoOpenResultsFolder: boolean
  notificationsEnabled: boolean
  defaultAuthorName: string
  defaultAuthorUrl: string
}

export const defaultSettings: AppSettings = {
  condaExecutablePath: process.platform === 'win32' ? 'conda.exe' : 'conda',
  backendMode: 'conda-name',
  environmentName: 'nam',
  environmentPrefixPath: null,
  trainingBackend: 'conda',
  namCpuTrainerPath: null,
  namCpuTrainerComputeDevice: 'auto',
  namCpuTrainerThreads: null,
  defaultOutputRoot: null,
  defaultWorkspaceRoot: null,
  defaultPresetId: DEFAULT_PRESET_ID,
  autoOpenResultsFolder: false,
  notificationsEnabled: areDesktopNotificationsAvailable(process.platform),
  defaultAuthorName: '',
  defaultAuthorUrl: ''
}

export function isTrainingBackendKind(value: unknown): value is TrainingBackendKind {
  return value === 'nam-cpu-trainer' || value === 'conda'
}

export function isNamCpuTrainerComputeDevice(value: unknown): value is NamCpuTrainerComputeDevice {
  return value === 'auto' || value === 'gpu' || value === 'cpu'
}

export interface BackendCheckResult {
  ok: boolean
  code: string
  title: string
  message: string
  detail?: string
  suggestion?: string
}

export interface BackendValidationSummary {
  settingsKey?: string
  checkedAt: string
  condaReachable: BackendCheckResult
  environmentReachable: BackendCheckResult
  pythonReachable: BackendCheckResult
  namInstalled: BackendCheckResult
  namFullAvailable: BackendCheckResult
  overallOk: boolean
}

export type AcceleratorDiagnosticsStatus =
  | 'ready'
  | 'advisory'
  | 'cpu_only'
  | 'not_visible'
  | 'not_checked'
  | 'error'

export type AcceleratorDiagnosticsIssue =
  | 'not_checked'
  | 'conda_not_configured'
  | 'conda_unreachable'
  | 'environment_not_configured'
  | 'probe_launch_failed'
  | 'probe_payload_missing'
  | 'probe_payload_malformed'
  | 'lightning_security_check_failed'
  | 'lightning_vulnerable'
  | 'torch_missing'
  | 'torch_import_failed'
  | 'nam_missing'
  | 'nam_import_failed'
  | 'lightning_mismatch'
  | 'torch_cpu_only'
  | 'cuda_not_visible'
  | 'cuda_ready'
  | 'mps_ready'
  | 'rocm_ready'
  | 'nam_cpu_trainer_not_configured'
  | 'nam_cpu_trainer_unreachable'
  | 'nam_cpu_trainer_probe_failed'
  | 'vulkan_gpu_ready'
  | 'vulkan_no_gpu'

export interface AcceleratorDiagnosticsSummary {
  checkedAt: string
  status: AcceleratorDiagnosticsStatus
  issue: AcceleratorDiagnosticsIssue
  headline: string
  detail: string
  suggestion?: string
  pythonVersion: string | null
  pythonExecutable: string | null
  pythonPlatform: string | null
  torchImportOk: boolean | null
  torchVersion: string | null
  torchCudaVersion: string | null
  hipVersion: string | null
  namVersion: string | null
  lightningPackage: string | null
  lightningVersion: string | null
  cudaAvailable: boolean | null
  cudaDeviceCount: number | null
  deviceName: string | null
  mpsAvailable: boolean | null
  namImportOk: boolean | null
  lightningImportOk: boolean | null
  lightningCudaAvailable: boolean | null
  hostNvidiaSmiAvailable: boolean | null
  hostNvidiaGpuName: string | null
  hostDriverVersion: string | null
  errors: string[]
}

export type TrainingLaunchDiagnosticsStatus =
  | 'ready'
  | 'advisory'
  | 'not_checked'
  | 'error'

export type TrainingLaunchDiagnosticsIssue =
  | 'ready'
  | 'not_checked'
  | 'conda_not_configured'
  | 'conda_unreachable'
  | 'environment_not_configured'
  | 'lightning_security_check_failed'
  | 'lightning_vulnerable'
  | 'workspace_unwritable'
  | 'pty_launch_failed'
  | 'pty_launch_timeout'
  | 'pty_payload_missing'
  | 'nam_full_pty_failed'
  | 'nam_full_pty_timeout'
  | 'mac_app_on_dmg'
  | 'mac_app_translocated'
  | 'bare_conda_path'
  | 'nam_cpu_trainer_not_configured'
  | 'nam_cpu_trainer_unreachable'
  | 'nam_cpu_trainer_probe_failed'

export type TrainingLaunchCheckStatus = 'pass' | 'warn' | 'fail' | 'skip'

export interface TrainingLaunchCheckResult {
  status: TrainingLaunchCheckStatus
  code: string
  title: string
  message: string
  detail?: string
  suggestion?: string
  command?: string
  outputTail?: string
}

export interface TrainingLaunchDiagnosticsSummary {
  checkedAt: string
  status: TrainingLaunchDiagnosticsStatus
  issue: TrainingLaunchDiagnosticsIssue
  headline: string
  detail: string
  suggestion?: string
  workspaceRoot: string | null
  workspacePath: string | null
  appExecutablePath: string | null
  processArch: string
  nodePtyHelperPath: string | null
  nodePtyHelperExists: boolean | null
  nodePtyHelperExecutable: boolean | null
  nodePtyHelperMode: string | null
  nodePtyHelperError: string | null
  checks: TrainingLaunchCheckResult[]
  errors: string[]
}

export interface CondaDiscoverySummary {
  checkedAt: string
  isOnPath: boolean
  command: string
  resolvedPath: string | null
}

/** Result of "Test / Verify Binary" for the nam-cpu-trainer backend. */
export interface NamCpuTrainerBinaryCheckResult {
  checkedAt: string
  path: string | null
  pathExists: boolean
  pathExecutable: boolean
  versionOk: boolean
  version: string | null
  /** Set when the binary answers --version but is older than NAM-BOT supports. */
  versionWarning?: string | null
  /** Output of `nam-cpu-trainer --version` when it ran. */
  versionOutput: string | null
  gpuCheck: {
    ran: boolean
    ok: boolean | null
    /** True when the Vulkan GPU path was verified against the CPU. */
    gpuAvailable: boolean | null
    gpuName: string | null
    output: string
    errorMessage: string | null
  }
  errorMessage: string | null
}

export interface NamCpuTrainerBinaryDiscoverySummary {
  checkedAt: string
  isOnPath: boolean
  resolvedPath: string | null
  searchedLocations: string[]
}

/** Latest nam-cpu-trainer release info, for the Settings "Download & Install" flow. */
export interface NamCpuTrainerReleaseInfo {
  checkedAt: string
  /** Release version parsed from the tag, e.g. '0.5.0' (null when unknown). */
  version: string | null
  tag: string | null
  releaseUrl: string | null
  publishedAt: string | null
  /** The platform's archive asset, when one exists for this OS/arch. */
  assetName: string | null
  assetUrl: string | null
  assetSizeBytes: number | null
  checkStatus: 'ok' | 'no_asset_for_platform' | 'offline' | 'rate_limited' | 'error'
  errorMessage: string | null
}

/** Progress events for the Settings download flow, sent while a download runs. */
export interface NamCpuTrainerDownloadProgress {
  phase: 'checking' | 'downloading' | 'extracting' | 'verifying' | 'done' | 'error'
  version: string | null
  receivedBytes: number | null
  totalBytes: number | null
  message: string | null
}

/** Final result of "Download & Install" for the nam-cpu-trainer backend. */
export interface NamCpuTrainerSetupResult {
  ok: boolean
  version: string | null
  releaseTag: string | null
  installedPath: string | null
  installDirectory: string | null
  errorMessage: string | null
}

/** One model size's outcome from a nam-cpu-trainer --tune run. */
export interface NamCpuTrainerTunedSize {
  channels: number
  /** 'cpu' | 'gpu' | 'gpu-uniform', as reported by the trainer's "Fastest:" line. */
  fastest: 'cpu' | 'gpu' | 'gpu-uniform'
  /** The raw "Fastest: ..." line for display. */
  detail: string
}

/** Final result of "Tune for this computer" (nam-cpu-trainer --tune). */
export interface NamCpuTrainerTuneResult {
  ranAt: string
  ok: boolean
  /** Exit code of the --tune process (0 = results were saved). */
  exitCode: number | null
  durationMs: number
  /** Fastest device per tuned model size, in the trainer's report order. */
  sizes: NamCpuTrainerTunedSize[]
  /** CPU name line from the report, when parsed. */
  cpu: string | null
  /** GPU name line from the report ('none to use (...)' when there is no GPU). */
  gpu: string | null
  /** Thread count the tuning ran with, when parsed. */
  threads: number | null
  /** Absolute path the trainer saved tuning.json to, when parsed. */
  savedTo: string | null
  /** The full tuning report text, for the expandable details view. */
  reportText: string
  errorMessage: string | null
}

/** Live output line from a running --tune process. */
export interface NamCpuTrainerTuneOutputEvent {
  /** Monotonic line counter for the renderer's log view. */
  index: number
  line: string
}

export interface NamVersionInfo {
  installedVersion: string | null
  latestVersion: string | null
  isUpToDate: boolean | null
  latestReleaseUrl: string | null
  publishedAt: string | null
  checkStatus: 'ok' | 'offline' | 'rate_limited' | 'error'
  errorMessage?: string
  checkedAt?: string
}
