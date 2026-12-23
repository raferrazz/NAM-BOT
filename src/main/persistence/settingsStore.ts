import { app } from 'electron'
import { join } from 'path'
import { existsSync, mkdirSync } from 'fs'
import log from 'electron-log/main'
import {
  AppSettings,
  BackendMode,
  defaultSettings,
  isNamCpuTrainerComputeDevice,
  isTrainingBackendKind,
  TrainingBackendKind,
  NamCpuTrainerComputeDevice
} from '../types'
import { atomicWriteJsonSync, readJsonWithBackupSync } from './atomicFile'
import { discoverNamCpuTrainerBinarySync } from '../backend/namCpuTrainer/binary'

const userDataPath = app.getPath('userData')
const settingsPath = join(userDataPath, 'settings.json')

function normalizeNullableString(value: unknown, fallback: string | null): string | null {
  return typeof value === 'string' ? value : fallback
}

function normalizeBackendMode(value: unknown): BackendMode {
  return value === 'conda-prefix' ? 'conda-prefix' : 'conda-name'
}

function normalizeTrainingBackend(value: unknown): TrainingBackendKind {
  return isTrainingBackendKind(value) ? value : defaultSettings.trainingBackend
}

function normalizeComputeDevice(value: unknown): NamCpuTrainerComputeDevice {
  return isNamCpuTrainerComputeDevice(value) ? value : defaultSettings.namCpuTrainerComputeDevice
}

function normalizeThreadCount(value: unknown): number | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null
  const threads = Math.round(value)
  return threads >= 1 && threads <= 256 ? threads : null
}

function getSetting(input: unknown, key: keyof AppSettings): unknown {
  return typeof input === 'object' && input !== null ? Reflect.get(input, key) : undefined
}

export function normalizeSettings(input: unknown): AppSettings {
  const backendMode = normalizeBackendMode(getSetting(input, 'backendMode'))
  const condaExecutablePath = normalizeNullableString(
    getSetting(input, 'condaExecutablePath'),
    defaultSettings.condaExecutablePath
  ) || defaultSettings.condaExecutablePath
  const environmentName = normalizeNullableString(
    getSetting(input, 'environmentName'),
    defaultSettings.environmentName
  )

  return {
    notificationsEnabled: typeof getSetting(input, 'notificationsEnabled') === 'boolean'
      ? getSetting(input, 'notificationsEnabled') === true
      : defaultSettings.notificationsEnabled,
    condaExecutablePath,
    backendMode,
    environmentName: backendMode === 'conda-name'
      ? environmentName || defaultSettings.environmentName
      : environmentName,
    environmentPrefixPath: normalizeNullableString(
      getSetting(input, 'environmentPrefixPath'),
      defaultSettings.environmentPrefixPath
    ),
    trainingBackend: normalizeTrainingBackend(getSetting(input, 'trainingBackend')),
    namCpuTrainerPath: normalizeNullableString(
      getSetting(input, 'namCpuTrainerPath'),
      defaultSettings.namCpuTrainerPath
    ),
    namCpuTrainerComputeDevice: normalizeComputeDevice(getSetting(input, 'namCpuTrainerComputeDevice')),
    namCpuTrainerThreads: normalizeThreadCount(getSetting(input, 'namCpuTrainerThreads')),
    defaultOutputRoot: normalizeNullableString(
      getSetting(input, 'defaultOutputRoot'),
      defaultSettings.defaultOutputRoot
    ),
    defaultWorkspaceRoot: normalizeNullableString(
      getSetting(input, 'defaultWorkspaceRoot'),
      defaultSettings.defaultWorkspaceRoot
    ),
    defaultPresetId: normalizeNullableString(
      getSetting(input, 'defaultPresetId'),
      defaultSettings.defaultPresetId
    )?.trim() || defaultSettings.defaultPresetId,
    autoOpenResultsFolder: typeof getSetting(input, 'autoOpenResultsFolder') === 'boolean'
      ? getSetting(input, 'autoOpenResultsFolder') === true
      : defaultSettings.autoOpenResultsFolder,
    defaultAuthorName: normalizeNullableString(
      getSetting(input, 'defaultAuthorName'),
      defaultSettings.defaultAuthorName
    ) ?? defaultSettings.defaultAuthorName,
    defaultAuthorUrl: normalizeNullableString(
      getSetting(input, 'defaultAuthorUrl'),
      defaultSettings.defaultAuthorUrl
    ) ?? defaultSettings.defaultAuthorUrl
  }
}

export function loadSettings(): AppSettings {
  try {
    if (existsSync(settingsPath)) {
      const parsed: unknown = readJsonWithBackupSync(settingsPath)
      log.info('Settings loaded from:', settingsPath)
      return normalizeSettings(parsed)
    }
  } catch (error) {
    log.error('Failed to load settings:', error)
    // Fall through to defaults (or the first-run backend default below).
  }
  log.info('Using default settings')
  return applyFirstRunTrainingBackendDefault(normalizeSettings(defaultSettings))
}

/**
 * On first launch, prefer the nam-cpu-trainer backend when its binary is
 * already installed: no Conda environment has to exist for training to work.
 */
export function applyFirstRunTrainingBackendDefault(settings: AppSettings): AppSettings {
  if (settings.trainingBackend !== 'conda' || settings.namCpuTrainerPath) {
    return settings
  }
  const discovered = discoverNamCpuTrainerBinarySync()
  if (!discovered) {
    return settings
  }
  log.info('nam-cpu-trainer found on first run; defaulting the training engine to it:', discovered)
  return {
    ...settings,
    trainingBackend: 'nam-cpu-trainer',
    namCpuTrainerPath: discovered
  }
}

export function saveSettings(settings: AppSettings): AppSettings {
  try {
    const normalizedSettings = normalizeSettings(settings)
    const dir = userDataPath
    if (!existsSync(dir)) {
      mkdirSync(dir, { recursive: true })
    }
    atomicWriteJsonSync(settingsPath, normalizedSettings)
    log.info('Settings saved to:', settingsPath)
    return normalizedSettings
  } catch (error) {
    log.error('Failed to save settings:', error)
    throw error
  }
}
