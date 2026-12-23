import { ipcMain, BrowserWindow } from 'electron'
import log from 'electron-log/main'
import { loadSettings, saveSettings } from '../persistence/settingsStore'
import { loadSavedDiagnostics, saveDiagnosticResult, type SavedDiagnostics } from '../persistence/diagnosticsStore'
import {
  detectCondaOnPath,
  getNamVersionInfo,
  inspectAcceleratorDiagnostics,
  inspectTrainingLaunchDiagnostics,
  validateBackend
} from '../backend/adapter'
import {
  discoverNamCpuTrainerBinary,
  getNamCpuTrainerVersion,
  resolveNamCpuTrainerBinaryPath,
  verifyNamCpuTrainerBinary
} from '../backend/namCpuTrainer/binary'
import {
  downloadNamCpuTrainerBackend,
  fetchLatestNamCpuTrainerRelease
} from '../backend/namCpuTrainer/backendSetup'
import { runNamCpuTrainerTune } from '../backend/namCpuTrainer/tune'
import { AppSettings, BackendValidationSummary, NamCpuTrainerBinaryCheckResult, NamCpuTrainerReleaseInfo, NamCpuTrainerSetupResult, NamCpuTrainerTuneResult, NamVersionInfo } from '../types'
import { getQueueManager } from '../jobs/queueManager'
import { buildBackendSettingsKey } from '../../shared/backend-settings'
import { showOpenDialogFor } from './dialogs'

let cachedSettings: AppSettings | null = null
// Settings and Diagnostics can ask at the same moment; share one run per backend target.
const validationsInFlight = new Map<string, Promise<BackendValidationSummary>>()
// Only one backend download can run at a time; extra clicks reuse the same promise.
let backendDownloadInFlight: Promise<NamCpuTrainerSetupResult> | null = null
// Only one --tune run at a time; extra clicks reuse the same promise.
let tuneRunInFlight: Promise<NamCpuTrainerTuneResult> | null = null

export function getCurrentSettings(): AppSettings {
  cachedSettings ??= loadSettings()
  return cachedSettings
}

function validateAndBroadcast(): Promise<BackendValidationSummary> {
  const settings: AppSettings = cachedSettings || loadSettings()
  cachedSettings = settings
  const settingsKey = buildBackendSettingsKey(settings)
  const inFlight = validationsInFlight.get(settingsKey)
  if (inFlight) {
    return inFlight
  }

  const validation = (async (): Promise<BackendValidationSummary> => {
    const result = { ...await validateBackend(settings), settingsKey }
    saveDiagnosticResult(settings, getCurrentSettings(), 'validation', result)
    if (cachedSettings && buildBackendSettingsKey(cachedSettings) === settingsKey) {
      BrowserWindow.getAllWindows().forEach((win) => {
        win.webContents.send('backend:validationUpdated', result)
      })
    }
    return result
  })().finally(() => {
    validationsInFlight.delete(settingsKey)
  })
  validationsInFlight.set(settingsKey, validation)
  return validation
}

export function setupIpcHandlers(): void {
  log.info('Setting up IPC handlers')

  // Settings handlers
  ipcMain.handle('settings:get', async () => {
    try {
      if (!cachedSettings) {
        cachedSettings = loadSettings()
      }
      return cachedSettings
    } catch (error) {
      log.error('Failed to get settings:', error)
      throw error
    }
  })

  ipcMain.handle('settings:save', async (_event, settings: AppSettings) => {
    try {
      const normalizedSettings = saveSettings(settings)
      cachedSettings = normalizedSettings
      // Keep queue runner in sync with latest settings without requiring restart.
      getQueueManager().setSettings(normalizedSettings)
      log.info('Settings saved')
      return normalizedSettings
    } catch (error) {
      log.error('Failed to save settings:', error)
      throw error
    }
  })

  ipcMain.handle('settings:validate', async () => {
    try {
      return await validateAndBroadcast()
    } catch (error) {
      log.error('Failed to validate backend:', error)
      throw error
    }
  })

  ipcMain.handle('settings:detectConda', async () => {
    try {
      return await detectCondaOnPath()
    } catch (error) {
      log.error('Failed to detect Conda on PATH:', error)
      throw error
    }
  })

  ipcMain.handle('settings:getSavedDiagnostics', (): SavedDiagnostics => {
    return loadSavedDiagnostics(getCurrentSettings())
  })

  ipcMain.handle('settings:getAcceleratorDiagnostics', async () => {
    try {
      const settings: AppSettings = cachedSettings || loadSettings()
      cachedSettings = settings
      const result = await inspectAcceleratorDiagnostics(settings)
      saveDiagnosticResult(settings, getCurrentSettings(), 'acceleratorDiagnostics', result)
      return result
    } catch (error) {
      log.error('Failed to inspect accelerator diagnostics:', error)
      throw error
    }
  })

  ipcMain.handle('settings:getTrainingLaunchDiagnostics', async () => {
    try {
      const settings: AppSettings = cachedSettings || loadSettings()
      cachedSettings = settings
      const result = await inspectTrainingLaunchDiagnostics(settings)
      saveDiagnosticResult(settings, getCurrentSettings(), 'trainingLaunchDiagnostics', result)
      return result
    } catch (error) {
      log.error('Failed to inspect training launch diagnostics:', error)
      throw error
    }
  })

  ipcMain.handle('settings:getNamVersionInfo', async (): Promise<NamVersionInfo> => {
    const settings: AppSettings = cachedSettings || loadSettings()
    cachedSettings = settings
    try {
      const result = await getNamVersionInfo(settings)
      getQueueManager().setKnownNamVersion(settings, result.installedVersion)
      saveDiagnosticResult(settings, getCurrentSettings(), 'namVersionInfo', result)
      return result
    } catch (error) {
      log.error('Failed to get NAM version info:', error)
      getQueueManager().setKnownNamVersion(settings, null)
      return {
        installedVersion: null,
        latestVersion: null,
        isUpToDate: null,
        latestReleaseUrl: null,
        publishedAt: null,
        checkStatus: 'error',
        errorMessage: error instanceof Error ? error.message : 'Unknown error'
      }
    }
  })

  ipcMain.handle('settings:chooseCondaPath', async (event) => {
    const result = await showOpenDialogFor(event, {
      title: 'Select Conda Executable',
      properties: ['openFile'],
      filters: process.platform === 'win32'
        ? [{ name: 'Executable', extensions: ['exe', 'bat', 'cmd'] }, { name: 'All Files', extensions: ['*'] }]
        : [{ name: 'All Files', extensions: ['*'] }]
    })

    if (result.canceled || result.filePaths.length === 0) {
      return null
    }

    return result.filePaths[0]
  })

  ipcMain.handle('settings:discoverNamCpuTrainer', async () => {
    try {
      return discoverNamCpuTrainerBinary()
    } catch (error) {
      log.error('Failed to discover nam-cpu-trainer:', error)
      throw error
    }
  })

  ipcMain.handle('settings:verifyNamCpuTrainer', async (_event, binaryPath: string | null): Promise<NamCpuTrainerBinaryCheckResult> => {
    try {
      const settings: AppSettings = cachedSettings || loadSettings()
      cachedSettings = settings
      return await verifyNamCpuTrainerBinary(binaryPath ?? resolveNamCpuTrainerBinaryPath(settings))
    } catch (error) {
      log.error('Failed to verify nam-cpu-trainer:', error)
      return {
        checkedAt: new Date().toISOString(),
        path: binaryPath ?? null,
        pathExists: false,
        pathExecutable: false,
        versionOk: false,
        version: null,
        versionOutput: null,
        gpuCheck: { ran: false, ok: null, gpuAvailable: null, gpuName: null, output: '', errorMessage: null },
        errorMessage: error instanceof Error ? error.message : 'The verification failed.'
      }
    }
  })

  ipcMain.handle('settings:getNamCpuTrainerVersion', async (): Promise<{ checkedAt: string, path: string | null, version: string | null }> => {
    try {
      const settings: AppSettings = cachedSettings || loadSettings()
      cachedSettings = settings
      const binaryPath = resolveNamCpuTrainerBinaryPath(settings)
      return {
        checkedAt: new Date().toISOString(),
        path: binaryPath,
        version: binaryPath ? await getNamCpuTrainerVersion(binaryPath) : null
      }
    } catch (error) {
      log.error('Failed to read the nam-cpu-trainer version:', error)
      return { checkedAt: new Date().toISOString(), path: null, version: null }
    }
  })

  ipcMain.handle('settings:getNamCpuTrainerReleaseInfo', async (): Promise<NamCpuTrainerReleaseInfo> => {
    try {
      return await fetchLatestNamCpuTrainerRelease()
    } catch (error) {
      log.error('Failed to look up the latest nam-cpu-trainer release:', error)
      return {
        checkedAt: new Date().toISOString(),
        version: null,
        tag: null,
        releaseUrl: null,
        publishedAt: null,
        assetName: null,
        assetUrl: null,
        assetSizeBytes: null,
        checkStatus: 'error',
        errorMessage: error instanceof Error ? error.message : 'The release check failed.'
      }
    }
  })

  ipcMain.handle('settings:downloadNamCpuTrainer', async (): Promise<NamCpuTrainerSetupResult> => {
    if (backendDownloadInFlight) {
      return backendDownloadInFlight
    }
    const broadcast = (progress: { phase: string; version: string | null; receivedBytes: number | null; totalBytes: number | null; message: string | null }): void => {
      BrowserWindow.getAllWindows().forEach((win) => {
        win.webContents.send('settings:namCpuTrainerDownloadProgress', progress)
      })
    }
    backendDownloadInFlight = (async (): Promise<NamCpuTrainerSetupResult> => {
      try {
        const result = await downloadNamCpuTrainerBackend(broadcast)
        if (result.ok && result.installedPath) {
          // Point the backend path at the fresh install, so the user needs no
          // further clicks; the Settings UI mirrors this on its side too.
          const settings: AppSettings = cachedSettings || loadSettings()
          cachedSettings = settings
          const updated = { ...settings, namCpuTrainerPath: result.installedPath }
          const normalized = saveSettings(updated)
          cachedSettings = normalized
          getQueueManager().setSettings(normalized)
          BrowserWindow.getAllWindows().forEach((win) => {
            win.webContents.send('settings:namCpuTrainerInstalled', { path: result.installedPath, version: result.version })
          })
        }
        return result
      } catch (error) {
        log.error('nam-cpu-trainer download failed:', error)
        return {
          ok: false,
          version: null,
          releaseTag: null,
          installedPath: null,
          installDirectory: null,
          errorMessage: error instanceof Error ? error.message : 'The download failed.'
        }
      } finally {
        backendDownloadInFlight = null
      }
    })()
    return backendDownloadInFlight
  })

  ipcMain.handle('settings:runNamCpuTrainerTune', async (): Promise<NamCpuTrainerTuneResult> => {
    if (tuneRunInFlight) {
      return tuneRunInFlight
    }
    // Tuning times the CPU (and GPU); a training run in parallel would make
    // every measurement useless, so it waits for an idle queue.
    if (getQueueManager().isQueueProcessing()) {
      return {
        ranAt: new Date().toISOString(),
        ok: false,
        exitCode: null,
        durationMs: 0,
        sizes: [],
        cpu: null,
        gpu: null,
        threads: null,
        savedTo: null,
        reportText: '',
        errorMessage: 'A training job is running right now. Wait for it to finish before tuning, so the timings are measured on an idle computer.'
      }
    }
    let lineIndex = 0
    tuneRunInFlight = (async (): Promise<NamCpuTrainerTuneResult> => {
      const settings: AppSettings = cachedSettings || loadSettings()
      cachedSettings = settings
      return runNamCpuTrainerTune(
        settings,
        { threads: settings.namCpuTrainerThreads ?? null },
        {
          onOutputLine: (line) => {
            lineIndex += 1
            BrowserWindow.getAllWindows().forEach((win) => {
              win.webContents.send('settings:namCpuTrainerTuneOutput', { index: lineIndex, line })
            })
          }
        }
      )
    })().finally(() => {
      tuneRunInFlight = null
    })
    return tuneRunInFlight
  })

  ipcMain.handle('settings:chooseNamCpuTrainerPath', async (event) => {
    const result = await showOpenDialogFor(event, {
      title: 'Select nam-cpu-trainer Executable',
      properties: ['openFile'],
      filters: process.platform === 'win32'
        ? [{ name: 'Executable', extensions: ['exe'] }, { name: 'All Files', extensions: ['*'] }]
        : [{ name: 'All Files', extensions: ['*'] }]
    })

    if (result.canceled || result.filePaths.length === 0) {
      return null
    }

    return result.filePaths[0]
  })

  ipcMain.handle('settings:chooseDirectory', async (event) => {
    const result = await showOpenDialogFor(event, {
      title: 'Select Directory',
      properties: ['openDirectory', 'createDirectory']
    })
    
    if (result.canceled || result.filePaths.length === 0) {
      return null
    }
    
    return result.filePaths[0]
  })

  log.info('IPC handlers registered')
}
