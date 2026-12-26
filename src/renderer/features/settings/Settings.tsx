import { useState, useEffect, useRef } from 'react'
import { useLocation } from 'react-router-dom'
import { areDesktopNotificationsAvailable, MACOS_NOTIFICATIONS_UNAVAILABLE } from '../../../shared/notifications'
import { compareVersionStrings } from '../../../shared/version'
import { useAppStore, AppSettings, NamCpuTrainerBinaryCheckResult, NamCpuTrainerDownloadProgress, NamCpuTrainerInstalledVersion, NamCpuTrainerReleaseInfo, NamCpuTrainerSetupResult, NamCpuTrainerTuneResult, NamCpuTrainerTuneOutputEvent } from '../../state/store'
import { formatPresetArchitectureTag } from '../../state/types'
import WorkspaceToolbar from '../../components/WorkspaceToolbar'
import PropertySheet, { PropertySection } from '../../components/PropertySheet'
import WorkingIndicator from '../../components/WorkingIndicator'
import { DraftTextInput } from '../../components/DraftInput'
import ColabSettingsSection from '../colab/ColabSettingsSection'

const SETTINGS_SECTIONS = [
  { id: 'settings-backend', label: 'Backend' },
  { id: 'settings-colab', label: 'Google Colab' },
  { id: 'settings-folders', label: 'Folders' },
  { id: 'settings-author', label: 'Author' },
  { id: 'settings-application', label: 'Application' }
]

export default function Settings() {
  const location = useLocation()
  const settings = useAppStore((state) => state.settings)
  const presets = useAppStore((state) => state.presets)
  const presetsLoadError = useAppStore((state) => state.presetsLoadError)
  const validation = useAppStore((state) => state.validation)
  const condaDiscovery = useAppStore((state) => state.condaDiscovery)
  const isSettingsSaving = useAppStore((state) => state.isSettingsSaving)
  const isBackendValidationLoading = useAppStore((state) => state.isBackendValidationLoading)
  const settingsSaveError = useAppStore((state) => state.settingsSaveError)
  const settingsLoadError = useAppStore((state) => state.settingsLoadError)
  const validationError = useAppStore((state) => state.validationError)
  const loadSettings = useAppStore((state) => state.loadSettings)
  const loadPresets = useAppStore((state) => state.loadPresets)
  const saveSettings = useAppStore((state) => state.saveSettings)
  const validateBackend = useAppStore((state) => state.validateBackend)
  const detectConda = useAppStore((state) => state.detectConda)
  const [localSettings, setLocalSettings] = useState<AppSettings | null>(null)
  const [useCustomCondaPath, setUseCustomCondaPath] = useState(false)
  const [browseError, setBrowseError] = useState<string | null>(null)
  const [namCpuTrainerVerification, setNamCpuTrainerVerification] = useState<NamCpuTrainerBinaryCheckResult | null>(null)
  const [isVerifyingNamCpuTrainer, setIsVerifyingNamCpuTrainer] = useState(false)
  const [namCpuTrainerDiscoveryError, setNamCpuTrainerDiscoveryError] = useState<string | null>(null)
  const [namCpuTrainerReleaseInfo, setNamCpuTrainerReleaseInfo] = useState<NamCpuTrainerReleaseInfo | null>(null)
  const [namCpuTrainerInstalled, setNamCpuTrainerInstalled] = useState<NamCpuTrainerInstalledVersion | null>(null)
  const [namCpuTrainerDownloadProgress, setNamCpuTrainerDownloadProgress] = useState<NamCpuTrainerDownloadProgress | null>(null)
  const [isDownloadingNamCpuTrainer, setIsDownloadingNamCpuTrainer] = useState(false)
  const [namCpuTrainerDownloadError, setNamCpuTrainerDownloadError] = useState<string | null>(null)
  const [isTuningNamCpuTrainer, setIsTuningNamCpuTrainer] = useState(false)
  const [namCpuTrainerTuneResult, setNamCpuTrainerTuneResult] = useState<NamCpuTrainerTuneResult | null>(null)
  const [namCpuTrainerTuneLines, setNamCpuTrainerTuneLines] = useState<string[]>([])
  const saveTimerRef = useRef<number | null>(null)
  const latestSettingsRef = useRef<AppSettings | null>(null)
  const persistedSettingsRef = useRef<AppSettings | null>(null)

  useEffect(() => {
    void loadSettings()
    void loadPresets()
    void detectConda()
  }, [detectConda, loadSettings, loadPresets])

  useEffect(() => {
    if (settings && !localSettings) {
      setLocalSettings(settings)
      setUseCustomCondaPath(
        Boolean(settings.condaExecutablePath && (settings.condaExecutablePath.includes('\\') || settings.condaExecutablePath.includes('/')))
      )
    }
  }, [settings, localSettings])

  useEffect(() => {
    latestSettingsRef.current = localSettings
    persistedSettingsRef.current = settings
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current)
      saveTimerRef.current = null
    }
    if (!localSettings || !settings || JSON.stringify(localSettings) === JSON.stringify(settings)) {
      return
    }

    const settingsSnapshot = localSettings
    saveTimerRef.current = window.setTimeout(() => {
      saveTimerRef.current = null
      void saveSettings(settingsSnapshot).then((saved) => {
        setLocalSettings((current) => current === settingsSnapshot ? saved : current)
      }).catch(() => undefined)
    }, 500)
  }, [localSettings, settings, saveSettings])

  useEffect(() => () => {
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current)
    }
    const latestSettings = latestSettingsRef.current
    const persistedSettings = persistedSettingsRef.current
    if (latestSettings && JSON.stringify(latestSettings) !== JSON.stringify(persistedSettings)) {
      void saveSettings(latestSettings).catch(() => undefined)
    }
  }, [saveSettings])

  const handleSave = async (): Promise<boolean> => {
    if (!localSettings) {
      return false
    }
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current)
      saveTimerRef.current = null
    }
    try {
      const snapshot = localSettings
      const saved = await saveSettings(snapshot)
      setLocalSettings((current) => current === snapshot ? saved : current)
      return true
    } catch {
      return false
    }
  }

  const handleValidate = async (): Promise<void> => {
    if (localSettings && JSON.stringify(localSettings) !== JSON.stringify(settings)) {
      const saved = await handleSave()
      if (!saved) {
        return
      }
    }
    await validateBackend()
  }

  const chooseCondaPath = async () => {
    try {
      setBrowseError(null)
      const path = await window.namBot.settings.chooseCondaPath()
      if (path) setLocalSettings((current) => current ? { ...current, condaExecutablePath: path } : current)
    } catch (error) {
      setBrowseError(String(error))
    }
  }

  const chooseNamCpuTrainerPath = async () => {
    try {
      setBrowseError(null)
      const path = await window.namBot.settings.chooseNamCpuTrainerPath()
      if (path) {
        setNamCpuTrainerVerification(null)
        setLocalSettings((current) => current ? { ...current, namCpuTrainerPath: path } : current)
      }
    } catch (error) {
      setBrowseError(String(error))
    }
  }

  const autoDetectNamCpuTrainer = async () => {
    try {
      setNamCpuTrainerDiscoveryError(null)
      const discovery = await window.namBot.settings.discoverNamCpuTrainer() as { resolvedPath: string | null }
      if (discovery.resolvedPath) {
        setNamCpuTrainerVerification(null)
        setLocalSettings((current) => current ? { ...current, namCpuTrainerPath: discovery.resolvedPath } : current)
      } else {
        setNamCpuTrainerDiscoveryError(
          'nam-cpu-trainer was not found on PATH or in standard install locations. Browse for it, or install it from its GitHub releases.'
        )
      }
    } catch (error) {
      setNamCpuTrainerDiscoveryError(String(error))
    }
  }

  const verifyNamCpuTrainer = async (pathOverride?: string): Promise<void> => {
    if (!localSettings) return
    try {
      setIsVerifyingNamCpuTrainer(true)
      setNamCpuTrainerDiscoveryError(null)
      const result = await window.namBot.settings.verifyNamCpuTrainer(pathOverride ?? localSettings.namCpuTrainerPath) as NamCpuTrainerBinaryCheckResult
      setNamCpuTrainerVerification(result)
    } catch (error) {
      setNamCpuTrainerDiscoveryError(String(error))
    } finally {
      setIsVerifyingNamCpuTrainer(false)
    }
  }

  useEffect(() => {
    if (localSettings?.trainingBackend !== 'nam-cpu-trainer' || namCpuTrainerReleaseInfo) {
      return
    }
    let canceled = false
    window.namBot.settings.getNamCpuTrainerReleaseInfo()
      .then((info) => {
        if (!canceled) {
          setNamCpuTrainerReleaseInfo(info as NamCpuTrainerReleaseInfo)
        }
      })
      .catch(() => undefined)
    return () => {
      canceled = true
    }
  }, [localSettings?.trainingBackend, namCpuTrainerReleaseInfo])

  useEffect(() => {
    if (localSettings?.trainingBackend !== 'nam-cpu-trainer') {
      return
    }
    let canceled = false
    // A cheap --version read (no GPU check) so the installed trainer version
    // and any update hint stay current as the path changes or after installs.
    window.namBot.settings.getNamCpuTrainerVersion()
      .then((info) => {
        if (!canceled) {
          setNamCpuTrainerInstalled(info as NamCpuTrainerInstalledVersion)
        }
      })
      .catch(() => undefined)
    return () => {
      canceled = true
    }
  }, [localSettings?.trainingBackend, localSettings?.namCpuTrainerPath, isDownloadingNamCpuTrainer])

  useEffect(() => {
    const unsubscribe = window.namBot.events.onNamCpuTrainerDownloadProgress((progress) => {
      setNamCpuTrainerDownloadProgress(progress as NamCpuTrainerDownloadProgress)
    })
    return unsubscribe
  }, [])

  useEffect(() => {
    const unsubscribe = window.namBot.events.onNamCpuTrainerTuneOutput((event) => {
      const line = (event as NamCpuTrainerTuneOutputEvent).line
      if (typeof line === 'string') {
        setNamCpuTrainerTuneLines((current) => [...current.slice(-60), line])
      }
    })
    return unsubscribe
  }, [])

  const runTune = async (): Promise<void> => {
    if (isTuningNamCpuTrainer) {
      return
    }
    setIsTuningNamCpuTrainer(true)
    setNamCpuTrainerTuneResult(null)
    setNamCpuTrainerTuneLines([])
    try {
      const result = await window.namBot.settings.runNamCpuTrainerTune() as NamCpuTrainerTuneResult
      setNamCpuTrainerTuneResult(result)
    } catch (error) {
      setNamCpuTrainerTuneResult({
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
        errorMessage: error instanceof Error ? error.message : String(error)
      })
    } finally {
      setIsTuningNamCpuTrainer(false)
    }
  }

  const downloadNamCpuTrainer = async (): Promise<void> => {
    if (isDownloadingNamCpuTrainer) {
      return
    }
    setIsDownloadingNamCpuTrainer(true)
    setNamCpuTrainerDownloadError(null)
    setNamCpuTrainerDownloadProgress({ phase: 'checking', version: null, receivedBytes: null, totalBytes: null, message: 'Checking the latest nam-cpu-trainer release...' })
    try {
      const result = await window.namBot.settings.downloadNamCpuTrainer() as NamCpuTrainerSetupResult
      if (result.ok && result.installedPath) {
        setNamCpuTrainerVerification(null)
        setLocalSettings((current) => current ? { ...current, namCpuTrainerPath: result.installedPath } : current)
        void verifyNamCpuTrainer(result.installedPath)
        window.namBot.settings.getNamCpuTrainerReleaseInfo()
          .then((info) => setNamCpuTrainerReleaseInfo(info as NamCpuTrainerReleaseInfo))
          .catch(() => undefined)
      } else {
        setNamCpuTrainerDownloadError(result.errorMessage ?? 'The download failed.')
        setNamCpuTrainerDownloadProgress(null)
      }
    } catch (error) {
      setNamCpuTrainerDownloadError(String(error))
      setNamCpuTrainerDownloadProgress(null)
    } finally {
      setIsDownloadingNamCpuTrainer(false)
    }
  }

  const chooseDirectory = async (field: 'defaultOutputRoot' | 'defaultWorkspaceRoot') => {
    try {
      setBrowseError(null)
      const path = await window.namBot.settings.chooseDirectory()
      if (path) setLocalSettings((current) => current ? { ...current, [field]: path } : current)
    } catch (error) {
      setBrowseError(String(error))
    }
  }

  if (!localSettings) {
    return (
      <div className="layout-main">
        <WorkspaceToolbar title="Settings">{null}</WorkspaceToolbar>
        <div className="panel">
          {settingsLoadError ? <p role="alert">Could not load settings: {settingsLoadError} <button className="btn btn-secondary" onClick={() => void loadSettings()}>Retry</button></p>
            : <p style={{ color: 'var(--text-steel)' }}>Loading<WorkingIndicator /></p>}
        </div>
      </div>
    )
  }

  const usingPathConda: boolean = Boolean(condaDiscovery?.isOnPath && !useCustomCondaPath)
  const displayedCondaPath: string = usingPathConda
    ? (condaDiscovery?.resolvedPath || localSettings.condaExecutablePath || (window.namBot.platform === 'win32' ? 'conda.exe' : 'conda'))
    : (localSettings.condaExecutablePath || '')
  const hasUnsavedChanges = JSON.stringify(localSettings) !== JSON.stringify(settings)
  const isBackendBusy = isSettingsSaving || isBackendValidationLoading
  const visiblePresets = presets.filter((preset) => preset.visible)
  const defaultPresetUnavailable = !visiblePresets.some((preset) => preset.id === localSettings.defaultPresetId)
  const notificationsAvailable = areDesktopNotificationsAvailable(window.namBot.platform)
  const notificationsHint = notificationsAvailable ? 'Show desktop notifications for training results.' : MACOS_NOTIFICATIONS_UNAVAILABLE

  return (
    <PropertySheet sections={SETTINGS_SECTIONS} navigationLabel="Settings sections" className="settings-workspace"
      destination={location.search === '?section=colab' ? { section: 'settings-colab', key: location.key } : undefined}>
      <WorkspaceToolbar title="Settings">
        <span className={`settings-save-status${settingsSaveError ? ' is-error' : ''}`} role="status">
          {settingsSaveError ? `Save failed: ${settingsSaveError}` : isSettingsSaving ? 'Saving...' : hasUnsavedChanges ? 'Unsaved changes' : 'Saved'}
        </span>
      </WorkspaceToolbar>
      <div className="panel editor-sheet">
        {browseError && <p role="alert" className="operation-error">Could not open the picker: {browseError}</p>}
        <PropertySection id="settings-backend" title="Backend">
          <div className="property-row">
            <label className="form-label" htmlFor="settings-training-engine">Training Engine</label>
            <div className="property-control">
              <select
                title="Choose which trainer runs jobs: the native nam-cpu-trainer binary (CPU SIMD or Vulkan GPU, no Python needed), or the Conda/Python NAM environment."
                id="settings-training-engine"
                className="form-select"
                value={localSettings.trainingBackend ?? 'conda'}
                onChange={(e) => {
                  const trainingBackend = e.target.value
                  if (trainingBackend === 'nam-cpu-trainer' || trainingBackend === 'conda') {
                    setNamCpuTrainerVerification(null)
                    setLocalSettings({ ...localSettings, trainingBackend })
                  }
                }}
              >
                <option value="nam-cpu-trainer">nam-cpu-trainer (native CPU / Vulkan GPU)</option>
                <option value="conda">Conda / Python NAM</option>
              </select>
              <p className="property-hint">
                nam-cpu-trainer trains without Conda, Python or PyTorch. Conda / Python NAM uses the classic neural-amp-modeler environment.
              </p>
            </div>
          </div>

          {localSettings.trainingBackend === 'nam-cpu-trainer' && (
            <>
              <div className="property-row">
                <label className="form-label" htmlFor="settings-nam-cpu-trainer-path">nam-cpu-trainer Executable Path</label>
                <div className="property-control">
                  <div className="property-input-action">
                    <DraftTextInput
                      title="Path to the nam-cpu-trainer executable used to train without Conda or Python."
                      id="settings-nam-cpu-trainer-path"
                      className="form-input"
                      value={localSettings.namCpuTrainerPath || ''}
                      onValueChange={(text) => {
                        setNamCpuTrainerVerification(null)
                        setLocalSettings({ ...localSettings, namCpuTrainerPath: text || null })
                      }}
                      placeholder={window.namBot.platform === 'win32' ? 'C:\\Users\\...\\nam-cpu-trainer\\nam-cpu-trainer.exe' : '/usr/local/bin/nam-cpu-trainer'}
                    />
                    <button className="btn btn-secondary" onClick={() => void autoDetectNamCpuTrainer()}>
                      Auto-detect
                    </button>
                    <button className="btn btn-secondary" onClick={chooseNamCpuTrainerPath}>
                      Browse
                    </button>
                    <button
                      className="btn btn-primary"
                      title="Download the latest official nam-cpu-trainer release for this system from GitHub, unpack it and point NAM-BOT at it. nam-cpu-trainer is GPL-3.0-licensed software by Mike Oliphant."
                      onClick={() => void downloadNamCpuTrainer()}
                      disabled={isDownloadingNamCpuTrainer}
                    >
                      {isDownloadingNamCpuTrainer ? 'Downloading' : 'Download & Install'}
                      <WorkingIndicator active={isDownloadingNamCpuTrainer} />
                    </button>
                  </div>
                  {isDownloadingNamCpuTrainer && namCpuTrainerDownloadProgress && (
                    <div className="ui-text-body" role="status" style={{ marginTop: '8px' }}>
                      <p>
                        {namCpuTrainerDownloadProgress.message ?? 'Working...'}
                        {namCpuTrainerDownloadProgress.phase === 'downloading'
                          && namCpuTrainerDownloadProgress.receivedBytes != null
                          && namCpuTrainerDownloadProgress.totalBytes != null
                          && namCpuTrainerDownloadProgress.totalBytes > 0
                          ? ` (${Math.round((namCpuTrainerDownloadProgress.receivedBytes / namCpuTrainerDownloadProgress.totalBytes) * 100)}%)`
                          : ''}
                      </p>
                    </div>
                  )}
                  {namCpuTrainerDownloadError && <p role="alert" className="operation-error">{namCpuTrainerDownloadError}</p>}
                  {namCpuTrainerDiscoveryError && <p role="alert" className="operation-error">{namCpuTrainerDiscoveryError}</p>}
                  <p className="property-hint">
                    Leave empty to use the nam-cpu-trainer found on PATH, or click Download &amp; Install to fetch the latest
                    official release from GitHub automatically (nam-cpu-trainer is GPL-3.0 software by Mike Oliphant).
                    {namCpuTrainerInstalled?.version
                      ? ` Installed: v${namCpuTrainerInstalled.version}.`
                      : ''}
                    {namCpuTrainerReleaseInfo?.checkStatus === 'ok' && namCpuTrainerReleaseInfo.version
                      ? ` Latest release: v${namCpuTrainerReleaseInfo.version}${namCpuTrainerReleaseInfo.assetSizeBytes != null ? ` (${Math.round(namCpuTrainerReleaseInfo.assetSizeBytes / (1024 * 1024))} MiB download)` : ''}.`
                      : ''}
                  </p>
                  {namCpuTrainerInstalled?.version && namCpuTrainerReleaseInfo?.checkStatus === 'ok' && namCpuTrainerReleaseInfo.version
                    && compareVersionStrings(namCpuTrainerInstalled.version, namCpuTrainerReleaseInfo.version) < 0 && (
                    <p className="property-hint" role="status" style={{ color: 'var(--neon-gold)' }}>
                      nam-cpu-trainer v{namCpuTrainerReleaseInfo.version} is available. Press Download &amp; Install to update,
                      then run "Tune for this computer" once so Auto device mode uses fresh measurements.
                    </p>
                  )}
                </div>
              </div>

              <div className="property-row">
                <label className="form-label" htmlFor="settings-nam-cpu-trainer-device">Compute Device</label>
                <div className="property-control">
                  <select
                    title="Where nam-cpu-trainer trains: automatically pick the GPU when usable, force the Vulkan GPU, or stay on the CPU."
                    id="settings-nam-cpu-trainer-device"
                    className="form-select"
                    value={localSettings.namCpuTrainerComputeDevice ?? 'auto'}
                    onChange={(e) => {
                      const device = e.target.value
                      if (device === 'auto' || device === 'gpu' || device === 'cpu') {
                        setLocalSettings({ ...localSettings, namCpuTrainerComputeDevice: device })
                      }
                    }}
                  >
                    <option value="auto">Auto (GPU when usable)</option>
                    <option value="gpu">Vulkan GPU</option>
                    <option value="cpu">CPU</option>
                  </select>
                  <p className="property-hint">
                    "Auto" uses nam-cpu-trainer's saved tuning results to pick the fastest device per model size.
                    Run "Tune for this computer" below after installing or updating the trainer (requires v0.5.0+).
                  </p>
                </div>
              </div>

              <div className="property-row">
                <label className="form-label" htmlFor="settings-nam-cpu-trainer-threads">CPU Threads</label>
                <div className="property-control">
                  <DraftTextInput
                    title="Number of CPU threads nam-cpu-trainer uses. Empty uses all physical cores."
                    id="settings-nam-cpu-trainer-threads"
                    className="form-input"
                    inputMode="numeric"
                    value={localSettings.namCpuTrainerThreads == null ? '' : String(localSettings.namCpuTrainerThreads)}
                    onValueChange={(text) => {
                      const trimmed = text.trim()
                      const parsed = Number.parseInt(trimmed, 10)
                      setLocalSettings({
                        ...localSettings,
                        namCpuTrainerThreads: trimmed.length > 0 && Number.isFinite(parsed) && parsed > 0 ? parsed : null
                      })
                    }}
                    placeholder="All physical cores"
                  />
                  <p className="property-hint">
                    Empty uses every physical core, one thread each — usually the fastest choice. Chips with
                    hyper-threading (for example 14 cores / 28 hardware threads) train 14 threads by default; extra
                    logical cores rarely help this workload, so only set a number to leave room for other work or to
                    experiment on your machine.
                  </p>
                </div>
              </div>

              <div style={{ marginTop: '16px' }}>
                <button
                  className="btn btn-secondary"
                  title="Run nam-cpu-trainer --version and its GPU check to confirm the binary works and show its compute capabilities."
                  onClick={() => void verifyNamCpuTrainer()}
                  disabled={isVerifyingNamCpuTrainer}
                >
                  {isVerifyingNamCpuTrainer ? 'Testing' : 'Test / Verify Binary'}
                  <WorkingIndicator active={isVerifyingNamCpuTrainer} />
                </button>
                {' '}
                <button
                  className="btn btn-secondary"
                  title="Run nam-cpu-trainer --tune (about 20 seconds): it times the CPU and GPU for each model size and saves the fastest choice, which Auto compute mode then uses. Requires nam-cpu-trainer v0.5.0 or newer."
                  onClick={() => void runTune()}
                  disabled={isTuningNamCpuTrainer || isDownloadingNamCpuTrainer}
                >
                  {isTuningNamCpuTrainer ? 'Tuning' : 'Tune for this computer'}
                  <WorkingIndicator active={isTuningNamCpuTrainer} />
                </button>

                {isTuningNamCpuTrainer && (
                  <div className="ui-text-body" role="status" style={{ marginTop: '8px' }}>
                    <p>Running nam-cpu-trainer --tune. This times the CPU and GPU for each model size; it takes about 20 seconds on a fast GPU, longer on a slow one.</p>
                    {namCpuTrainerTuneLines.length > 0 && (
                      <pre className="reference-code" style={{ maxHeight: '180px', overflowY: 'auto' }}>
                        {namCpuTrainerTuneLines.join('\n')}
                      </pre>
                    )}
                  </div>
                )}

                {namCpuTrainerTuneResult && (
                  <div className="ui-text-body" style={{ marginTop: '8px' }} role="status">
                    {namCpuTrainerTuneResult.errorMessage ? (
                      <p style={{ color: 'var(--neon-magenta)' }}>{namCpuTrainerTuneResult.errorMessage}</p>
                    ) : (
                      <>
                        <p>
                          Tuning finished in {Math.round(namCpuTrainerTuneResult.durationMs / 100) / 10} s.
                          {namCpuTrainerTuneResult.sizes.length > 0 && (
                            <> Fastest per model size: {namCpuTrainerTuneResult.sizes.map((size) => `${size.channels} ch: ${size.fastest === 'cpu' ? 'CPU' : size.fastest === 'gpu' ? 'GPU' : 'GPU (uniform weights)'}`).join(', ')}.</>
                          )}
                        </p>
                        {namCpuTrainerTuneResult.savedTo && (
                          <p>Results saved to {namCpuTrainerTuneResult.savedTo}. Training with compute device "Auto" now picks the fastest device for each model size.</p>
                        )}
                      </>
                    )}
                  </div>
                )}

                {namCpuTrainerVerification && (
                  <div className="ui-text-body" style={{ marginTop: '8px' }} role="status">
                    {namCpuTrainerVerification.errorMessage ? (
                      <p style={{ color: 'var(--neon-magenta)' }}>{namCpuTrainerVerification.errorMessage}</p>
                    ) : (
                      <>
                        <p>
                          nam-cpu-trainer {namCpuTrainerVerification.version} at {namCpuTrainerVerification.path}
                        </p>
                        {namCpuTrainerVerification.versionWarning && (
                          <p style={{ color: 'var(--neon-magenta)' }}>{namCpuTrainerVerification.versionWarning}</p>
                        )}
                        {namCpuTrainerVerification.gpuCheck.ran && (
                          <p>
                            {namCpuTrainerVerification.gpuCheck.gpuAvailable === true
                              ? `Vulkan GPU verified${namCpuTrainerVerification.gpuCheck.gpuName ? `: ${namCpuTrainerVerification.gpuCheck.gpuName}` : ''}. GPU training is available.`
                              : namCpuTrainerVerification.gpuCheck.gpuAvailable === false
                                ? 'No usable Vulkan GPU was detected. Training will use the CPU.'
                                : 'The GPU check was inconclusive. Training will pick the device automatically.'}
                          </p>
                        )}
                      </>
                    )}
                  </div>
                )}
              </div>
            </>
          )}

          {localSettings.trainingBackend !== 'nam-cpu-trainer' && (
            <>
              <div className="property-row">
                <label className="form-label" htmlFor="settings-conda">Conda Executable Path</label>
                <div className="property-control">
                  {condaDiscovery?.isOnPath && (
                    <div className="property-mode-controls" role="group" aria-label="Conda executable source">
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        title="Use the Conda executable discovered on the system PATH."
                        aria-pressed={!useCustomCondaPath}
                        onClick={() => {
                          setUseCustomCondaPath(false)
                          setLocalSettings({ ...localSettings, condaExecutablePath: window.namBot.platform === 'win32' ? 'conda.exe' : 'conda' })
                        }}
                      >
                        Use PATH
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        title="Choose a specific Conda executable instead of the one on PATH."
                        aria-pressed={useCustomCondaPath}
                        onClick={() => {
                          setUseCustomCondaPath(true)
                        }}
                      >
                        Custom Path
                      </button>
                    </div>
                  )}
                  <div className="property-input-action">
                    <DraftTextInput
                      title="Path to the Conda executable used to launch the training environment."
                      id="settings-conda"
                      className="form-input"
                      value={displayedCondaPath}
                      onValueChange={(text) => {
                        setLocalSettings({ ...localSettings, condaExecutablePath: text || null })
                      }}
                      placeholder={window.namBot.platform === 'win32' ? 'C:\\Users\\...\\miniconda3\\Scripts\\conda.exe' : '/opt/homebrew/bin/conda'}
                      disabled={usingPathConda}
                    />
                    <button className="btn btn-secondary" onClick={chooseCondaPath} disabled={usingPathConda}>
                      Browse
                    </button>
                  </div>
                  {usingPathConda && condaDiscovery?.resolvedPath && (
                    <p className="property-hint">
                      Using Conda from PATH: {condaDiscovery.resolvedPath}
                    </p>
                  )}
                </div>
              </div>

              <div className="property-row">
                <label className="form-label" htmlFor="settings-backend-mode">Backend Mode</label>
                <div className="property-control">
                  <select
                    title="Select an existing Conda environment by its name or by the full path to its folder."
                    id="settings-backend-mode"
                    className="form-select"
                    value={localSettings.backendMode}
                    onChange={(e) => {
                      const backendMode = e.target.value
                      if (backendMode === 'conda-name' || backendMode === 'conda-prefix') setLocalSettings({ ...localSettings, backendMode })
                    }}
                  >
                    <option value="conda-name">Conda Environment Name</option>
                    <option value="conda-prefix">Conda Environment Prefix</option>
                  </select>
                </div>
              </div>

              {localSettings.backendMode === 'conda-name' && (
                <div className="property-row">
                  <label className="form-label" htmlFor="settings-environment-name">Environment Name</label>
                  <div className="property-control">
                    <DraftTextInput
                      title="Name of the Conda environment where Neural Amp Modeler and PyTorch are installed."
                      id="settings-environment-name"
                      className="form-input form-input-short"
                      value={localSettings.environmentName || ''}
                      onValueChange={(text) => {
                        setLocalSettings({ ...localSettings, environmentName: text || null })
                      }}
                      placeholder="nam"
                    />
                  </div>
                </div>
              )}

              {localSettings.backendMode === 'conda-prefix' && (
                <div className="property-row">
                  <label className="form-label" htmlFor="settings-environment-prefix">Environment Prefix Path</label>
                  <div className="property-control">
                    <input
                      title="Full path to the Conda environment folder, not its Python executable."
                      id="settings-environment-prefix"
                      type="text"
                      className="form-input"
                      value={localSettings.environmentPrefixPath || ''}
                      onChange={(e) => {
                        setLocalSettings({ ...localSettings, environmentPrefixPath: e.target.value || null })
                      }}
                      placeholder={window.namBot.platform === 'win32' ? 'C:\\Users\\...\\miniconda3\\envs\\nam' : '/path/to/miniconda3/envs/nam'}
                    />
                  </div>
                </div>
              )}
            </>
          )}

          <div style={{ marginTop: '16px' }}>
            <button
              className="btn btn-green"
              title="Save the current settings and check that the selected training engine can run training."
              onClick={handleValidate}
              disabled={isBackendBusy}
            >
              {isBackendValidationLoading ? 'Validating' : (!hasUnsavedChanges && validation?.overallOk ? '✓ Backend Ready' : 'Validate Backend')}
              <WorkingIndicator active={isBackendBusy} />
            </button>
            {validationError && (
              <p className="ui-text-body" style={{ marginTop: '8px', color: 'var(--neon-magenta)' }}>
                Validation failed: {validationError}
              </p>
            )}
          </div>
        </PropertySection>
        <PropertySection id="settings-colab" title="Google Colab">
          <ColabSettingsSection />
        </PropertySection>
        <PropertySection id="settings-folders" title="Folders">

          <div className="property-row">
            <label className="form-label" htmlFor="settings-output-root">Default Model Output Root</label>
            <div className="property-control">
              <div className="property-input-action">
                <input
                  title="Default parent folder for training output. Each run normally creates a timestamped subfolder for its model, checkpoints, and training logs."
                  id="settings-output-root"
                  type="text"
                  className="form-input"
                  value={localSettings.defaultOutputRoot || ''}
                  onChange={(e) => {
                    setLocalSettings({ ...localSettings, defaultOutputRoot: e.target.value || null })
                  }}
                  placeholder={window.namBot.platform === 'win32' ? 'C:\\Users\\...\\NAM\\outputs' : '/path/to/NAM/outputs'}
                />
                <button className="btn btn-secondary" onClick={() => chooseDirectory('defaultOutputRoot')}>
                  Browse
                </button>
              </div>
              <p className="property-hint">Runs normally create timestamped subfolders here for models, checkpoints, training logs, and selected reports. Each job can choose a different parent folder.</p>
            </div>
          </div>

          <div className="property-row">
            <label className="form-label" htmlFor="settings-workspace-root">Workspace Root</label>
            <div className="property-control">
              <div className="property-input-action">
                <input
                  title="Separate folder for NAM-BOT's generated configs, control files, ESR history, and working terminal logs. Models and checkpoints go in the run's output folder."
                  id="settings-workspace-root"
                  type="text"
                  className="form-input"
                  value={localSettings.defaultWorkspaceRoot || ''}
                  onChange={(e) => {
                    setLocalSettings({ ...localSettings, defaultWorkspaceRoot: e.target.value || null })
                  }}
                  placeholder={window.namBot.platform === 'win32' ? 'C:\\Users\\...\\nam-bot\\workspaces' : '/path/to/nam-bot/workspaces'}
                />
                <button className="btn btn-secondary" onClick={() => chooseDirectory('defaultWorkspaceRoot')}>
                  Browse
                </button>
              </div>
              <p className="property-hint">Working files only: generated configs, training controls, ESR history, and terminal logs. Models and checkpoints use the run output folder above.</p>
            </div>
          </div>
        </PropertySection>
        <PropertySection id="settings-author" title="Author defaults">

          <div className="property-row">
            <label className="form-label" htmlFor="settings-author-name">Default Author Name</label>
            <div className="property-control">
              <input
                title="Pre-fills author information for new jobs and presets."
                id="settings-author-name"
                type="text"
                className="form-input form-input-short"
                value={localSettings.defaultAuthorName || ''}
                onChange={(e) => {
                  setLocalSettings({ ...localSettings, defaultAuthorName: e.target.value })
                }}
                placeholder="Your name"
              />
            </div>
          </div>

          <div className="property-row">
            <label className="form-label" htmlFor="settings-author-url">Default Author URL</label>
            <div className="property-control">
              <input
                title="Pre-fills the author link for new presets."
                id="settings-author-url"
                type="text"
                className="form-input"
                value={localSettings.defaultAuthorUrl || ''}
                onChange={(e) => {
                  setLocalSettings({ ...localSettings, defaultAuthorUrl: e.target.value })
                }}
                placeholder="https://social.link/user or Tone 3000 profile"
              />
            </div>
          </div>
        </PropertySection>
        <PropertySection id="settings-application" title="Application">
          <div className="property-row">
            <label className="form-label" htmlFor="settings-default-preset">Default preset</label>
            <div className="property-control">
              <select
                title="Training preset selected for new jobs and dropped audio files."
                id="settings-default-preset"
                className="form-select"
                value={localSettings.defaultPresetId}
                disabled={visiblePresets.length === 0}
                aria-describedby="settings-default-preset-hint"
                onChange={(event) => setLocalSettings({ ...localSettings, defaultPresetId: event.target.value })}
              >
                {defaultPresetUnavailable && <option value={localSettings.defaultPresetId} disabled>Unavailable preset</option>}
                {visiblePresets.map((preset) => (
                  <option key={preset.id} value={preset.id}>{formatPresetArchitectureTag(preset)} · {preset.name}</option>
                ))}
              </select>
              <p id="settings-default-preset-hint" className="property-hint">
                {defaultPresetUnavailable
                  ? 'The selected preset is unavailable. New jobs use the app default.'
                  : 'Used for new jobs and dropped audio files.'}
              </p>
              {presetsLoadError && <p role="alert" className="operation-error">Could not load presets: {presetsLoadError} <button type="button" className="btn btn-sm btn-secondary" onClick={() => void loadPresets()}>Retry</button></p>}
            </div>
          </div>
          <div className="property-row property-row-checkbox">
            <span className="form-label">Results folder</span>
            <div className="property-control">
              <label className="property-check-option" title="Open the run results folder when training completes successfully.">
                <input
                  type="checkbox"
                  title="Open the run results folder when training completes successfully."
                  checked={localSettings.autoOpenResultsFolder}
                  onChange={(e) => {
                    setLocalSettings({ ...localSettings, autoOpenResultsFolder: e.target.checked })
                  }}
                />
                <span className="label-text">Automatically open results folder after training</span>
              </label>
            </div>
          </div>

          <div className={`property-row${notificationsAvailable ? ' property-row-checkbox' : ''}`}>
            <span className="form-label">Notifications</span>
            <div className="property-control">
              <label className="property-check-option" title={notificationsHint}>
                <input
                  type="checkbox"
                  title={notificationsHint}
                  disabled={!notificationsAvailable}
                  aria-describedby={notificationsAvailable ? undefined : 'settings-notifications-unavailable'}
                  checked={notificationsAvailable && localSettings.notificationsEnabled}
                  onChange={(event) => setLocalSettings({ ...localSettings, notificationsEnabled: event.target.checked })}
                />
                <span className="label-text">Enable desktop notifications</span>
              </label>
              {!notificationsAvailable && <p className="property-hint" id="settings-notifications-unavailable">{MACOS_NOTIFICATIONS_UNAVAILABLE}</p>}
            </div>
          </div>
        </PropertySection>
      </div>
    </PropertySheet>
  )
}
