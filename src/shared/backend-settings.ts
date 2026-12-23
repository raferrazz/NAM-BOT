interface BackendTarget {
  condaExecutablePath: string | null
  backendMode: string
  environmentName: string | null
  environmentPrefixPath: string | null
  trainingBackend?: string | null
  namCpuTrainerPath?: string | null
  namCpuTrainerComputeDevice?: string | null
  namCpuTrainerThreads?: number | null
}

export function buildBackendSettingsKey(settings: BackendTarget): string {
  return JSON.stringify({
    condaExecutablePath: settings.condaExecutablePath,
    backendMode: settings.backendMode,
    environmentName: settings.environmentName,
    environmentPrefixPath: settings.environmentPrefixPath,
    trainingBackend: settings.trainingBackend ?? 'conda',
    namCpuTrainerPath: settings.namCpuTrainerPath ?? null,
    namCpuTrainerComputeDevice: settings.namCpuTrainerComputeDevice ?? 'auto',
    namCpuTrainerThreads: settings.namCpuTrainerThreads ?? null
  })
}
