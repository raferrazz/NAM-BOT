import { describe, expect, it } from 'vitest'
import { buildNamCpuTrainerPlan } from './cliMapper'
import { createTrainingPreset, defaultJobSpec, DEFAULT_PRESET_ID, A2_LITE_ONLY_PRESET_ID, A2_HEAVY_12_PRESET_ID, A1_STANDARD_PRESET_ID, builtInTrainingPresets, createImportedPreset } from '../../../shared/training'
import type { AppSettings } from '../../types'
import { defaultSettings } from '../../types'

const settings: AppSettings = {
  ...defaultSettings,
  trainingBackend: 'nam-cpu-trainer',
  namCpuTrainerPath: '/opt/trainers/nam-cpu-trainer'
}

const paths = {
  inputWavPath: '/ws/job/aligned_input.wav',
  outputWavPath: '/out/2026-12-23-10-00-00/model.wav',
  stopFilePath: '/ws/job/nam-cpu-trainer-stop.flag'
}

function argValue(argv: string[], flag: string): string | undefined {
  const index = argv.indexOf(flag)
  return index >= 0 ? argv[index + 1] : undefined
}

function argAssignment(argv: string[], option: string): string | undefined {
  return argv.find((entry) => entry.startsWith(`${option}=`))
}

function buildJob(overrides: Record<string, unknown> = {}) {
  return {
    ...structuredClone(defaultJobSpec),
    id: 'job-1',
    createdAt: '2026-12-23T10:00:00.000Z',
    updatedAt: '2026-12-23T10:00:00.000Z',
    inputAudioPath: '/audio/input.wav',
    outputAudioPath: '/audio/output.wav',
    outputRootDir: '/out',
    metadata: {
      name: 'Boss SD-1',
      modeledBy: 'Mike',
      gearType: 'pedal' as const,
      gearMake: 'Boss',
      gearModel: 'SD-1',
      toneType: 'overdrive' as const,
      inputLevelDbu: -6.4,
      outputLevelDbu: -2.1
    },
    ...overrides
  }
}

describe('buildNamCpuTrainerPlan', () => {
  it('maps the default A2 packed preset to the packed 3,8 channel model', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
    const plan = buildNamCpuTrainerPlan(buildJob(), preset, settings, paths)
    expect(plan.channels).toEqual([3, 8])
    expect(plan.packed).toBe(true)
    expect(argValue(plan.argv, '-c')).toBe('3,8')
    expect(argValue(plan.argv, '-i')).toBe(paths.inputWavPath)
    expect(argValue(plan.argv, '-o')).toBe(paths.outputWavPath)
    // --delay must never be passed: it only exists in nam-cpu-trainer v0.5.0+
    // and v0.4.0 (the public release) rejects it as an unknown argument.
    expect(plan.argv).not.toContain('--delay')
    expect(plan.argv.some((entry) => entry.startsWith('--delay'))).toBe(false)
    expect(argValue(plan.argv, '--stop-file')).toBe(paths.stopFilePath)
    expect(argAssignment(plan.argv, '--train-section')).toBe('--train-section=:-9')
    expect(argAssignment(plan.argv, '--validation-section')).toBe('--validation-section=-9:')
  })

  it('uses a 10 second holdout for non-default input files', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
    const job = buildJob({ inputAudioIsDefault: false })
    const plan = buildNamCpuTrainerPlan(job, preset, settings, paths)
    expect(argAssignment(plan.argv, '--train-section')).toBe('--train-section=:-10')
    expect(argAssignment(plan.argv, '--validation-section')).toBe('--validation-section=-10:')
  })

  it('drops unsupported channel sizes and warns (A2 Heavy 12 -> 3,8)', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === A2_HEAVY_12_PRESET_ID)!
    const plan = buildNamCpuTrainerPlan(buildJob(), preset, settings, paths)
    expect(plan.channels).toEqual([3, 8])
    expect(plan.unsupportedChannelsDropped).toEqual([12])
  })

  it('maps the A2 Lite preset to a single 3-channel model', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === A2_LITE_ONLY_PRESET_ID)!
    const job = buildJob({ stopping: { mode: 'convergence', level: 'balanced', maxEpochs: 2000 } })
    const plan = buildNamCpuTrainerPlan(job, preset, settings, paths)
    expect(plan.channels).toEqual([3])
    expect(plan.packed).toBe(false)
    expect(argValue(plan.argv, '-c')).toBe('3')
    expect(plan.submodels).toHaveLength(1)
    expect(plan.submodels[0].submodelIndex).toBe(0)
    expect(plan.submodels[0].submodelName).toBe('A2 Lite (3 ch)')
    // One model size: the total budget equals the per-model cap.
    expect(plan.totalPlannedEpochs).toBe(2000)
  })

  it('trains only the selected packed submodel as a single model', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
    const job = buildJob({
      trainingOverrides: {
        ...defaultJobSpec.trainingOverrides,
        packedSubmodels: [{ submodelIndex: 1, submodelName: 'channels_8' }]
      }
    })
    const plan = buildNamCpuTrainerPlan(job, preset, settings, paths)
    expect(plan.channels).toEqual([8])
    expect(plan.packed).toBe(false)
    expect(argValue(plan.argv, '-c')).toBe('8')
    expect(plan.submodels[0].submodelIndex).toBe(1)
  })

  it('maps a fixed-epoch single A2 model with the requested epochs', () => {
    const preset = createTrainingPreset({
      values: {
        architectureVersion: 'a2',
        modelFamily: 'PackedWaveNet',
        architectureSize: 'packed',
        epochs: 77
      }
    })
    const job = buildJob({
      presetId: preset.id,
      trainingOverrides: { ...defaultJobSpec.trainingOverrides, epochs: 77 }
    })
    const plan = buildNamCpuTrainerPlan(job, preset, settings, paths)
    expect(plan.stopping.mode).toBe('fixed')
    expect(argValue(plan.argv, '-e')).toBe('77')
    expect(plan.perModelEpochs).toBe(77)
    expect(plan.totalPlannedEpochs).toBe(154)
  })

  it('maps A1 WaveNet presets to the nearest supported channel width', () => {
    const standard = builtInTrainingPresets.find((entry) => entry.id === A1_STANDARD_PRESET_ID)!
    const standardPlan = buildNamCpuTrainerPlan(buildJob(), standard, settings, paths)
    expect(standardPlan.channels).toEqual([16])
    expect(standardPlan.packed).toBe(false)

    const nano = builtInTrainingPresets.find((entry) => entry.id === 'wavenet-nano')!
    const nanoPlan = buildNamCpuTrainerPlan(buildJob(), nano, settings, paths)
    expect(nanoPlan.channels).toEqual([4])

    // Lite uses 12 channels; the trainer's closest smaller width is 8.
    const lite = builtInTrainingPresets.find((entry) => entry.id === 'wavenet-lite')!
    const litePlan = buildNamCpuTrainerPlan(buildJob(), lite, settings, paths)
    expect(litePlan.channels).toEqual([8])
    expect(litePlan.unsupportedChannelsDropped).toEqual([12])
  })

  it('rejects LSTM presets with a user-facing error', () => {
    const lstm = builtInTrainingPresets.find((entry) => entry.id === 'compat-lstm-standard')!
    expect(() => buildNamCpuTrainerPlan(buildJob(), lstm, settings, paths)).toThrow(/does not support LSTM/)
  })

  it('maps MR-STFT loss and the learning rate schedule', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
    const plan = buildNamCpuTrainerPlan(buildJob(), preset, settings, paths)
    expect(argValue(plan.argv, '-l')).toBe('mse:1,mrstft:0.0005')
    expect(argValue(plan.argv, '--lr')).toBe('0.004')
    // NAM-BOT's decay is "fraction lost per epoch"; the trainer takes the multiplier.
    expect(argValue(plan.argv, '--lr-decay')).toBe('0.994')
  })

  it('maps an MR-STFT-free preset to plain MSE loss', () => {
    const preset = createTrainingPreset({
      values: { fitMrstft: false, mrstftWeight: 0 }
    })
    const plan = buildNamCpuTrainerPlan(buildJob(), preset, settings, paths)
    expect(argValue(plan.argv, '-l')).toBe('mse')
  })

  it('maps compute device and thread settings', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
    const gpuSettings = { ...settings, namCpuTrainerComputeDevice: 'gpu' as const }
    const gpuPlan = buildNamCpuTrainerPlan(buildJob(), preset, gpuSettings, paths)
    expect(gpuPlan.argv).toContain('--gpu')
    expect(gpuPlan.argv).not.toContain('--cpu')

    const cpuSettings = { ...settings, namCpuTrainerComputeDevice: 'cpu' as const, namCpuTrainerThreads: 8 }
    const cpuPlan = buildNamCpuTrainerPlan(buildJob(), preset, cpuSettings, paths)
    expect(cpuPlan.argv).toContain('--cpu')
    expect(cpuPlan.argv).not.toContain('--gpu')
    expect(argValue(cpuPlan.argv, '--threads')).toBe('8')

    const autoSettings = { ...settings, namCpuTrainerComputeDevice: 'auto' as const }
    const autoPlan = buildNamCpuTrainerPlan(buildJob(), preset, autoSettings, paths)
    expect(autoPlan.argv).not.toContain('--gpu')
    expect(autoPlan.argv).not.toContain('--cpu')
  })

  it('passes NAM metadata as -m key=value flags', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
    const plan = buildNamCpuTrainerPlan(buildJob(), preset, settings, paths)
    const metadataFlags: string[] = []
    for (let index = 0; index < plan.argv.length; index += 1) {
      if (plan.argv[index] === '-m') {
        metadataFlags.push(plan.argv[index + 1])
      }
    }
    expect(metadataFlags).toContain('name=Boss SD-1')
    expect(metadataFlags).toContain('modeled_by=Mike')
    expect(metadataFlags).toContain('gear_type=pedal')
    expect(metadataFlags).toContain('tone_type=overdrive')
    expect(metadataFlags).toContain('input_level_dbu=-6.4')
    expect(metadataFlags).toContain('output_level_dbu=-2.1')
    expect(plan.metadata.modeled_by).toBe('Mike')
  })

  it('applies convergence stopping as a per-model epoch cap; --patience needs a known v0.5.0+ trainer', () => {
    const preset = builtInTrainingPresets.find((entry) => entry.id === DEFAULT_PRESET_ID)!
    const job = buildJob({ stopping: { mode: 'convergence', level: 'balanced', maxEpochs: 500 } })
    // Without a probed version the mapper stays compatible with v0.4.0.
    const versionlessPlan = buildNamCpuTrainerPlan(job, preset, settings, paths)
    expect(versionlessPlan.stopping.mode).toBe('convergence')
    expect(versionlessPlan.perModelEpochs).toBe(500)
    expect(argValue(versionlessPlan.argv, '-e')).toBe('500')
    expect(versionlessPlan.argv).not.toContain('--patience')
    expect(versionlessPlan.patienceEpochs).toBeNull()

    // With a v0.5.0+ trainer, each packed size also stops itself by patience.
    const plan = buildNamCpuTrainerPlan(job, preset, settings, paths, { trainerVersion: '0.5.0' })
    expect(argValue(plan.argv, '--patience')).toBe('100')
    expect(plan.patienceEpochs).toBe(100)
  })

  it('maps a custom imported WaveNet expert config by its first layer width', () => {
    const imported = createImportedPreset(JSON.stringify({
      net: {
        name: 'WaveNet',
        config: {
          layers_configs: [
            { input_size: 1, condition_size: 1, channels: 3, head: { out_channels: 1, kernel_size: 1, bias: true }, kernel_size: 3, dilations: [1, 2, 4] }
          ]
        }
      }
    }), 'Custom WaveNet')
    const plan = buildNamCpuTrainerPlan(buildJob(), imported.preset, settings, paths)
    expect(plan.channels).toEqual([3])
    expect(plan.packed).toBe(false)
  })
})
