import type { EngineProfileKind, TuningParams } from '@/api/types'

export type ScenarioKey = 'smart' | 'fast' | 'long' | 'eco'

export interface ScenarioPreset {
  key: ScenarioKey
  title: string
  desc: string
  tags: string[]
  patch: TuningParams
}

export interface ScenarioPresetLabels {
  smartTitle: string
  smartDesc: string
  fastTitle: string
  fastDesc: string
  longTitle: string
  longDesc: string
  ecoTitle: string
  ecoDesc: string
}

export function buildScenarioPresets({
  hwVramMib,
  hwCpuCores,
  solverBaseline,
  profileKind = 'llamacpp',
  labels,
}: {
  hwVramMib: number
  hwCpuCores: number
  solverBaseline?: TuningParams | null
  profileKind?: EngineProfileKind
  labels: ScenarioPresetLabels
}): ScenarioPreset[] {
  if (
    profileKind === 'managed_daemon' ||
    profileKind === 'external_api' ||
    profileKind === 'custom_binary'
  ) {
    return []
  }

  const base = solverBaseline ?? {}
  const hwCores = Math.max(2, hwCpuCores || 8)
  const hasGpu = hwVramMib > 0
  // Hardware drivers/BIOS reserve a small amount (e.g. 8GB RTX 4060 Ti reports 8188 MiB)
  const is24G = hwVramMib >= 22000
  const is16G = hwVramMib >= 15000
  const is12G = hwVramMib >= 11000
  const is8G = hwVramMib >= 7400

  const gpuDefaultLayers = hasGpu ? 99 : 0
  const smartCtx = Math.max(4096, base.ctx_size ?? (is8G ? 16384 : 8192))
  const longCtx = Math.min(
    131072,
    Math.max(smartCtx * 2, is24G ? 65536 : is16G ? 65536 : is8G ? 32768 : 16384),
  )
  const ecoLayers = !hasGpu ? 0 : is16G ? 40 : is8G ? 24 : 16

  if (profileKind === 'strata') {
    const fastCtx = is8G ? 8192 : 4096
    return [
      {
        key: 'smart',
        title: labels.smartTitle,
        desc: labels.smartDesc,
        tags: [`${Math.round(smartCtx / 1024)}K`, 'CUDA MoE'],
        patch: {
          ctx_size: smartCtx,
          n_gpu_layers: gpuDefaultLayers,
          threads: hwCores,
        },
      },
      {
        key: 'fast',
        title: labels.fastTitle,
        desc: labels.fastDesc,
        tags: [`${Math.round(fastCtx / 1024)}K`, 'Full GPU'],
        patch: {
          ctx_size: fastCtx,
          n_gpu_layers: gpuDefaultLayers,
          threads: Math.min(16, hwCores),
        },
      },
      {
        key: 'long',
        title: labels.longTitle,
        desc: labels.longDesc,
        tags: [`${Math.round(longCtx / 1024)}K`, 'CUDA MoE'],
        patch: {
          ctx_size: longCtx,
          n_gpu_layers: gpuDefaultLayers,
          threads: Math.min(16, hwCores),
        },
      },
      {
        key: 'eco',
        title: labels.ecoTitle,
        desc: labels.ecoDesc,
        tags: ['8K', hasGpu ? `${ecoLayers} layers` : 'CPU'],
        patch: {
          ctx_size: 8192,
          n_gpu_layers: ecoLayers,
          threads: Math.min(12, hwCores),
        },
      },
    ]
  }

  if (profileKind === 'vllm_sglang') {
    const fastCtx = is12G ? 8192 : 4096
    return [
      {
        key: 'smart',
        title: labels.smartTitle,
        desc: labels.smartDesc,
        tags: [`${Math.round(smartCtx / 1024)}K`, '90% VRAM'],
        patch: {
          ctx_size: smartCtx,
          gpu_memory_utilization: 0.9,
          tensor_parallel_size: 1,
        },
      },
      {
        key: 'fast',
        title: labels.fastTitle,
        desc: labels.fastDesc,
        tags: [`${Math.round(fastCtx / 1024)}K`, '92% VRAM'],
        patch: {
          ctx_size: fastCtx,
          gpu_memory_utilization: 0.92,
          tensor_parallel_size: 1,
        },
      },
      {
        key: 'long',
        title: labels.longTitle,
        desc: labels.longDesc,
        tags: [`${Math.round(longCtx / 1024)}K`, '95% VRAM'],
        patch: {
          ctx_size: longCtx,
          gpu_memory_utilization: 0.95,
          tensor_parallel_size: 1,
        },
      },
      {
        key: 'eco',
        title: labels.ecoTitle,
        desc: labels.ecoDesc,
        tags: ['8K', '70% VRAM'],
        patch: {
          ctx_size: 8192,
          gpu_memory_utilization: 0.7,
          tensor_parallel_size: 1,
        },
      },
    ]
  }

  return [
    {
      key: 'smart',
      title: labels.smartTitle,
      desc: labels.smartDesc,
      tags: [`${Math.round(smartCtx / 1024)}K`, String(base.kv_cache_type ?? 'q8_0')],
      patch: {
        ctx_size: smartCtx,
        n_gpu_layers: base.n_gpu_layers ?? gpuDefaultLayers,
        batch_size: base.batch_size ?? 1024,
        ubatch_size: base.ubatch_size ?? 512,
        threads: base.threads ?? hwCores,
        parallel: 1,
        flash_attn: hasGpu ? (base.flash_attn ?? true) : false,
        kv_cache_type: String(base.kv_cache_type ?? 'q8_0'),
        mlock: false,
        rope_freq_scale: 1.0,
      },
    },
    {
      key: 'fast',
      title: labels.fastTitle,
      desc: labels.fastDesc,
      tags: [is12G ? '8K' : '4K', hasGpu ? 'Full GPU' : 'CPU'],
      patch: {
        ctx_size: is12G ? 8192 : 4096,
        n_gpu_layers: gpuDefaultLayers,
        batch_size: 2048,
        ubatch_size: 512,
        threads: Math.min(16, hwCores),
        parallel: 1,
        flash_attn: hasGpu,
        kv_cache_type: 'q8_0',
        mlock: false,
        rope_freq_scale: 1.0,
      },
    },
    {
      key: 'long',
      title: labels.longTitle,
      desc: labels.longDesc,
      tags: [`${Math.round(longCtx / 1024)}K`, 'q4_0 KV'],
      patch: {
        ctx_size: longCtx,
        n_gpu_layers: gpuDefaultLayers,
        batch_size: 1024,
        ubatch_size: 512,
        threads: Math.min(16, hwCores),
        parallel: 1,
        flash_attn: hasGpu,
        kv_cache_type: 'q4_0',
        mlock: false,
        rope_freq_scale: 1.0,
      },
    },
    {
      key: 'eco',
      title: labels.ecoTitle,
      desc: labels.ecoDesc,
      tags: ['4K', hasGpu ? `${ecoLayers} layers` : 'CPU'],
      patch: {
        ctx_size: 4096,
        n_gpu_layers: ecoLayers,
        batch_size: 512,
        ubatch_size: 256,
        threads: Math.min(12, hwCores),
        parallel: 1,
        flash_attn: hasGpu,
        kv_cache_type: 'q4_0',
        mlock: false,
        rope_freq_scale: 1.0,
      },
    },
  ]
}
