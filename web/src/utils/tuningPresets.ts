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

const STANDARD_CTX_TIERS = [4096, 8192, 16384, 32768, 65536, 131072, 262144]

export function clampCtxTier(target: number, limit: number): number {
  const cap = Math.max(4096, limit)
  const desired = Math.min(target, cap)
  let best = 4096
  for (const tier of STANDARD_CTX_TIERS) {
    if (tier <= desired) best = tier
  }
  return best
}

export function formatCtxShort(tokens: number): string {
  if (tokens >= 1024 && tokens % 1024 === 0) {
    return `${tokens / 1024}K`
  }
  return `${Math.round(tokens / 1024)}K`
}

export function buildScenarioPresets({
  hwVramMib,
  hwRamMib = 0,
  hwCpuCores,
  solverBaseline,
  safeMaxCtx,
  engineMaxCtx,
  profileKind = 'llamacpp',
  labels,
}: {
  hwVramMib: number
  hwRamMib?: number
  hwCpuCores: number
  solverBaseline?: TuningParams | null
  safeMaxCtx?: number
  engineMaxCtx?: number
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
  const hasLargeRam = hwRamMib >= 48000
  const hasMedRam = hwRamMib >= 28000

  const gpuDefaultLayers = hasGpu ? 99 : 0
  const ecoLayers = !hasGpu ? 0 : is16G ? 40 : is8G ? 24 : 16

  if (profileKind === 'strata') {
    // Strata combines CUDA GPU + CPU + system RAM DS-Flash memory pooling
    const fallbackCap =
      hasGpu && hasLargeRam
        ? 262144
        : hasGpu && hasMedRam
          ? 131072
          : is8G
            ? 32768
            : 16384
    const strataCap = Math.max(4096, engineMaxCtx ?? safeMaxCtx ?? fallbackCap)
    const smartCtx = clampCtxTier(
      hasGpu && hasLargeRam ? 65536 : is16G || hasMedRam ? 32768 : 16384,
      strataCap,
    )
    const fastCtx = clampCtxTier(hasLargeRam || is12G ? 16384 : 8192, strataCap)
    const longCtx = clampCtxTier(
      hasGpu && hasLargeRam ? 262144 : is24G || hasMedRam ? 131072 : 32768,
      strataCap,
    )
    const ecoCtx = clampCtxTier(8192, strataCap)
    const poolTag = hasLargeRam && hasGpu ? 'CPU+GPU+RAM' : 'CUDA MoE'

    return [
      {
        key: 'smart',
        title: labels.smartTitle,
        desc: labels.smartDesc,
        tags: [formatCtxShort(smartCtx), poolTag],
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
        tags: [formatCtxShort(fastCtx), 'Full GPU'],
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
        tags: [formatCtxShort(longCtx), hasLargeRam ? 'DS-Flash 混合' : 'CUDA MoE'],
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
        tags: [formatCtxShort(ecoCtx), hasGpu ? `${ecoLayers} layers` : 'CPU'],
        patch: {
          ctx_size: ecoCtx,
          n_gpu_layers: ecoLayers,
          threads: Math.min(12, hwCores),
        },
      },
    ]
  }

  if (profileKind === 'vllm_sglang') {
    const vramFallback = is24G ? 131072 : is16G ? 65536 : is8G ? 32768 : 16384
    const vramCap = Math.max(4096, engineMaxCtx ?? safeMaxCtx ?? vramFallback)
    const smartCtx = clampCtxTier(base.ctx_size ?? (is8G ? 16384 : 8192), vramCap)
    const fastCtx = clampCtxTier(is12G ? 8192 : 4096, vramCap)
    const longCtx = clampCtxTier(vramFallback, vramCap)
    const ecoCtx = clampCtxTier(8192, vramCap)
    return [
      {
        key: 'smart',
        title: labels.smartTitle,
        desc: labels.smartDesc,
        tags: [formatCtxShort(smartCtx), '90% VRAM'],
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
        tags: [formatCtxShort(fastCtx), '92% VRAM'],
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
        tags: [formatCtxShort(longCtx), '95% VRAM'],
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
        tags: [formatCtxShort(ecoCtx), '70% VRAM'],
        patch: {
          ctx_size: ecoCtx,
          gpu_memory_utilization: 0.7,
          tensor_parallel_size: 1,
        },
      },
    ]
  }

  // llama.cpp / ik_llama.cpp bounded by VRAM capacity (or expanded via q4_0 / hybrid offload)
  const curCap = Math.max(
    4096,
    safeMaxCtx ?? (is24G ? 131072 : is16G ? 65536 : is8G ? 32768 : 16384),
  )
  const q4Cap = Math.max(
    curCap,
    engineMaxCtx ?? (is24G ? 262144 : is16G ? 131072 : is8G ? 65536 : 16384),
  )
  const smartCtx = clampCtxTier(base.ctx_size ?? (is8G ? 16384 : 8192), curCap)
  const fastCtx = clampCtxTier(is12G ? 8192 : 4096, curCap)
  const longCtx = clampCtxTier(
    is24G ? 131072 : is16G ? 65536 : is8G ? 65536 : 16384,
    q4Cap,
  )

  return [
    {
      key: 'smart',
      title: labels.smartTitle,
      desc: labels.smartDesc,
      tags: [formatCtxShort(smartCtx), String(base.kv_cache_type ?? 'q8_0')],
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
      tags: [formatCtxShort(fastCtx), hasGpu ? 'Full GPU' : 'CPU'],
      patch: {
        ctx_size: fastCtx,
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
      tags: [formatCtxShort(longCtx), 'q4_0 KV'],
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
