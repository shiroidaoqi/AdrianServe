import { useEffect, useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  ArrowDown01Icon,
  ArrowTurnBackwardIcon,
  CheckmarkCircle02Icon,
  Delete02Icon,
  FlashIcon,
  PlayIcon,
  Share08Icon,
} from '@hugeicons/core-free-icons'

import { api, ApiError } from '@/api/client'
import type {
  BenchmarkRun,
  EngineInfo,
  EngineProfileKind,
  ProposeTuningResponse,
  RecipeItem,
  TuningParams,
  TuningResponse,
} from '@/api/types'
import { CategoryIcon } from '@/components/CategoryIcons'
import {
  AppleSwitch,
  CopySnippetButton,
  FitBadge,
  GlassSelect,
  StatusPill,
} from '@/components/GlassUIHelpers'
import { GlassButton } from '@/components/liquid-glass/glass-button'
import { GlassCard } from '@/components/liquid-glass/glass-card'
import {
  GlassDialog,
  GlassDialogClose,
  GlassDialogContent,
  GlassDialogDescription,
  GlassDialogFooter,
  GlassDialogIcon,
  GlassDialogTitle,
  GlassDialogTrigger,
} from '@/components/liquid-glass/glass-dialog'
import { GlassInput } from '@/components/liquid-glass/glass-input'
import { GlassTabs } from '@/components/liquid-glass/glass-tabs'
import { toast } from '@/components/liquid-glass/glass-toast'
import { fmtTemplate, useI18n } from '@/i18n'
import { buildScenarioPresets, formatCtxShort, type ScenarioKey } from '@/utils/tuningPresets'

type AccelMode = 'full' | 'hybrid' | 'cpu'

const CONTEXT_STEPS = [
  { value: 4096, short: '4K' },
  { value: 8192, short: '8K' },
  { value: 16384, short: '16K' },
  { value: 32768, short: '32K' },
  { value: 65536, short: '64K' },
  { value: 131072, short: '128K' },
  { value: 262144, short: '256K' },
]

function filterPatchForProfile(
  draft: TuningParams,
  profileKind: EngineProfileKind,
): TuningParams {
  if (profileKind === 'strata') {
    return {
      ctx_size: draft.ctx_size ?? 16384,
      n_gpu_layers: draft.n_gpu_layers ?? 99,
      threads: draft.threads ?? 8,
    }
  }
  if (profileKind === 'vllm_sglang') {
    return {
      ctx_size: draft.ctx_size ?? 16384,
      gpu_memory_utilization: draft.gpu_memory_utilization ?? 0.9,
      tensor_parallel_size: draft.tensor_parallel_size ?? 1,
    }
  }
  // Omit canonical backend keys when UI alias keys are authoritative so _translate_ui_patch uses latest UI values
  const out: TuningParams = { ...draft }
  delete out.gpu_layers
  delete out.kv_cache_k
  delete out.kv_cache_v
  return out
}

function approxWordsLabel(tokens: number, lang: 'en' | 'zh'): string {
  const count = Math.round(tokens * 1.5)
  if (lang === 'zh') {
    return count >= 10000
      ? `${(count / 10000).toFixed(1)} 万`
      : count.toLocaleString()
  }
  return count >= 1000 ? `${Math.round(count / 1000)}k` : String(count)
}

export function TuningLabTab() {
  const { lang, t } = useI18n()

  const [tuningData, setTuningData] = useState<TuningResponse | null>(null)
  const [engines, setEngines] = useState<EngineInfo[]>([])
  const [targetEngine, setTargetEngine] = useState<string>('')
  const [draft, setDraft] = useState<TuningParams>({
    ctx_size: 8192,
    n_gpu_layers: 99,
    batch_size: 1024,
    ubatch_size: 512,
    threads: 8,
    parallel: 1,
    flash_attn: true,
    kv_cache_type: 'q8_0',
    mlock: false,
    rope_freq_scale: 1.0,
    gpu_memory_utilization: 0.9,
    tensor_parallel_size: 1,
  })
  const [propose, setPropose] = useState<ProposeTuningResponse | null>(null)
  const [selectedPreset, setSelectedPreset] = useState<ScenarioKey | null>(null)
  const [showExpert, setShowExpert] = useState(false)
  const [runSmoke, setRunSmoke] = useState(true)
  const [applying, setApplying] = useState(false)
  const [autoTuning, setAutoTuning] = useState(false)
  const [autoResult, setAutoResult] = useState<{
    trials?: number
    committed?: boolean
    best_benchmark?: BenchmarkRun
    best_patch?: TuningParams
  } | null>(null)

  // Benchmarks
  const [runs, setRuns] = useState<BenchmarkRun[]>([])
  const [promptTokens, setPromptTokens] = useState(512)
  const [maxTokens, setMaxTokens] = useState(128)
  const [benching, setBenching] = useState(false)
  const [clearingBench, setClearingBench] = useState(false)

  // Recipes dialog
  const [recipesOpen, setRecipesOpen] = useState(false)
  const [recipes, setRecipes] = useState<RecipeItem[]>([])
  const [exportTitle, setExportTitle] = useState('')
  const [exportContributor, setExportContributor] = useState('')
  const [exportedYaml, setExportedYaml] = useState<string | null>(null)
  const [exporting, setExporting] = useState(false)

  const loadAll = async (engineOverride?: string) => {
    const resolvedEngine = engineOverride ?? (targetEngine || undefined)
    const [tun, bm, rec, eng] = await Promise.all([
      api.getTuning(resolvedEngine).catch(() => null),
      api.getBenchmarkRuns().catch(() => null),
      api.getRecipes().catch(() => null),
      api.getEngines().catch(() => null),
    ])
    if (eng?.engines) setEngines(eng.engines)
    if (tun) {
      setTuningData(tun)
      if (!engineOverride && !targetEngine) {
        const initEng = tun.target_engine || tun.active_engine || 'llama.cpp'
        setTargetEngine(initEng)
      }
      if (tun.active_tuning) {
        setDraft((prev) => ({ ...prev, ...tun.active_tuning }))
      }
    }
    if (bm?.runs) setRuns(bm.runs)
    if (rec?.recipes) setRecipes(rec.recipes)
  }

  useEffect(() => {
    void loadAll()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const activeEngineInfo = engines.find((e) => e.id === targetEngine)
  const engineCap = tuningData?.engine_capabilities ?? activeEngineInfo?.tuning_capabilities
  const profileKind: EngineProfileKind = engineCap?.profile_kind ?? 'llamacpp'
  const hasEngineTuning =
    profileKind !== 'managed_daemon' &&
    profileKind !== 'external_api' &&
    profileKind !== 'custom_binary'
  const supportsVramPreview = engineCap?.supports_live_vram_estimate !== false

  const handleTargetEngineChange = async (nextEngine: string) => {
    setTargetEngine(nextEngine)
    setSelectedPreset(null)
    const tun = await api.getTuning(nextEngine).catch(() => null)
    if (tun) {
      setTuningData(tun)
      const capMax = tun.recommended_max_ctx ?? tun.engine_max_ctx
      if (typeof capMax === 'number' && capMax >= 4096) {
        setDraft((prev) =>
          (prev.ctx_size ?? 8192) > capMax ? { ...prev, ctx_size: capMax } : prev,
        )
      }
    }
  }

  // Debounced live solver estimate
  useEffect(() => {
    if (!hasEngineTuning || !supportsVramPreview) {
      setPropose(null)
      return
    }
    const filtered = filterPatchForProfile(draft, profileKind)
    const timer = setTimeout(() => {
      api
        .proposeTuning(filtered, targetEngine || undefined)
        .then((res) => setPropose(res))
        .catch(() => {})
    }, 180)
    return () => clearTimeout(timer)
  }, [draft, hasEngineTuning, profileKind, supportsVramPreview, targetEngine])

  const patchField = <K extends keyof TuningParams>(key: K, value: TuningParams[K]) => {
    setSelectedPreset(null)
    setDraft((prev) => ({ ...prev, [key]: value }))
  }

  const hwVram = tuningData?.hardware_vram_mib ?? 0
  const hwRam = tuningData?.hardware_ram_mib ?? 0
  const hwCores = Math.max(2, tuningData?.hardware_cpu_cores ?? 8)
  const engineRunning = Boolean(tuningData?.engine_running)
  const fit = propose?.preview_fit ?? tuningData?.preview_fit
  const effectiveMaxCtx =
    fit?.recommended_max_ctx ?? tuningData?.recommended_max_ctx ?? 32768
  const engineMaxCtx =
    fit?.engine_max_ctx ?? tuningData?.engine_max_ctx ?? effectiveMaxCtx
  const memoryBasis = fit?.memory_basis ?? tuningData?.memory_basis ?? 'vram'

  // Auto-clamp context length when hardware+engine ceiling tightens (e.g., switching to Full GPU or dense engine)
  useEffect(() => {
    if (!hasEngineTuning) return
    const cap = fit?.recommended_max_ctx
    if (typeof cap === 'number' && cap >= 4096 && (draft.ctx_size ?? 8192) > cap) {
      setDraft((prev) => ((prev.ctx_size ?? 8192) > cap ? { ...prev, ctx_size: cap } : prev))
    }
  }, [fit?.recommended_max_ctx, hasEngineTuning, draft.ctx_size])

  const scenarioPresets = useMemo(
    () =>
      buildScenarioPresets({
        hwVramMib: hwVram,
        hwRamMib: hwRam,
        hwCpuCores: hwCores,
        solverBaseline: tuningData?.solver_baseline,
        safeMaxCtx: effectiveMaxCtx,
        engineMaxCtx,
        profileKind,
        labels: {
          smartTitle: t.tuning.presetSmartTitle,
          smartDesc: t.tuning.presetSmartDesc,
          fastTitle: t.tuning.presetFastTitle,
          fastDesc: t.tuning.presetFastDesc,
          longTitle: t.tuning.presetLongTitle,
          longDesc: t.tuning.presetLongDesc,
          ecoTitle: t.tuning.presetEcoTitle,
          ecoDesc: t.tuning.presetEcoDesc,
        },
      }),
    [
      effectiveMaxCtx,
      engineMaxCtx,
      hwCores,
      hwRam,
      hwVram,
      profileKind,
      t.tuning,
      tuningData?.solver_baseline,
    ],
  )

  const applyPreset = (key: ScenarioKey) => {
    const preset = scenarioPresets.find((p) => p.key === key)
    if (!preset) return
    setSelectedPreset(key)
    setDraft((prev) => ({ ...prev, ...preset.patch }))
  }

  const currentLayers = draft.n_gpu_layers ?? 99
  const accelMode: AccelMode =
    currentLayers === 0 ? 'cpu' : currentLayers >= 90 || currentLayers === -1 ? 'full' : 'hybrid'

  const handleAccelModeChange = (mode: AccelMode) => {
    setSelectedPreset(null)
    if (mode === 'full') {
      setDraft((prev) => ({ ...prev, n_gpu_layers: 99 }))
    } else if (mode === 'cpu') {
      setDraft((prev) => ({ ...prev, n_gpu_layers: 0 }))
    } else {
      setDraft((prev) => ({
        ...prev,
        n_gpu_layers: currentLayers > 0 && currentLayers < 90 ? currentLayers : 24,
      }))
    }
  }

  const handleApply = async () => {
    setApplying(true)
    try {
      const payload = filterPatchForProfile(draft, profileKind)
      const res = await api.applyTuning(payload, runSmoke)
      if (res.rolled_back) {
        toast.warning(res.error || 'Smoke check failed; reverted to last safe snapshot')
      } else {
        toast.success('Tuning saved & applied')
      }
      await loadAll()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to apply tuning')
    } finally {
      setApplying(false)
    }
  }

  const handleRollback = async () => {
    try {
      const res = await api.rollbackTuning()
      if (res.active_tuning) {
        setDraft((prev) => ({ ...prev, ...res.active_tuning }))
      }
      toast.success('Reverted to last known good snapshot')
      await loadAll()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Rollback failed')
    }
  }

  const handleAutoTune = async () => {
    setAutoTuning(true)
    try {
      const res = await api.autoTune()
      setAutoResult(res)
      if (res.best_patch) {
        setDraft((prev) => ({ ...prev, ...res.best_patch }))
      }
      toast.success(`Auto-tuner completed (${res.trials ?? 0} trials)`)
      await loadAll()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Auto-tuner failed')
    } finally {
      setAutoTuning(false)
    }
  }

  const handleRunBenchmark = async () => {
    setBenching(true)
    try {
      const res = await api.runBenchmark({
        prompt_tokens: promptTokens,
        max_tokens: maxTokens,
      })
      if (res.run) {
        setRuns((prev) => [res.run, ...prev])
      } else {
        await loadAll()
      }
      toast.success('Benchmark completed')
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Benchmark failed')
    } finally {
      setBenching(false)
    }
  }

  const handleClearBenchmarks = async () => {
    setClearingBench(true)
    try {
      await api.clearBenchmarks()
      setRuns([])
      toast.success(t.tuning.clearBenchmarks)
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to clear history')
    } finally {
      setClearingBench(false)
    }
  }

  const handleExportRecipe = async () => {
    if (!exportTitle.trim()) return
    setExporting(true)
    try {
      const res = await api.exportRecipe(
        exportTitle.trim(),
        exportContributor.trim() || undefined,
      )
      setExportedYaml(res.yaml)
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Export failed')
    } finally {
      setExporting(false)
    }
  }

  const totalVramMib = Math.max(1, fit?.total_vram_mib ?? hwVram ?? 0)
  const hasVramBar = (fit?.total_vram_mib ?? hwVram ?? 0) > 0
  const weightsMib = Math.max(0, fit?.weights_mib ?? 0)
  const kvMib = Math.max(0, fit?.kv_cache_mib ?? 0)
  const overheadMib = Math.max(0, fit?.overhead_mib ?? 0)
  const weightsPct = hasVramBar ? Math.min(100, (weightsMib / totalVramMib) * 100) : 0
  const kvPct = hasVramBar ? Math.min(100 - weightsPct, (kvMib / totalVramMib) * 100) : 0
  const overheadPct = hasVramBar
    ? Math.min(100 - weightsPct - kvPct, (overheadMib / totalVramMib) * 100)
    : 0

  const maxBenchmarkTps = useMemo(
    () => Math.max(1, ...runs.map((r) => r.tg_tps ?? 0)),
    [runs],
  )

  const mcpSnippet = useMemo(() => {
    const origin =
      typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8088'
    return JSON.stringify(
      {
        mcpServers: {
          adrianserve: {
            command: 'adrianserve',
            args: ['mcp'],
            env: {
              ADRIANSERVE_URL: origin,
            },
          },
        },
      },
      null,
      2,
    )
  }, [])

  const allRecipes = recipes.length > 0 ? recipes : tuningData?.presets_from_recipes ?? []
  const fitTier = fit?.fit_tier ?? 'green'
  const verdictBoxStyle =
    fitTier === 'red'
      ? 'border-rose-500/25 bg-rose-500/10 text-rose-800'
      : fitTier === 'yellow'
        ? 'border-amber-500/25 bg-amber-500/10 text-amber-800'
        : 'border-emerald-500/25 bg-emerald-500/10 text-emerald-800'
  const verdictText =
    fitTier === 'red'
      ? t.tuning.verdictRed
      : fitTier === 'yellow'
        ? t.tuning.verdictYellow
        : t.tuning.verdictGreen

  const kvOptions = [
    { value: 'q8_0', label: lang === 'zh' ? 'q8_0（均衡推荐）' : 'q8_0 (Balanced)' },
    { value: 'q4_0', label: lang === 'zh' ? 'q4_0（更省显存）' : 'q4_0 (VRAM Saver)' },
    { value: 'f16', label: lang === 'zh' ? 'f16（无损原精度）' : 'f16 (Unquantized)' },
    { value: 'bf16', label: lang === 'zh' ? 'bf16（原精度 BF16）' : 'bf16 (Unquantized)' },
  ]

  const currentCtx = draft.ctx_size ?? 8192

  return (
    <div className="space-y-5">
      {/* Header Toolbar */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <CategoryIcon category="tuning" size={34} />
            <div>
              <h1 className="text-lg font-semibold text-slate-900">{t.tuning.title}</h1>
              <p className="text-xs text-slate-500">{t.tuning.subtitle}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {engines.length > 0 && (
              <div className="w-48">
                <GlassSelect
                  size="sm"
                  value={targetEngine || tuningData?.target_engine || 'llama.cpp'}
                  onValueChange={(v) => void handleTargetEngineChange(v)}
                  ariaLabel={t.tuning.targetEngineLabel}
                  options={engines.map((e) => ({
                    value: e.id,
                    label: e.display_name,
                  }))}
                />
              </div>
            )}

            <GlassDialog open={recipesOpen} onOpenChange={setRecipesOpen}>
              <GlassDialogTrigger
                size="sm"
                icon={<HugeiconsIcon icon={Share08Icon} />}
                iconPosition="start"
              >
                {t.tuning.recipesBtn}
              </GlassDialogTrigger>
              <GlassDialogContent className="w-[min(38rem,calc(100%-2rem))]">
                <GlassDialogIcon>
                  <HugeiconsIcon icon={Share08Icon} className="text-[#0A84FF]" />
                </GlassDialogIcon>
                <GlassDialogTitle>{t.tuning.recipesTitle}</GlassDialogTitle>
                <GlassDialogDescription>{t.tuning.recipesDesc}</GlassDialogDescription>

                <div className="min-h-0 space-y-4 overflow-y-auto p-0.5 pr-1">
                  {allRecipes.length > 0 && (
                    <div className="space-y-2">
                      {allRecipes.map((rec, i) => (
                        <div
                          key={rec.id ?? i}
                          className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-900/8 bg-white/70 p-3 text-xs"
                        >
                          <div>
                            <div className="font-semibold text-slate-900">{rec.title}</div>
                            <div className="text-[11px] text-slate-500">
                              {[rec.hardware, rec.model, rec.contributor]
                                .filter(Boolean)
                                .join(' · ')}
                            </div>
                          </div>
                          <GlassButton
                            size="sm"
                            onClick={() => {
                              setSelectedPreset(null)
                              setDraft((prev) => ({ ...prev, ...rec.tuning }))
                              setRecipesOpen(false)
                              toast.success(`Loaded: ${rec.title}`)
                            }}
                          >
                            {t.tuning.applyRecipe}
                          </GlassButton>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="space-y-2 rounded-2xl border border-slate-900/8 bg-white/55 p-3.5">
                    <GlassInput
                      size="sm"
                      value={exportTitle}
                      onValueChange={setExportTitle}
                      placeholder={t.tuning.exportTitlePlaceholder}
                      className="w-full"
                    />
                    <div className="flex flex-wrap items-center gap-2">
                      <GlassInput
                        size="sm"
                        value={exportContributor}
                        onValueChange={setExportContributor}
                        placeholder={t.tuning.contributorPlaceholder}
                        className="flex-1"
                      />
                      <GlassButton
                        size="sm"
                        material="tinted"
                        className="bg-[#0A84FF] text-white"
                        onClick={handleExportRecipe}
                        disabled={exporting || !exportTitle.trim()}
                      >
                        {exporting ? t.common.loading : t.tuning.exportYamlBtn}
                      </GlassButton>
                    </div>
                    {exportedYaml && (
                      <div className="space-y-2 pt-2">
                        <div className="flex justify-end">
                          <CopySnippetButton text={exportedYaml} />
                        </div>
                        <pre className="as-code-dark max-h-40 overflow-auto rounded-xl bg-slate-950 p-3 font-mono text-[11px] text-sky-100">
                          {exportedYaml}
                        </pre>
                      </div>
                    )}
                  </div>
                </div>

                <GlassDialogFooter>
                  <GlassDialogClose>{t.common.close}</GlassDialogClose>
                </GlassDialogFooter>
              </GlassDialogContent>
            </GlassDialog>

            <GlassButton
              size="sm"
              disabled={!tuningData?.lkg_available}
              onClick={handleRollback}
              icon={<HugeiconsIcon icon={ArrowTurnBackwardIcon} />}
              iconPosition="start"
            >
              {tuningData?.lkg_available
                ? t.tuning.rollbackBtn
                : t.tuning.rollbackUnavailable}
            </GlassButton>

            <GlassButton
              size="sm"
              disabled={!engineRunning || autoTuning}
              onClick={handleAutoTune}
              icon={<HugeiconsIcon icon={FlashIcon} />}
              iconPosition="start"
            >
              {autoTuning ? t.tuning.autoTunerRunning : t.tuning.autoTuneBtn}
            </GlassButton>
          </div>
        </div>

        {engineCap && (engineCap.note_zh || engineCap.note_en) && (
          <div className="mt-4 rounded-2xl border border-[#0A84FF]/15 bg-[#0A84FF]/6 px-4 py-2.5 text-xs leading-relaxed text-slate-700">
            <span className="font-semibold text-slate-900">
              {activeEngineInfo?.display_name ?? tuningData?.target_engine_name ?? targetEngine}:
            </span>{' '}
            {lang === 'zh' ? engineCap.note_zh : engineCap.note_en}
          </div>
        )}

        {!engineRunning && (
          <div className="mt-3 rounded-2xl border border-slate-900/8 bg-white/60 px-4 py-2.5 text-xs text-slate-600">
            {t.tuning.engineIdleBanner}
          </div>
        )}

        {autoResult && (
          <div className="mt-4 flex flex-wrap items-center gap-3 rounded-2xl border border-emerald-500/25 bg-emerald-500/8 px-4 py-2.5 text-xs text-emerald-900">
            <span className="font-semibold">
              {t.tuning.trialsLabel}: {autoResult.trials ?? 0}
            </span>
            <span>
              · {t.tuning.committedLabel}: {autoResult.committed ? 'Yes' : 'No'}
            </span>
            {typeof autoResult.best_benchmark?.tg_tps === 'number' && (
              <span className="font-mono font-semibold">
                · {autoResult.best_benchmark.tg_tps.toFixed(1)} tok/s
              </span>
            )}
          </div>
        )}
      </GlassCard>

      {/* Row 1: 4 1-Click Scenario Modes (hidden for externally-managed engines) */}
      {scenarioPresets.length > 0 && (
        <GlassCard className="p-6">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-900">
              {t.tuning.presetsSectionTitle}
            </h2>
            <span className="text-xs text-slate-500">{t.tuning.presetsSectionHint}</span>
          </div>

          <div className="mt-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {scenarioPresets.map((preset) => {
              const isSelected = selectedPreset === preset.key
              return (
                <button
                  key={preset.key}
                  type="button"
                  onClick={() => applyPreset(preset.key)}
                  className={`flex cursor-pointer flex-col justify-between rounded-2xl border p-4 text-left transition ${
                    isSelected
                      ? 'border-[#0A84FF] bg-[#0A84FF]/8 ring-2 ring-[#0A84FF]/20'
                      : 'border-white/80 bg-white/60 hover:bg-white/85'
                  }`}
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-slate-900">
                        {preset.title}
                      </span>
                      {isSelected && (
                        <HugeiconsIcon
                          icon={CheckmarkCircle02Icon}
                          className="size-4 shrink-0 text-[#0A84FF]"
                        />
                      )}
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-600">
                      {preset.desc}
                    </p>
                  </div>

                  <div className="mt-3 flex flex-wrap gap-1.5">
                    {preset.tags.map((tag) => (
                      <span
                        key={tag}
                        className="rounded-full bg-slate-900/6 px-2 py-0.5 font-mono text-[10px] font-semibold text-slate-600"
                      >
                        {tag}
                      </span>
                    ))}
                  </div>
                </button>
              )
            })}
          </div>

          <p className="mt-3 text-[11px] text-slate-500">
            {fmtTemplate(t.tuning.presetLimitDynamic, {
              engine: activeEngineInfo?.display_name ?? tuningData?.target_engine_name ?? targetEngine,
              max: formatCtxShort(Math.max(effectiveMaxCtx, engineMaxCtx)),
            })}
          </p>
        </GlassCard>
      )}

      {/* Row 2: Engine-Aware Controls (Left) & Live Visual VRAM Estimate (Right) */}
      {!hasEngineTuning ? (
        <GlassCard className="p-6">
          <div className="flex items-start gap-3">
            <CategoryIcon category="engine" size={30} />
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                {t.tuning.managedNoticeTitle}
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-slate-600">
                {engineCap ? (lang === 'zh' ? engineCap.note_zh : engineCap.note_en) : ''}
              </p>
            </div>
          </div>
        </GlassCard>
      ) : (
        <div className="grid gap-4 lg:grid-cols-12">
          <GlassCard className="p-6 lg:col-span-7">
            <h2 className="text-base font-semibold text-slate-900">
              {t.tuning.basicSectionTitle}
            </h2>

            {/* Control 1: Conversation Memory Length Pills + Custom Tokens */}
            <div className="mt-4 rounded-2xl border border-white/80 bg-white/55 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-800">
                  {t.tuning.memoryLengthLabel}
                </span>
                <span className="font-mono text-xs font-semibold text-[#0A84FF] tabular-nums">
                  {currentCtx.toLocaleString()} tokens
                </span>
              </div>

              <div className="mt-3 flex flex-wrap items-center gap-2">
                {CONTEXT_STEPS.map((opt) => {
                  const active = currentCtx === opt.value
                  const disabled = opt.value > effectiveMaxCtx
                  if (disabled && !active) {
                    return null
                  }
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      disabled={disabled}
                      onClick={() => patchField('ctx_size', opt.value)}
                      className={`cursor-pointer rounded-full border px-3.5 py-1.5 text-xs font-semibold transition ${
                        active
                          ? 'border-[#0A84FF] bg-[#0A84FF] text-white shadow-xs'
                          : 'border-slate-900/10 bg-white/80 text-slate-700 hover:border-[#0A84FF]/50'
                      }`}
                    >
                      {opt.short}
                    </button>
                  )
                })}
                <div className="w-28">
                  <GlassInput
                    type="number"
                    size="sm"
                    value={String(currentCtx)}
                    onValueChange={(v) => {
                      const n = Number(v)
                      if (Number.isFinite(n) && n >= 512) {
                        patchField(
                          'ctx_size',
                          Math.min(effectiveMaxCtx, Math.round(n)),
                        )
                      }
                    }}
                    placeholder={t.tuning.customCtxPlaceholder}
                    className="flex w-full min-w-0 max-w-full"
                    clearable={false}
                  />
                </div>
              </div>

              <div className="mt-2.5 space-y-1 text-[11px] text-slate-500">
                <div>
                  {fmtTemplate(t.tuning.memoryApproxHint, {
                    words: approxWordsLabel(currentCtx, lang),
                  })}
                  {' · '}
                  <span className="font-medium text-slate-600">
                    {memoryBasis === 'vram_ram_hybrid'
                      ? fmtTemplate(t.tuning.ctxLimitHybrid, {
                          max: formatCtxShort(effectiveMaxCtx),
                          vram: (hwVram / 1024).toFixed(1),
                          ram: Math.round(hwRam / 1024),
                        })
                      : memoryBasis === 'ram'
                        ? fmtTemplate(t.tuning.ctxLimitRam, {
                            max: formatCtxShort(effectiveMaxCtx),
                            ram: Math.round(hwRam / 1024),
                          })
                        : fmtTemplate(t.tuning.ctxLimitVram, {
                            max: formatCtxShort(effectiveMaxCtx),
                            vram: (hwVram / 1024).toFixed(1),
                          })}
                  </span>
                </div>
                {engineMaxCtx > effectiveMaxCtx && (
                  <div className="text-[#0A84FF]">
                    {fmtTemplate(t.tuning.ctxExpandTip, {
                      max: formatCtxShort(engineMaxCtx),
                    })}
                  </div>
                )}
              </div>
            </div>

            {/* Control 2: GPU Strategy (llama.cpp/strata) OR GPU Pool Cap (vLLM/SGLang) */}
            {profileKind === 'vllm_sglang' ? (
              <div className="mt-4 rounded-2xl border border-white/80 bg-white/55 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-800">
                    {t.tuning.gpuUtilLabel}
                  </span>
                  <span className="font-mono text-xs font-semibold text-[#0A84FF] tabular-nums">
                    {Number(draft.gpu_memory_utilization ?? 0.9).toFixed(2)}
                  </span>
                </div>

                <div className="mt-3 flex flex-wrap gap-2">
                  {[0.7, 0.85, 0.9, 0.95].map((frac) => {
                    const active = Math.abs((draft.gpu_memory_utilization ?? 0.9) - frac) < 0.015
                    return (
                      <button
                        key={frac}
                        type="button"
                        onClick={() => patchField('gpu_memory_utilization', frac)}
                        className={`cursor-pointer rounded-full border px-3.5 py-1.5 text-xs font-semibold transition ${
                          active
                            ? 'border-[#0A84FF] bg-[#0A84FF] text-white shadow-xs'
                            : 'border-slate-900/10 bg-white/80 text-slate-700 hover:border-[#0A84FF]/50'
                        }`}
                      >
                        {Math.round(frac * 100)}%
                      </button>
                    )
                  })}
                </div>

                <div className="mt-2.5 text-[11px] text-slate-500">{t.tuning.gpuUtilHint}</div>
              </div>
            ) : (
              <div className="mt-4 rounded-2xl border border-white/80 bg-white/55 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-800">
                    {t.tuning.accelModeLabel}
                  </span>
                  <span className="font-mono text-xs text-slate-500">
                    n_gpu_layers: {currentLayers}
                  </span>
                </div>

                <div className="mt-3">
                  <GlassTabs<AccelMode>
                    key={lang}
                    aria-label={t.tuning.accelModeLabel}
                    size="sm"
                    value={accelMode}
                    onValueChange={handleAccelModeChange}
                    options={[
                      { value: 'full', label: t.tuning.accelFull },
                      { value: 'hybrid', label: t.tuning.accelHybrid },
                      { value: 'cpu', label: t.tuning.accelCpu },
                    ]}
                  />
                </div>

                {accelMode === 'hybrid' && (
                  <div className="mt-3 space-y-1.5 border-t border-slate-900/8 pt-3">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-700">
                        {t.tuning.params.n_gpu_layers}
                      </span>
                      <span className="font-mono font-semibold text-[#0A84FF] tabular-nums">
                        {currentLayers}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={96}
                      step={1}
                      value={Math.max(1, Math.min(96, currentLayers))}
                      onChange={(e) => patchField('n_gpu_layers', Number(e.target.value))}
                      className="as-slider w-full"
                    />
                  </div>
                )}

                <div className="mt-2 text-[11px] text-slate-500">{t.tuning.hints.n_gpu_layers}</div>
              </div>
            )}

            {/* Collapsible Expert Parameters (Engine-Aware) */}
            <div className="mt-4">
              <button
                type="button"
                onClick={() => setShowExpert((prev) => !prev)}
                aria-expanded={showExpert}
                className="flex w-full cursor-pointer items-center justify-between rounded-2xl border border-slate-900/10 bg-white/60 px-4 py-2.5 text-xs font-semibold text-slate-700 transition hover:bg-white/85"
              >
                <span>
                  {showExpert ? t.tuning.expertToggleClose : t.tuning.expertToggleOpen}
                </span>
                <HugeiconsIcon
                  icon={ArrowDown01Icon}
                  className={`size-4 text-slate-500 transition-transform duration-200 ${
                    showExpert ? 'rotate-180' : ''
                  }`}
                />
              </button>

              {showExpert && profileKind === 'strata' && (
                <div className="mt-3 space-y-3 rounded-2xl border border-white/80 bg-white/50 p-4">
                  <div className="rounded-xl border border-[#0A84FF]/15 bg-[#0A84FF]/6 px-3 py-2 text-[11px] text-slate-700">
                    {t.tuning.strataExpertNote}
                  </div>
                  <div className="flex min-w-0 max-w-xs flex-col gap-1">
                    <span className="text-xs font-semibold text-slate-700">
                      {t.tuning.params.threads}
                    </span>
                    <GlassInput
                      type="number"
                      size="sm"
                      value={String(draft.threads ?? hwCores)}
                      onValueChange={(v) => patchField('threads', Math.max(1, Number(v) || 4))}
                      className="flex w-full min-w-0 max-w-full"
                      clearable={false}
                    />
                    <span className="text-[11px] leading-snug text-slate-500">
                      {t.tuning.hints.threads}
                    </span>
                  </div>
                </div>
              )}

              {showExpert && profileKind === 'vllm_sglang' && (
                <div className="mt-3 rounded-2xl border border-white/80 bg-white/50 p-4">
                  <div className="flex min-w-0 max-w-xs flex-col gap-1">
                    <span className="text-xs font-semibold text-slate-700">
                      {t.tuning.params.tensor_parallel_size}
                    </span>
                    <GlassInput
                      type="number"
                      size="sm"
                      value={String(draft.tensor_parallel_size ?? 1)}
                      onValueChange={(v) =>
                        patchField('tensor_parallel_size', Math.max(1, Math.min(16, Number(v) || 1)))
                      }
                      className="flex w-full min-w-0 max-w-full"
                      clearable={false}
                    />
                    <span className="text-[11px] leading-snug text-slate-500">
                      {t.tuning.hints.tensor_parallel_size}
                    </span>
                  </div>
                </div>
              )}

              {showExpert && profileKind === 'llamacpp' && (
                <div className="mt-3 space-y-4 rounded-2xl border border-white/80 bg-white/50 p-4">
                  <div className="grid gap-4 sm:grid-cols-2">
                    <div className="flex min-w-0 flex-col gap-1">
                      <span className="text-xs font-semibold text-slate-700">
                        {t.tuning.params.kv_cache_type}
                      </span>
                      <GlassSelect
                        size="sm"
                        value={draft.kv_cache_type ?? 'q8_0'}
                        onValueChange={(val) => patchField('kv_cache_type', val)}
                        ariaLabel={t.tuning.params.kv_cache_type}
                        options={kvOptions}
                      />
                      <span className="text-[11px] leading-snug text-slate-500">
                        {t.tuning.hints.kv_cache_type}
                      </span>
                    </div>

                    <div className="flex min-w-0 flex-col gap-1">
                      <span className="text-xs font-semibold text-slate-700">
                        {t.tuning.params.threads}
                      </span>
                      <GlassInput
                        type="number"
                        size="sm"
                        value={String(draft.threads ?? hwCores)}
                        onValueChange={(v) => patchField('threads', Math.max(1, Number(v) || 4))}
                        className="flex w-full min-w-0 max-w-full"
                        clearable={false}
                      />
                      <span className="text-[11px] leading-snug text-slate-500">
                        {t.tuning.hints.threads}
                      </span>
                    </div>

                    <div className="flex min-w-0 flex-col gap-1">
                      <span className="text-xs font-semibold text-slate-700">
                        {t.tuning.params.batch_size}
                      </span>
                      <GlassInput
                        type="number"
                        size="sm"
                        value={String(draft.batch_size ?? 1024)}
                        onValueChange={(v) => patchField('batch_size', Math.max(32, Number(v) || 512))}
                        className="flex w-full min-w-0 max-w-full"
                        clearable={false}
                      />
                      <span className="text-[11px] leading-snug text-slate-500">
                        {t.tuning.hints.batch_size}
                      </span>
                    </div>

                    <div className="flex min-w-0 flex-col gap-1">
                      <span className="text-xs font-semibold text-slate-700">
                        {t.tuning.params.ubatch_size}
                      </span>
                      <GlassInput
                        type="number"
                        size="sm"
                        value={String(draft.ubatch_size ?? 512)}
                        onValueChange={(v) => patchField('ubatch_size', Math.max(32, Number(v) || 256))}
                        className="flex w-full min-w-0 max-w-full"
                        clearable={false}
                      />
                      <span className="text-[11px] leading-snug text-slate-500">
                        {t.tuning.hints.ubatch_size}
                      </span>
                    </div>

                    <div className="flex min-w-0 flex-col gap-1">
                      <span className="text-xs font-semibold text-slate-700">
                        {t.tuning.params.parallel}
                      </span>
                      <GlassInput
                        type="number"
                        size="sm"
                        value={String(draft.parallel ?? 1)}
                        onValueChange={(v) => patchField('parallel', Math.max(1, Number(v) || 1))}
                        className="flex w-full min-w-0 max-w-full"
                        clearable={false}
                      />
                      <span className="text-[11px] leading-snug text-slate-500">
                        {t.tuning.hints.parallel}
                      </span>
                    </div>

                    <div className="flex min-w-0 flex-col gap-1">
                      <span className="text-xs font-semibold text-slate-700">
                        {t.tuning.params.rope_freq_scale}
                      </span>
                      <GlassInput
                        type="number"
                        step="0.05"
                        size="sm"
                        value={String(draft.rope_freq_scale ?? 1.0)}
                        onValueChange={(v) => patchField('rope_freq_scale', Number(v) || 1.0)}
                        className="flex w-full min-w-0 max-w-full"
                        clearable={false}
                      />
                      <span className="text-[11px] leading-snug text-slate-500">
                        {t.tuning.hints.rope_freq_scale}
                      </span>
                    </div>
                  </div>

                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className="rounded-2xl border border-white/80 bg-white/60 px-3.5 py-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-800">
                          {t.tuning.params.flash_attn}
                        </span>
                        <AppleSwitch
                          checked={Boolean(draft.flash_attn)}
                          onChange={(v) => patchField('flash_attn', v)}
                          label={t.tuning.params.flash_attn}
                        />
                      </div>
                      <p className="mt-1 text-[11px] text-slate-500">
                        {t.tuning.hints.flash_attn}
                      </p>
                    </div>

                    <div className="rounded-2xl border border-white/80 bg-white/60 px-3.5 py-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-800">
                          {t.tuning.params.mlock}
                        </span>
                        <AppleSwitch
                          checked={Boolean(draft.mlock)}
                          onChange={(v) => patchField('mlock', v)}
                          label={t.tuning.params.mlock}
                        />
                      </div>
                      <p className="mt-1 text-[11px] text-slate-500">
                        {t.tuning.hints.mlock}
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Action Footer */}
            <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-900/8 pt-4">
              <label className="flex items-center gap-2.5 text-xs font-medium text-slate-700">
                <AppleSwitch
                  checked={runSmoke}
                  onChange={setRunSmoke}
                  label={t.tuning.runSmokeLabel}
                />
                <span>{t.tuning.runSmokeLabel}</span>
              </label>

              <div className="flex flex-wrap items-center gap-2">
                <GlassButton size="sm" onClick={() => applyPreset('smart')}>
                  {t.tuning.resetRecommendedBtn}
                </GlassButton>
                <GlassButton
                  size="md"
                  material="tinted"
                  className="bg-[#0A84FF] text-white"
                  icon={<HugeiconsIcon icon={PlayIcon} />}
                  iconPosition="start"
                  onClick={handleApply}
                  disabled={applying}
                >
                  {applying ? t.common.loading : t.tuning.applyBtn}
                </GlassButton>
              </div>
            </div>
          </GlassCard>

          {/* Right Card: Visual Live VRAM Estimate */}
          {supportsVramPreview && (
            <GlassCard className="flex flex-col justify-between p-6 lg:col-span-5">
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <CategoryIcon category="vram" size={30} />
                    <div>
                      <h2 className="text-base font-semibold text-slate-900">
                        {t.tuning.solverPreview}
                      </h2>
                      <div className="text-[11px] text-slate-500">
                        {tuningData?.active_model
                          ? fmtTemplate(t.tuning.modelContextActive, {
                              name: tuningData.active_model,
                            })
                          : fmtTemplate(t.tuning.modelContextRef, {
                              name: tuningData?.estimated_for_model ?? 'Qwen3-8B',
                            })}
                      </div>
                    </div>
                  </div>
                  {fit && <FitBadge tier={fit.fit_tier} vramMib={fit.estimated_vram_mib} />}
                </div>

                {/* Segmented Visual VRAM Bar */}
                <div>
                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-600">
                    <span>
                      {typeof fit?.estimated_vram_mib === 'number'
                        ? `${Math.round(fit.estimated_vram_mib)} MiB`
                        : '—'}
                    </span>
                    <span>
                      {hasVramBar ? `${Math.round(totalVramMib)} MiB Total` : 'CPU / Unified'}
                    </span>
                  </div>
                  <div className="mt-1.5 h-3.5 w-full overflow-hidden rounded-full bg-slate-900/8 p-0.5">
                    <div className="flex h-full w-full overflow-hidden rounded-full">
                      {weightsPct > 0 && (
                        <div
                          className="h-full bg-gradient-to-r from-[#0A84FF] to-[#38BDF8] transition-all duration-300"
                          style={{ width: `${weightsPct}%` }}
                        />
                      )}
                      {kvPct > 0 && (
                        <div
                          className="h-full bg-gradient-to-r from-[#6366F1] to-[#8B5CF6] transition-all duration-300"
                          style={{ width: `${kvPct}%` }}
                        />
                      )}
                      {overheadPct > 0 && (
                        <div
                          className="h-full bg-amber-400/85 transition-all duration-300"
                          style={{ width: `${overheadPct}%` }}
                        />
                      )}
                    </div>
                  </div>
                </div>

                {/* Plain-Language Fit Verdict */}
                <div className={`rounded-2xl border px-3.5 py-2.5 text-xs leading-relaxed ${verdictBoxStyle}`}>
                  <div className="font-semibold">
                    {propose && !propose.valid
                      ? t.tuning.solverInvalid
                      : fitTier === 'red'
                        ? t.tuning.solverInvalid
                        : fitTier === 'yellow'
                          ? t.tuning.solverTight
                          : t.tuning.solverValid}
                  </div>
                  <div className="mt-0.5">{verdictText}</div>
                </div>

                {propose?.errors && propose.errors.length > 0 && (
                  <div className="space-y-1 rounded-2xl border border-rose-500/25 bg-rose-500/10 p-3 text-xs text-rose-700">
                    {propose.errors.map((e, idx) => (
                      <div key={idx}>{e}</div>
                    ))}
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-2xl border border-white/75 bg-white/55 p-3">
                    <div className="flex items-center gap-1.5 text-slate-500">
                      <span className="size-2 rounded-full bg-[#0A84FF]" />
                      <span>{t.overview.vramModelWeights}</span>
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
                      {typeof fit?.weights_mib === 'number' ? `${Math.round(fit.weights_mib)} MiB` : '—'}
                    </div>
                  </div>
                  <div className="rounded-2xl border border-white/75 bg-white/55 p-3">
                    <div className="flex items-center gap-1.5 text-slate-500">
                      <span className="size-2 rounded-full bg-[#6366F1]" />
                      <span>{t.overview.vramKvCache}</span>
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
                      {typeof fit?.kv_cache_mib === 'number' ? `${Math.round(fit.kv_cache_mib)} MiB` : '—'}
                    </div>
                  </div>
                  <div className="rounded-2xl border border-white/75 bg-white/55 p-3">
                    <div className="flex items-center gap-1.5 text-slate-500">
                      <span className="size-2 rounded-full bg-amber-400" />
                      <span>{t.overview.vramOverhead}</span>
                    </div>
                    <div className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
                      {typeof fit?.overhead_mib === 'number' ? `${Math.round(fit.overhead_mib)} MiB` : '—'}
                    </div>
                  </div>
                  <div className="rounded-2xl border border-white/75 bg-white/55 p-3">
                    <div className="text-slate-500">{t.overview.vramFree}</div>
                    <div className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
                      {typeof fit?.headroom_mib === 'number' ? `${Math.round(fit.headroom_mib)} MiB` : '—'}
                    </div>
                  </div>
                </div>

                {typeof fit?.estimated_ram_mib === 'number' &&
                  (memoryBasis !== 'vram' || fit.estimated_ram_mib > 2048) && (
                    <div className="flex items-center justify-between rounded-2xl border border-white/75 bg-white/55 px-3.5 py-2.5 text-xs">
                      <span className="text-slate-600">{t.tuning.ramUsageLabel}</span>
                      <span className="font-mono font-semibold text-slate-900 tabular-nums">
                        {(fit.estimated_ram_mib / 1024).toFixed(1)} GB
                        {hwRam > 0 ? ` / ${Math.round(hwRam / 1024)} GB` : ''}
                      </span>
                    </div>
                  )}

                {propose?.diff && Object.keys(propose.diff).length > 0 && (
                  <div className="rounded-2xl border border-white/75 bg-white/55 p-3.5 text-xs">
                    <div className="mb-2 font-semibold text-slate-700">{t.tuning.diffTitle}</div>
                    <div className="space-y-1 font-mono text-[11px]">
                      {Object.entries(propose.diff).map(([k, v]) => (
                        <div key={k} className="flex items-center justify-between gap-2">
                          <span className="text-slate-600">{k}</span>
                          <span>
                            <span className="text-slate-400">{String(v.from)}</span> →{' '}
                            <span className="font-semibold text-[#0A84FF]">{String(v.to)}</span>
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </GlassCard>
          )}
        </div>
      )}

      {/* Row 3: Benchmark Lab + MCP Quick-Connect */}
      <div className="grid gap-4 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-7">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <CategoryIcon category="benchmark" size={30} />
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  {t.tuning.benchmarkTitle}
                </h2>
                <p className="text-xs text-slate-500">{t.tuning.benchmarkDesc}</p>
              </div>
            </div>

            {runs.length > 0 && (
              <GlassButton
                size="sm"
                icon={<HugeiconsIcon icon={Delete02Icon} />}
                iconPosition="start"
                onClick={handleClearBenchmarks}
                disabled={clearingBench}
              >
                {t.tuning.clearBenchmarks}
              </GlassButton>
            )}
          </div>

          <div className="mt-4 flex flex-wrap items-end justify-between gap-3">
            <div className="flex flex-wrap items-end gap-3">
              <div className="flex flex-col gap-1">
                <span className="text-[11px] font-semibold text-slate-500">
                  {t.tuning.promptTokens}
                </span>
                <GlassInput
                  type="number"
                  size="sm"
                  value={String(promptTokens)}
                  onValueChange={(v) => setPromptTokens(Math.max(32, Number(v) || 512))}
                  className="w-28"
                  clearable={false}
                  aria-label={t.tuning.promptTokens}
                />
              </div>

              <div className="flex flex-col gap-1">
                <span className="text-[11px] font-semibold text-slate-500">
                  {t.tuning.maxTokens}
                </span>
                <GlassInput
                  type="number"
                  size="sm"
                  value={String(maxTokens)}
                  onValueChange={(v) => setMaxTokens(Math.max(16, Number(v) || 128))}
                  className="w-28"
                  clearable={false}
                  aria-label={t.tuning.maxTokens}
                />
              </div>

              <div className="flex flex-wrap gap-1.5 pb-1">
                {[
                  { label: t.tuning.presetQuick, p: 256, m: 64 },
                  { label: t.tuning.presetStd, p: 512, m: 128 },
                  { label: t.tuning.presetLongBench, p: 2048, m: 256 },
                ].map((bp) => (
                  <button
                    key={bp.label}
                    type="button"
                    onClick={() => {
                      setPromptTokens(bp.p)
                      setMaxTokens(bp.m)
                    }}
                    className="cursor-pointer rounded-full border border-slate-900/10 bg-white/80 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:border-[#0A84FF] hover:text-[#0A84FF]"
                  >
                    {bp.label}
                  </button>
                ))}
              </div>
            </div>

            <GlassButton
              size="sm"
              material="tinted"
              className="bg-[#0A84FF] text-white"
              onClick={handleRunBenchmark}
              disabled={!engineRunning || benching}
            >
              {benching ? t.common.loading : t.tuning.runBenchmark}
            </GlassButton>
          </div>

          <div className="mt-4 space-y-2.5">
            {runs.length === 0 ? (
              <div className="rounded-2xl border border-white/70 bg-white/45 p-6 text-center text-xs text-slate-500">
                {t.common.noData}
              </div>
            ) : (
              runs.slice(0, 6).map((r, idx) => {
                const tg = r.tg_tps ?? 0
                const failed = r.status === 'error' || tg <= 0
                const pct = failed ? 0 : Math.min(100, (tg / maxBenchmarkTps) * 100)
                return (
                  <div
                    key={r.id ?? idx}
                    className="rounded-2xl border border-white/75 bg-white/55 p-3.5 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 font-semibold text-slate-900">
                        <span>
                          {r.model ?? 'Active Model'}{' '}
                          <span className="font-normal text-slate-500">
                            {r.engine ? `· ${r.engine}` : ''}
                          </span>
                        </span>
                        {failed && <StatusPill tone="rose">{t.tuning.benchFailedTag}</StatusPill>}
                      </div>
                      <div className="flex items-center gap-3 font-mono text-[11px] font-semibold tabular-nums">
                        {typeof r.pp_tps === 'number' && (
                          <span className="text-indigo-600">PP {r.pp_tps.toFixed(1)} tok/s</span>
                        )}
                        <span className={failed ? 'text-slate-400' : 'text-[#0A84FF]'}>
                          TG {tg.toFixed(1)} tok/s
                        </span>
                        {typeof r.ttft_ms === 'number' && (
                          <span className="text-slate-600">TTFT {Math.round(r.ttft_ms)} ms</span>
                        )}
                      </div>
                    </div>
                    <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-900/8">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-[#0A84FF] to-[#6366F1] transition-all duration-500"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                )
              })
            )}
          </div>
        </GlassCard>

        <GlassCard className="p-6 lg:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <CategoryIcon category="mcp" size={30} />
              <div>
                <h2 className="text-base font-semibold text-slate-900">{t.tuning.mcpTitle}</h2>
                <p className="text-xs text-slate-500">{t.tuning.mcpDesc}</p>
              </div>
            </div>
            <CopySnippetButton text={mcpSnippet} />
          </div>

          <pre className="as-code-dark mt-4 max-h-60 overflow-auto rounded-2xl border border-slate-900/10 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-sky-100">
            {mcpSnippet}
          </pre>
        </GlassCard>
      </div>
    </div>
  )
}
