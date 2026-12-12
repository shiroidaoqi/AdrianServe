import { useEffect, useRef, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Activity01Icon,
  CheckmarkCircle02Icon,
  AlertCircleIcon,
  PlayIcon,
  Settings02Icon,
} from '@hugeicons/core-free-icons'

import { api, ApiError } from '@/api/client'
import type {
  ByoEndpoint,
  EngineInfo,
  ModelCatalogItem,
  LocalModelItem,
  SelfTestResponse,
  StatusResponse,
} from '@/api/types'
import { CategoryIcon } from '@/components/CategoryIcons'
import { MiniSparkline } from '@/components/Charts'
import { AppleSwitch, GlassSelect, StatusPill } from '@/components/GlassUIHelpers'
import { GlassActionButton } from '@/components/liquid-glass/glass-action-button'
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
import { GlassSlideToConfirm } from '@/components/liquid-glass/glass-slide-to-confirm'
import { toast } from '@/components/liquid-glass/glass-toast'
import { fmtTemplate, useI18n } from '@/i18n'

export function OverviewTab({
  status,
  engines,
  catalog: _catalog,
  localModels,
  byoEndpoints = [],
  onRefresh,
  onJumpToTickets,
  onOpenModels,
}: {
  status: StatusResponse
  engines: EngineInfo[]
  catalog?: ModelCatalogItem[]
  localModels: LocalModelItem[]
  byoEndpoints?: ByoEndpoint[]
  onRefresh: () => Promise<void> | void
  onJumpToTickets: () => void
  onOpenModels?: () => void
}) {
  const { t } = useI18n()

  // Hot switch state
  const [selectedEngine, setSelectedEngine] = useState(status.active_engine ?? '')
  const [selectedModel, setSelectedModel] = useState(status.active_model ?? '')
  const [selectedQuant, setSelectedQuant] = useState(status.active_quant ?? '')

  // Idle unload slider
  const [idleMinutes, setIdleMinutes] = useState<number>(
    status.lifecycle?.idle_unload_minutes ?? 15,
  )
  const [savingIdle, setSavingIdle] = useState(false)

  // Diagnostics dialog
  const [diagOpen, setDiagOpen] = useState(false)
  const [probeInference, setProbeInference] = useState(false)
  const [runningTest, setRunningTest] = useState(false)
  const [testResult, setTestResult] = useState<SelfTestResponse | null>(null)
  const runningTestRef = useRef(false)
  const lastTestAtRef = useRef(0)

  useEffect(() => {
    if (status.active_engine && !selectedEngine) setSelectedEngine(status.active_engine)
    if (status.active_model && !selectedModel) setSelectedModel(status.active_model)
  }, [status.active_engine, status.active_model, selectedEngine, selectedModel])

  useEffect(() => {
    setIdleMinutes(status.lifecycle?.idle_unload_minutes ?? 15)
  }, [status.lifecycle?.idle_unload_minutes])

  const gpu = status.gpu_metrics
  const hw = status.hardware
  const vramTotal = Math.max(
    1,
    gpu?.vram_total_mib ?? hw?.vram_total_mib ?? 0,
  )
  const hasVram = (gpu?.vram_total_mib ?? hw?.vram_total_mib ?? 0) > 0
  const vramUsed = Math.max(0, gpu?.vram_used_mib ?? 0)
  const weightsMib = Math.max(0, gpu?.weights_mib ?? 0)
  const kvMib = Math.max(0, gpu?.kv_cache_mib ?? 0)
  const rawOverheadMib = Math.max(0, gpu?.overhead_mib ?? 0)
  const overheadMib = Math.max(
    rawOverheadMib,
    Math.max(0, vramUsed - weightsMib - kvMib),
  )

  const weightsPct = hasVram ? Math.min(100, (weightsMib / vramTotal) * 100) : 0
  const kvPct = hasVram ? Math.min(100 - weightsPct, (kvMib / vramTotal) * 100) : 0
  const overheadPct = hasVram
    ? Math.min(100 - weightsPct - kvPct, (overheadMib / vramTotal) * 100)
    : 0
  const totalPct = hasVram ? Math.min(100, (vramUsed / vramTotal) * 100) : 0

  const sparkSeries = gpu?.tps_history ?? []
  const currentTps = gpu?.current_tps ?? (sparkSeries.length > 0 ? sparkSeries[sparkSeries.length - 1] : 0)

  const gameLocked = Boolean(status.lifecycle?.game_mode_locked)
  const isRunning =
    status.lifecycle?.engine_state === 'running' && Boolean(status.active_model)
  const healthy = status.system_health?.healthy !== false
  const pendingTickets = status.pending_tickets_count ?? 0

  const selectedEngineInfo = engines.find((e) => e.id === selectedEngine)
  const isTagOrApiEngine =
    selectedEngine === 'ollama' ||
    selectedEngine === 'byo' ||
    (Boolean(selectedEngineInfo?.custom) && selectedEngineInfo?.kind === 'openai_endpoint')

  const engineOptions = engines.map((eng) => ({
    value: eng.id,
    label: eng.display_name,
    badge: eng.installed ? t.common.installed : t.common.notInstalled,
    disabled: !eng.supported,
  }))

  const localModelOptions: Array<{ value: string; label: string; badge?: string }> = []
  const seenModelIds = new Set<string>()
  for (const m of localModels) {
    if (!seenModelIds.has(m.id)) {
      seenModelIds.add(m.id)
      localModelOptions.push({
        value: m.id,
        label: m.name ?? m.id,
        badge: m.quant || m.format,
      })
    }
  }
  for (const ep of byoEndpoints) {
    if (!seenModelIds.has(ep.id)) {
      seenModelIds.add(ep.id)
      localModelOptions.push({
        value: ep.id,
        label: `${ep.name || ep.id} (API)`,
        badge: 'BYO',
      })
    }
  }
  for (const eng of engines) {
    if (
      eng.custom &&
      eng.kind === 'openai_endpoint' &&
      eng.default_model &&
      !seenModelIds.has(eng.default_model)
    ) {
      seenModelIds.add(eng.default_model)
      localModelOptions.push({
        value: eng.default_model,
        label: `${eng.default_model} (${eng.display_name})`,
        badge: 'API',
      })
    }
  }

  const handleHotSwitch = async () => {
    const engineId = selectedEngine || engines.find((e) => e.installed)?.id || engines[0]?.id
    if (!engineId || !selectedModel) {
      toast.warning('Select both an engine and a model')
      throw new Error('Missing engine or model')
    }
    try {
      await api.activateEngine(engineId, {
        model_id: selectedModel,
        quant: selectedQuant.trim() || undefined,
      })
      toast.success(`${engineId} → ${selectedModel}`)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Activation failed')
      throw err
    }
  }

  const handleSaveIdle = async () => {
    setSavingIdle(true)
    try {
      await api.setIdleUnload(idleMinutes)
      toast.success(
        idleMinutes === 0
          ? t.overview.idleUnloadOff
          : fmtTemplate(t.overview.idleUnloadMins, { m: idleMinutes }),
      )
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to update idle timeout')
    } finally {
      setSavingIdle(false)
    }
  }

  const handleGameModeSlide = async () => {
    try {
      await api.setGameMode(!gameLocked)
      toast.success(!gameLocked ? t.overview.lockedDone : t.overview.unlockedDone)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to toggle Game Mode')
      throw err
    }
  }

  const handleRunDiagnostics = async () => {
    const now = Date.now()
    if (runningTestRef.current || now - lastTestAtRef.current < 350) return
    runningTestRef.current = true
    lastTestAtRef.current = now
    setRunningTest(true)
    try {
      const res = await api.runSelfTest(probeInference)
      setTestResult(res)
      if (res.ok) toast.success(t.overview.guardianHealthy)
      else toast.warning(t.overview.guardianAttention)
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Self-test failed')
    } finally {
      runningTestRef.current = false
      setRunningTest(false)
    }
  }

  return (
    <div className="space-y-5">
      {pendingTickets > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-500/30 bg-amber-50/85 px-4 py-3 text-sm text-amber-900 shadow-xs backdrop-blur-md">
          <div className="flex items-center gap-2.5 font-medium">
            <HugeiconsIcon icon={AlertCircleIcon} className="size-4 shrink-0 text-amber-600" />
            <span>{fmtTemplate(t.overview.pendingTicketsNotice, { n: pendingTickets })}</span>
          </div>
          <GlassButton size="sm" onClick={onJumpToTickets}>
            {t.common.approve} / {t.common.reject}
          </GlassButton>
        </div>
      )}

      {/* 4 Hero GlassCards */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <GlassCard className="p-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
                {t.overview.heroEngine}
              </div>
              <div className="mt-2 text-lg font-semibold tracking-tight text-slate-900">
                {isRunning
                  ? status.active_engine
                  : status.active_engine ?? t.overview.notDeployed}
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-1.5">
                <StatusPill tone={gameLocked ? 'amber' : isRunning ? 'emerald' : 'neutral'}>
                  {gameLocked
                    ? t.overview.lockedDone
                    : isRunning
                      ? t.common.running
                      : t.common.idle}
                </StatusPill>
                {hw?.recommended_backend && (
                  <StatusPill tone="blue">{hw.recommended_backend}</StatusPill>
                )}
              </div>
            </div>
            <CategoryIcon category="engine" size={34} />
          </div>
        </GlassCard>

        <GlassCard className="p-5">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
                {t.overview.heroModel}
              </div>
              <div className="mt-2 truncate text-lg font-semibold tracking-tight text-slate-900">
                {isRunning && status.active_model ? status.active_model : t.topbar.engineIdle}
              </div>
              <div className="mt-2 flex items-center gap-2 text-xs text-slate-500">
                {isRunning && status.active_quant && (
                  <StatusPill>{status.active_quant}</StatusPill>
                )}
                {isRunning && typeof status.tuning?.ctx_size === 'number' && (
                  <span className="font-mono tabular-nums">ctx {status.tuning.ctx_size}</span>
                )}
              </div>
            </div>
            <CategoryIcon category="vram" size={34} />
          </div>
        </GlassCard>

        <GlassCard className="p-5">
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
                {t.overview.heroThroughput}
              </div>
              <div className="mt-2 flex items-baseline gap-1.5">
                <span className="text-2xl font-semibold tracking-tight text-slate-900 tabular-nums">
                  {Number.isFinite(currentTps) ? currentTps.toFixed(1) : '0.0'}
                </span>
                <span className="text-xs font-semibold text-slate-500">tok/s</span>
              </div>
            </div>
            <CategoryIcon category="benchmark" size={34} />
          </div>
          <div className="mt-2 flex items-center justify-end">
            <MiniSparkline values={sparkSeries} width={150} height={34} />
          </div>
        </GlassCard>

        <GlassCard className="p-5">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
                {t.overview.heroGpu}
              </div>
              <div className="mt-2 truncate text-sm font-semibold text-slate-900">
                {gpu?.name ?? hw?.gpu_name ?? 'Accelerator'}
              </div>
              <div className="mt-2.5 grid grid-cols-3 gap-2 text-xs">
                <div>
                  <div className="text-[10px] text-slate-400">{t.overview.tempLabel}</div>
                  <div className="font-mono font-semibold text-slate-800 tabular-nums">
                    {typeof gpu?.temp_c === 'number' ? `${gpu.temp_c}°C` : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-400">{t.overview.powerLabel}</div>
                  <div className="font-mono font-semibold text-slate-800 tabular-nums">
                    {typeof gpu?.power_w === 'number' ? `${Math.round(gpu.power_w)}W` : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] text-slate-400">{t.overview.utilLabel}</div>
                  <div className="font-mono font-semibold text-slate-800 tabular-nums">
                    {typeof gpu?.utilization_pct === 'number' ? `${Math.round(gpu.utilization_pct)}%` : '—'}
                  </div>
                </div>
              </div>
            </div>
            <CategoryIcon category="gpu" size={34} />
          </div>
        </GlassCard>
      </div>

      {/* Middle Row: VRAM Fuel Gauge + System Guardian */}
      <div className="grid gap-4 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <CategoryIcon category="vram" size={30} />
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  {t.overview.vramGaugeTitle}
                </h2>
                <p className="text-xs text-slate-500">
                  {hasVram
                    ? `${Math.round(vramUsed)} / ${Math.round(vramTotal)} MiB (${totalPct.toFixed(0)}%)`
                    : 'Unified / Telemetry pending'}
                </p>
              </div>
            </div>
            <div className="font-mono text-xs font-semibold text-slate-700 tabular-nums">
              {t.overview.vramFree}:{' '}
              {hasVram ? `${Math.max(0, Math.round(vramTotal - vramUsed))} MiB` : '—'}
            </div>
          </div>

          {/* Segmented Fuel Bar */}
          <div className="mt-4 h-4 w-full overflow-hidden rounded-full bg-slate-900/8 p-0.5">
            <div className="flex h-full w-full overflow-hidden rounded-full">
              {weightsPct > 0 && (
                <div
                  className="h-full bg-gradient-to-r from-[#0A84FF] to-[#38BDF8] transition-all duration-500"
                  style={{ width: `${weightsPct}%` }}
                  title={`${t.overview.vramModelWeights}: ${Math.round(weightsMib)} MiB`}
                />
              )}
              {kvPct > 0 && (
                <div
                  className="h-full bg-gradient-to-r from-[#6366F1] to-[#8B5CF6] transition-all duration-500"
                  style={{ width: `${kvPct}%` }}
                  title={`${t.overview.vramKvCache}: ${Math.round(kvMib)} MiB`}
                />
              )}
              {overheadPct > 0 && (
                <div
                  className="h-full bg-amber-400/85 transition-all duration-500"
                  style={{ width: `${overheadPct}%` }}
                  title={`${t.overview.vramOverhead}: ${Math.round(overheadMib)} MiB`}
                />
              )}
            </div>
          </div>

          <div className="mt-4 grid grid-cols-3 gap-3 text-xs">
            <div className="rounded-2xl border border-white/70 bg-white/50 p-3">
              <div className="flex items-center gap-1.5 text-slate-500">
                <span className="size-2 rounded-full bg-[#0A84FF]" />
                <span>{t.overview.vramModelWeights}</span>
              </div>
              <div className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
                {Math.round(weightsMib)} MiB
              </div>
            </div>
            <div className="rounded-2xl border border-white/70 bg-white/50 p-3">
              <div className="flex items-center gap-1.5 text-slate-500">
                <span className="size-2 rounded-full bg-[#6366F1]" />
                <span>{t.overview.vramKvCache}</span>
              </div>
              <div className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
                {Math.round(kvMib)} MiB
              </div>
            </div>
            <div className="rounded-2xl border border-white/70 bg-white/50 p-3">
              <div className="flex items-center gap-1.5 text-slate-500">
                <span className="size-2 rounded-full bg-amber-400" />
                <span>{isRunning ? t.overview.vramOverhead : t.overview.vramHostUsage}</span>
              </div>
              <div className="mt-1 font-mono text-sm font-semibold text-slate-900 tabular-nums">
                {Math.round(overheadMib)} MiB
              </div>
            </div>
          </div>
        </GlassCard>

        <GlassCard className="flex flex-col justify-between p-6 lg:col-span-5">
          <div>
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <CategoryIcon category="shield" size={30} />
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    {t.overview.guardianTitle}
                  </h2>
                  <p className="text-xs text-slate-500">
                    {healthy ? t.overview.guardianHealthy : t.overview.guardianAttention}
                  </p>
                </div>
              </div>
              <StatusPill tone={healthy ? 'emerald' : 'amber'}>
                {healthy ? t.common.ready : t.overview.guardianAttention}
              </StatusPill>
            </div>

            <div className="mt-4 space-y-2">
              {(status.system_health?.warnings ?? []).length > 0 ? (
                status.system_health?.warnings?.map((w, i) => (
                  <div
                    key={i}
                    className="rounded-xl border border-amber-500/20 bg-amber-50/70 px-3 py-2 text-xs text-amber-800"
                  >
                    {w}
                  </div>
                ))
              ) : (
                <div className="rounded-2xl border border-white/70 bg-white/50 px-3.5 py-3 text-xs text-slate-600">
                  <div className="flex items-center gap-2 font-medium text-emerald-700">
                    <HugeiconsIcon icon={CheckmarkCircle02Icon} className="size-4" />
                    <span>{t.overview.guardianHealthy}</span>
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="mt-4 flex justify-end">
            <GlassDialog open={diagOpen} onOpenChange={setDiagOpen}>
              <GlassDialogTrigger
                icon={<HugeiconsIcon icon={Activity01Icon} />}
                iconPosition="start"
              >
                {t.overview.runDiagnostics}
              </GlassDialogTrigger>
              <GlassDialogContent>
                <GlassDialogIcon>
                  <HugeiconsIcon icon={Activity01Icon} className="text-[#0A84FF]" />
                </GlassDialogIcon>
                <GlassDialogTitle>{t.overview.diagnosticsTitle}</GlassDialogTitle>
                <GlassDialogDescription>
                  {t.overview.diagnosticsDesc}
                </GlassDialogDescription>

                <div className="min-h-0 space-y-3 overflow-y-auto pr-1">
                  <div className="flex items-center justify-between rounded-2xl border border-slate-900/8 bg-white/55 px-3.5 py-2.5">
                    <span className="text-xs font-medium text-slate-800">
                      {t.overview.probeInference}
                    </span>
                    <AppleSwitch
                      checked={probeInference}
                      onChange={setProbeInference}
                      label={t.overview.probeInference}
                    />
                  </div>

                  {testResult && (
                    <div className="space-y-2 rounded-2xl border border-slate-900/8 bg-white/60 p-3">
                      {testResult.checks.map((chk, idx) => (
                        <div
                          key={idx}
                          className="flex items-start justify-between gap-2 text-xs"
                        >
                          <div className="flex items-center gap-1.5 font-medium text-slate-800">
                            <span
                              className={`size-2 rounded-full ${
                                chk.ok ? 'bg-emerald-500' : 'bg-rose-500'
                              }`}
                            />
                            <span>{chk.name}</span>
                          </div>
                          <span className="text-right text-[11px] text-slate-500">
                            {chk.detail ?? (chk.ok ? 'OK' : 'FAIL')}
                          </span>
                        </div>
                      ))}
                      {testResult.probe && (
                        <div className="mt-2 border-t border-slate-900/8 pt-2 text-[11px] text-slate-600">
                          <div className="font-semibold text-slate-800">
                            Probe: {testResult.probe.ok ? 'OK' : 'Failed'}
                            {typeof testResult.probe.latency_ms === 'number' &&
                              ` · ${Math.round(testResult.probe.latency_ms)} ms`}
                          </div>
                          {testResult.probe.response && (
                            <p className="mt-1 line-clamp-3 font-mono text-[11px] text-slate-600">
                              {testResult.probe.response}
                            </p>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                <GlassDialogFooter>
                  <GlassDialogClose>{t.common.close}</GlassDialogClose>
                  <GlassButton
                    material="tinted"
                    pull={false}
                    aria-label={t.overview.runTestBtn}
                    className="h-12 rounded-full bg-[#0088ff] px-5 text-[15px] font-semibold text-white"
                    onClick={handleRunDiagnostics}
                    disabled={runningTest}
                  >
                    {runningTest ? t.common.loading : t.overview.runTestBtn}
                  </GlassButton>
                </GlassDialogFooter>
              </GlassDialogContent>
            </GlassDialog>
          </div>
        </GlassCard>
      </div>

      {/* Bottom Row: Hot Switch + Lifecycle & Game Mode SlideToConfirm */}
      <div className="grid gap-4 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-6">
          <div className="flex items-center gap-2.5">
            <CategoryIcon category="tuning" size={30} />
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                {t.overview.hotSwitchTitle}
              </h2>
              <p className="text-xs text-slate-500">{t.overview.hotSwitchDesc}</p>
            </div>
          </div>

          <div className="mt-5 grid gap-3 sm:grid-cols-3">
            <div className="flex flex-col gap-1">
              <span className="text-[11px] font-semibold text-slate-500 uppercase">
                {t.overview.selectEngine}
              </span>
              <GlassSelect
                size="md"
                value={selectedEngine}
                onValueChange={(nextEng) => {
                  setSelectedEngine(nextEng)
                  const info = engines.find((e) => e.id === nextEng)
                  if (info?.custom && info.kind === 'openai_endpoint' && info.default_model) {
                    setSelectedModel(info.default_model)
                  }
                }}
                options={engineOptions}
                placeholder="—"
                ariaLabel={t.overview.selectEngine}
              />
            </div>

            <div className="flex flex-col gap-1 sm:col-span-2">
              <span className="text-[11px] font-semibold text-slate-500 uppercase">
                {t.overview.selectModel}
              </span>
              {isTagOrApiEngine && (selectedEngine === 'ollama' || localModelOptions.length === 0) ? (
                <GlassInput
                  size="md"
                  value={selectedModel}
                  onValueChange={setSelectedModel}
                  placeholder={t.overview.remoteModelPlaceholder}
                  className="w-full"
                />
              ) : (
                <GlassSelect
                  size="md"
                  value={selectedModel}
                  onValueChange={setSelectedModel}
                  options={localModelOptions}
                  placeholder={
                    localModelOptions.length === 0 ? t.overview.noLocalModelsHint : '—'
                  }
                  disabled={localModelOptions.length === 0}
                  ariaLabel={t.overview.selectModel}
                />
              )}
            </div>
          </div>

          {!isTagOrApiEngine && localModelOptions.length === 0 && onOpenModels && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-900/8 bg-white/55 px-3.5 py-2.5 text-xs text-slate-600">
              <span>{t.overview.noLocalModelsHint}</span>
              <GlassButton size="sm" onClick={onOpenModels}>
                {t.overview.goToModels}
              </GlassButton>
            </div>
          )}

          <div className="mt-3 flex flex-wrap items-end justify-between gap-3">
            <label className="flex flex-col gap-1">
              <span className="text-[11px] font-semibold text-slate-500 uppercase">
                {t.overview.selectQuant}
              </span>
              <GlassInput
                size="md"
                value={selectedQuant}
                onValueChange={setSelectedQuant}
                placeholder="Q4_K_M"
                className="w-44"
              />
            </label>

            <GlassActionButton
              material="tinted"
              className="bg-[#0A84FF] text-white"
              icon={<HugeiconsIcon icon={PlayIcon} />}
              pendingLabel={t.common.loading}
              successLabel={t.common.ready}
              onAction={handleHotSwitch}
            >
              {t.overview.switchNow}
            </GlassActionButton>
          </div>
        </GlassCard>

        <GlassCard className="flex flex-col justify-between p-6 lg:col-span-6">
          <div>
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <CategoryIcon category="game" size={30} />
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    {t.overview.lifecycleTitle}
                  </h2>
                  <p className="text-xs text-slate-500">
                    {typeof status.lifecycle?.idle_seconds === 'number'
                      ? fmtTemplate(t.overview.idleElapsed, {
                          s: Math.round(status.lifecycle.idle_seconds),
                        })
                      : t.overview.idleUnloadLabel}
                  </p>
                </div>
              </div>
              <StatusPill tone={gameLocked ? 'rose' : 'neutral'}>
                {gameLocked ? t.overview.lockedDone : t.common.ready}
              </StatusPill>
            </div>

            {/* Idle Auto-Unload Slider */}
            <div className="mt-5 rounded-2xl border border-white/75 bg-white/50 p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-700">
                  {t.overview.idleUnloadLabel}
                </span>
                <span className="font-mono text-xs font-semibold text-[#0A84FF] tabular-nums">
                  {idleMinutes === 0
                    ? t.overview.idleUnloadOff
                    : fmtTemplate(t.overview.idleUnloadMins, { m: idleMinutes })}
                </span>
              </div>
              <div className="mt-3 flex items-center gap-3">
                <input
                  type="range"
                  min={0}
                  max={120}
                  step={5}
                  value={idleMinutes}
                  onChange={(e) => setIdleMinutes(Number(e.target.value))}
                  className="as-slider flex-1"
                  aria-label={t.overview.idleUnloadLabel}
                />
                <GlassButton
                  size="sm"
                  onClick={handleSaveIdle}
                  disabled={savingIdle}
                  icon={<HugeiconsIcon icon={Settings02Icon} />}
                  iconPosition="start"
                >
                  {t.overview.applyIdle}
                </GlassButton>
              </div>
            </div>
          </div>

          {/* Game Mode Slide To Confirm (shimmer={false} hint={false} to avoid red edge pulse) */}
          <div className="mt-4 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-800">{t.overview.gameModeTitle}</span>
              <span className="text-slate-500">
                {gameLocked
                  ? t.overview.gameModeDescLocked
                  : t.overview.gameModeDescUnlocked}
              </span>
            </div>
            <GlassSlideToConfirm
              shimmer={false}
              hint={false}
              size="md"
              resetAfter={1200}
              fillClassName={
                gameLocked
                  ? 'bg-emerald-500 text-white'
                  : 'bg-gradient-to-r from-pink-500 to-rose-500 text-white'
              }
              pendingLabel={t.overview.locking}
              successLabel={gameLocked ? t.overview.unlockedDone : t.overview.lockedDone}
              onConfirm={handleGameModeSlide}
              className="w-full"
            >
              {gameLocked ? t.overview.slideToUnlock : t.overview.slideToLock}
            </GlassSlideToConfirm>
          </div>
        </GlassCard>
      </div>
    </div>
  )
}
