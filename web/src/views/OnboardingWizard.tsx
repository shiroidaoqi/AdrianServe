import { useEffect, useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  ArrowLeft02Icon,
  ArrowRight02Icon,
  CheckmarkCircle02Icon,
  FolderSearchIcon,
  Rocket01Icon,
} from '@hugeicons/core-free-icons'

import { api, ApiError } from '@/api/client'
import type {
  EngineInfo,
  EngineInstallJob,
  LocalModelItem,
  ModelCatalogItem,
  ProposeTuningResponse,
  StatusResponse,
  TuningParams,
  TuningResponse,
} from '@/api/types'
import { BrandMark } from '@/components/BrandMark'
import { CategoryIcon } from '@/components/CategoryIcons'
import { EngineInstallProgress } from '@/components/EngineInstallProgress'
import { CopySnippetButton, FitBadge, GlassSelect, StatusPill } from '@/components/GlassUIHelpers'
import { GlassActionButton } from '@/components/liquid-glass/glass-action-button'
import { GlassButton } from '@/components/liquid-glass/glass-button'
import { GlassCard } from '@/components/liquid-glass/glass-card'
import { GlassInput } from '@/components/liquid-glass/glass-input'
import { GlassTabs } from '@/components/liquid-glass/glass-tabs'
import { toast } from '@/components/liquid-glass/glass-toast'
import { fmtTemplate, useI18n } from '@/i18n'
import { buildScenarioPresets, formatCtxShort, type ScenarioKey } from '@/utils/tuningPresets'

type StepKey = 1 | 2 | 3 | 4 | 5

export function OnboardingWizard({
  status,
  isReplay = false,
  onCompleted,
}: {
  status: StatusResponse
  isReplay?: boolean
  onCompleted: () => Promise<void> | void
}) {
  const { lang, toggleLang, t } = useI18n()
  const [step, setStep] = useState<StepKey>(1)

  const [mirrorRegion, setMirrorRegion] = useState<'auto' | 'global' | 'cn'>('auto')
  const [downloadConnections, setDownloadConnections] = useState<number>(6)
  const [githubMirror, setGithubMirror] = useState<string>('')
  const [probingSources, setProbingSources] = useState(false)
  const [latencies, setLatencies] = useState<Record<string, number | null> | null>(null)
  const [modelsDir, setModelsDir] = useState(status.models_dir ?? '')
  const [scanSummary, setScanSummary] = useState<string | null>(null)
  const [scanning, setScanning] = useState(false)

  const [engines, setEngines] = useState<EngineInfo[]>([])
  const [installingEngine, setInstallingEngine] = useState<string | null>(null)
  const [engineScanDir, setEngineScanDir] = useState('')
  const [scanningEngines, setScanningEngines] = useState(false)
  const [engineScanSummary, setEngineScanSummary] = useState<string | null>(null)
  const [catalog, setCatalog] = useState<ModelCatalogItem[]>([])
  const [localModels, setLocalModels] = useState<LocalModelItem[]>([])
  const [selectedEngine, setSelectedEngine] = useState<string>(status.active_engine ?? '')
  const [selectedModel, setSelectedModel] = useState<string>('')
  const [quant, setQuant] = useState<string>('Q4_K_M')

  const [tuningData, setTuningData] = useState<TuningResponse | null>(null)
  const [selectedPreset, setSelectedPreset] = useState<ScenarioKey>('smart')
  const [previewFit, setPreviewFit] = useState<ProposeTuningResponse['preview_fit'] | null>(null)

  const [listenHost, setListenHost] = useState<'127.0.0.1' | '0.0.0.0'>(
    status.listen_host === '0.0.0.0' ? '0.0.0.0' : '127.0.0.1',
  )
  const [authMode, setAuthMode] = useState<'none' | 'password'>(
    status.auth_mode === 'password' ? 'password' : 'none',
  )
  const [password, setPassword] = useState('')
  const [skipping, setSkipping] = useState(false)

  const refreshSetupData = async () => {
    const [engRes, modRes, tunRes, dlRes] = await Promise.all([
      api.getEngines().catch(() => null),
      api.getModels().catch(() => null),
      api.getTuning().catch(() => null),
      api.getDownloadSettings().catch(() => null),
    ])
    if (dlRes) {
      if (dlRes.mirror_region === 'auto' || dlRes.mirror_region === 'global' || dlRes.mirror_region === 'cn') {
        setMirrorRegion(dlRes.mirror_region)
      }
      if (typeof dlRes.download_connections === 'number') {
        setDownloadConnections(dlRes.download_connections)
      }
      if (typeof dlRes.github_mirror === 'string') {
        setGithubMirror(dlRes.github_mirror)
      }
    }
    if (engRes?.engines) {
      setEngines(engRes.engines)
      if (!selectedEngine) {
        const installedLocal = engRes.engines.find(
          (e) => e.supported && e.installed && e.id !== 'byo',
        )
        setSelectedEngine(
          installedLocal?.id ??
            engRes.recommended_engine ??
            engRes.engines.find((e) => e.supported)?.id ??
            engRes.engines[0]?.id ??
            '',
        )
      }
    }
    if (modRes?.catalog) setCatalog(modRes.catalog)
    if (modRes?.local) {
      setLocalModels(modRes.local)
      if (!selectedModel && modRes.local.length > 0) {
        setSelectedModel(modRes.local[0].id)
        if (modRes.local[0].quant) setQuant(modRes.local[0].quant)
      }
    }
    if (tunRes) {
      setTuningData(tunRes)
      if (tunRes.preview_fit) {
        setPreviewFit(tunRes.preview_fit)
      }
    }
  }

  useEffect(() => {
    void refreshSetupData()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Live SSE listener so Step 3 inline engine installation updates smoothly in real time
  useEffect(() => {
    if (typeof EventSource === 'undefined') return
    const es = new EventSource('./api/v1/events')
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as {
          type?: string
          engine_id?: string
          status?: string
        } & Partial<EngineInstallJob>
        if (msg.type === 'engine_install' && msg.engine_id) {
          const jobPatch: EngineInstallJob = {
            id: msg.id,
            kind: 'engine_install',
            engine_id: msg.engine_id,
            status: msg.status,
            stage: msg.stage,
            progress: msg.progress,
            filename: msg.filename,
            downloaded_bytes: msg.downloaded_bytes,
            total_bytes: msg.total_bytes,
            speed_bps: msg.speed_bps,
            eta_seconds: msg.eta_seconds,
            file_index: msg.file_index,
            file_count: msg.file_count,
            message: msg.message,
            error: msg.error,
          }
          const isCancelled = msg.status === 'cancelled'
          setEngines((prev) =>
            prev.map((e) =>
              e.id === msg.engine_id ? { ...e, install_job: isCancelled ? null : jobPatch } : e,
            ),
          )
          if (msg.status === 'completed') {
            toast.success(
              fmtTemplate(t.models.installCompletedToast, { name: msg.engine_id }),
            )
            void refreshSetupData()
          } else if (msg.status === 'failed') {
            toast.error(msg.error || msg.message || 'Engine install failed')
          } else if (isCancelled) {
            void refreshSetupData()
          }
        }
      } catch {
        // ignore malformed SSE frame
      }
    }
    return () => {
      es.close()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const hasRunningInstall = engines.some((e) => e.install_job?.status === 'running')
  useEffect(() => {
    if (!hasRunningInstall) return
    const timer = setInterval(() => {
      void refreshSetupData()
    }, 1500)
    return () => clearInterval(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasRunningInstall])

  useEffect(() => {
    if (!selectedEngine) return
    let cancelled = false
    api
      .getTuning(selectedEngine)
      .then((res) => {
        if (!cancelled) {
          setTuningData(res)
          if (res.preview_fit) setPreviewFit(res.preview_fit)
        }
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [selectedEngine])

  const handleProbeSources = async () => {
    setProbingSources(true)
    try {
      const res = await api.probeSources()
      setLatencies(res.latencies_ms ?? {})
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Probe failed')
    } finally {
      setProbingSources(false)
    }
  }

  const handleInstallEngineInline = async (engineId: string) => {
    setInstallingEngine(engineId)
    const optimisticJob: EngineInstallJob = {
      kind: 'engine_install',
      engine_id: engineId,
      status: 'running',
      stage: 'starting',
      progress: 2,
    }
    setEngines((prev) =>
      prev.map((e) => (e.id === engineId ? { ...e, install_job: optimisticJob } : e)),
    )
    try {
      const res = await api.installEngine(engineId)
      if (res.job) {
        setEngines((prev) =>
          prev.map((e) => (e.id === engineId ? { ...e, install_job: res.job } : e)),
        )
      }
      const label = engines.find((e) => e.id === engineId)?.display_name ?? engineId
      toast.success(fmtTemplate(t.models.installStartedToast, { name: label }))
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Engine install failed'
      setEngines((prev) =>
        prev.map((e) =>
          e.id === engineId
            ? {
                ...e,
                install_job: {
                  kind: 'engine_install',
                  engine_id: engineId,
                  status: 'failed',
                  stage: 'failed',
                  progress: 0,
                  error: msg,
                  message: msg,
                },
              }
            : e,
        ),
      )
      toast.error(msg)
    } finally {
      setInstallingEngine(null)
    }
  }

  const handleCancelEngineInline = async (engineId: string) => {
    try {
      await api.cancelEngineInstall(engineId)
      const label = engines.find((e) => e.id === engineId)?.display_name ?? engineId
      toast.info(fmtTemplate(t.models.installCancelledToast, { name: label }))
      await refreshSetupData()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Cancel failed')
    }
  }

  const handleScanLocalEnginesInline = async () => {
    setScanningEngines(true)
    try {
      const dirs = engineScanDir
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean)
      const res = await api.scanEngines(dirs.length > 0 ? dirs : undefined)
      if (res.engines) {
        setEngines(res.engines)
        const installedHit = res.engines.find((e) => e.supported && e.installed && e.id !== 'byo')
        if (installedHit) {
          setSelectedEngine(installedHit.id)
        }
      }
      const foundList = res.found ?? []
      if (foundList.length > 0) {
        const names = foundList.map((d) => d.engine_id).join(', ')
        const summary = fmtTemplate(t.onboarding.scanEnginesHint, {
          found: foundList.length,
          names,
        })
        setEngineScanSummary(summary)
        toast.success(summary)
      } else {
        setEngineScanSummary(t.onboarding.scanEnginesEmptyHint)
        toast.info(t.onboarding.scanEnginesEmptyHint)
      }
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Engine scan failed')
    } finally {
      setScanningEngines(false)
    }
  }

  const hw = status.hardware
  const vramTotal = hw?.vram_total_mib ?? status.gpu_metrics?.vram_total_mib ?? 0
  const ramTotal = hw?.ram_total_mib ?? 0

  const activeEngineInfo = engines.find((e) => e.id === selectedEngine)
  const engineCap = tuningData?.engine_capabilities ?? activeEngineInfo?.tuning_capabilities
  const profileKind = engineCap?.profile_kind ?? 'llamacpp'
  const effectiveMaxCtx =
    previewFit?.recommended_max_ctx ?? tuningData?.recommended_max_ctx ?? 32768
  const engineMaxCtx =
    previewFit?.engine_max_ctx ?? tuningData?.engine_max_ctx ?? effectiveMaxCtx

  const scenarioPresets = useMemo(
    () =>
      buildScenarioPresets({
        hwVramMib: tuningData?.hardware_vram_mib ?? vramTotal,
        hwRamMib: tuningData?.hardware_ram_mib ?? ramTotal,
        hwCpuCores: tuningData?.hardware_cpu_cores ?? hw?.cpu_cores ?? 8,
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
      hw?.cpu_cores,
      profileKind,
      ramTotal,
      t.tuning,
      tuningData?.hardware_cpu_cores,
      tuningData?.hardware_ram_mib,
      tuningData?.hardware_vram_mib,
      tuningData?.solver_baseline,
      vramTotal,
    ],
  )

  const activePreset =
    scenarioPresets.find((p) => p.key === selectedPreset) ?? scenarioPresets[0]
  const activePatchJson = activePreset ? JSON.stringify(activePreset.patch) : ''

  useEffect(() => {
    if (step !== 4 || !activePatchJson) return
    let cancelled = false
    const patch = JSON.parse(activePatchJson) as TuningParams
    api
      .proposeTuning(patch, selectedEngine || undefined)
      .then((res) => {
        if (!cancelled && res.preview_fit) {
          setPreviewFit(res.preview_fit)
        }
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [step, activePatchJson, selectedEngine])

  const handleScanLocal = async () => {
    const dir = modelsDir.trim()
    setScanning(true)
    try {
      const res = await api.scanModels(dir ? [dir] : undefined, true)
      const foundCount = res.found?.length ?? 0
      const addedCount = res.added ?? 0
      setScanSummary(
        fmtTemplate(t.onboarding.scanResult, {
          found: foundCount,
          added: addedCount,
        }),
      )
      toast.success(
        fmtTemplate(t.onboarding.scanResult, {
          found: foundCount,
          added: addedCount,
        }),
      )
      await refreshSetupData()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Scan failed')
    } finally {
      setScanning(false)
    }
  }

  const openAiEndpoint =
    typeof window !== 'undefined'
      ? `${window.location.origin}/v1`
      : 'http://127.0.0.1:8088/v1'

  const handleSkip = async () => {
    if (isReplay) {
      await onCompleted()
      return
    }
    setSkipping(true)
    try {
      await api.completeOnboarding({ skip: true })
      await onCompleted()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to skip onboarding')
    } finally {
      setSkipping(false)
    }
  }

  const handleComplete = async () => {
    try {
      await api.completeOnboarding({
        mirror_region: mirrorRegion,
        github_mirror: githubMirror.trim() || undefined,
        download_connections: downloadConnections,
        models_dir: modelsDir.trim() || undefined,
        engine_id: selectedEngine || undefined,
        model_id: selectedModel || undefined,
        quant: quant.trim() || undefined,
        tuning_patch: scenarioPresets.length > 0 ? activePreset?.patch : undefined,
        listen_host: listenHost,
        auth_mode: authMode,
        password: authMode === 'password' && password ? password : undefined,
      })
      toast.success('AdrianServe initialized')
      await onCompleted()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Onboarding failed')
      throw err
    }
  }

  const steps = [
    { key: 1 as StepKey, label: t.onboarding.step1 },
    { key: 2 as StepKey, label: t.onboarding.step2 },
    { key: 3 as StepKey, label: t.onboarding.step3 },
    { key: 4 as StepKey, label: t.onboarding.step4 },
    { key: 5 as StepKey, label: t.onboarding.step5 },
  ]

  const fitTier = previewFit?.fit_tier ?? 'green'
  const fitEstVram = previewFit?.estimated_vram_mib ?? 0
  const fitTotalVram = previewFit?.total_vram_mib || vramTotal
  const fitDenom = Math.max(fitTotalVram, fitEstVram, 1)
  const weightsPct = previewFit
    ? Math.min(100, ((previewFit.weights_mib ?? 0) / fitDenom) * 100)
    : 0
  const kvPct = previewFit
    ? Math.min(100 - weightsPct, ((previewFit.kv_cache_mib ?? 0) / fitDenom) * 100)
    : 0
  const overheadPct = previewFit
    ? Math.min(100 - weightsPct - kvPct, ((previewFit.overhead_mib ?? 0) / fitDenom) * 100)
    : 0
  const verdictBoxStyle =
    fitTier === 'red'
      ? 'border-rose-500/25 bg-rose-500/10 text-rose-900'
      : fitTier === 'yellow'
        ? 'border-amber-500/25 bg-amber-500/10 text-amber-900'
        : 'border-emerald-500/25 bg-emerald-500/10 text-emerald-900'
  const verdictText =
    fitTier === 'red'
      ? t.tuning.verdictRed
      : fitTier === 'yellow'
        ? t.tuning.verdictYellow
        : t.tuning.verdictGreen

  return (
    <div className="mx-auto flex min-h-screen max-w-4xl flex-col justify-center px-4 py-8 sm:px-6">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <BrandMark size={40} showWordmark subtitle={t.brandSubtitle} />
        <div className="flex items-center gap-2">
          <GlassButton size="sm" onClick={toggleLang}>
            {lang === 'en' ? '中文' : 'EN'}
          </GlassButton>
          <GlassButton size="sm" onClick={handleSkip} disabled={skipping}>
            {t.onboarding.skip}
          </GlassButton>
        </div>
      </div>

      <GlassCard className="p-6 sm:p-8" live>
        <div className="border-b border-slate-900/8 pb-5">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-slate-900">
              {t.onboarding.title}
            </h1>
            <p className="mt-1 text-sm text-slate-600">{t.onboarding.subtitle}</p>
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-2">
            {steps.map((item) => {
              const done = step > item.key
              const active = step === item.key
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => setStep(item.key)}
                  className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold transition ${
                    active
                      ? 'bg-[#0A84FF] text-white shadow-sm'
                      : done
                        ? 'bg-emerald-500/15 text-emerald-700'
                        : 'bg-slate-900/5 text-slate-500 hover:bg-slate-900/10'
                  }`}
                >
                  {done ? (
                    <HugeiconsIcon icon={CheckmarkCircle02Icon} className="size-3.5" />
                  ) : (
                    <span>{item.key}</span>
                  )}
                  <span className="hidden sm:inline">{item.label}</span>
                </button>
              )
            })}
          </div>
        </div>

        {/* Step 1: Hardware Scan */}
        {step === 1 && (
          <div className="mt-6 space-y-5">
            <div className="flex items-center gap-2.5">
              <CategoryIcon category="gpu" size={28} />
              <h2 className="text-base font-semibold text-slate-900">{t.onboarding.hwDetected}</h2>
            </div>

            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-2xl border border-white/70 bg-white/55 p-4">
                <div className="text-xs font-medium text-slate-500">{t.onboarding.gpuLabel}</div>
                <div className="mt-1 text-sm font-semibold text-slate-900">
                  {hw?.gpu_name ?? hw?.gpus?.[0]?.name ?? 'Integrated / CPU'}
                </div>
              </div>
              <div className="rounded-2xl border border-white/70 bg-white/55 p-4">
                <div className="text-xs font-medium text-slate-500">{t.onboarding.vramLabel}</div>
                <div className="mt-1 text-sm font-semibold text-slate-900 tabular-nums">
                  {vramTotal > 0 ? `${(vramTotal / 1024).toFixed(1)} GB (${vramTotal} MiB)` : 'Unified / N/A'}
                </div>
              </div>
              <div className="rounded-2xl border border-white/70 bg-white/55 p-4">
                <div className="text-xs font-medium text-slate-500">{t.onboarding.cpuLabel}</div>
                <div className="mt-1 text-sm font-semibold text-slate-900">
                  {hw?.cpu_name ?? 'System CPU'}
                  {hw?.cpu_cores ? ` (${hw.cpu_cores}c)` : ''}
                </div>
              </div>
              <div className="rounded-2xl border border-white/70 bg-white/55 p-4">
                <div className="text-xs font-medium text-slate-500">{t.onboarding.ramLabel}</div>
                <div className="mt-1 text-sm font-semibold text-slate-900 tabular-nums">
                  {ramTotal > 0 ? `${(ramTotal / 1024).toFixed(1)} GB` : '—'}
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-white/60 bg-white/45 px-4 py-3 text-xs text-slate-600">
              <span className="font-semibold text-slate-800">{t.onboarding.osLabel}:</span>
              <span>{[hw?.os, hw?.arch].filter(Boolean).join(' · ') || 'Detected'}</span>
              {hw?.backend_capabilities?.map((cap) => (
                <StatusPill key={cap} tone="blue">
                  {cap}
                </StatusPill>
              ))}
            </div>

            <div className="rounded-2xl border border-emerald-500/20 bg-emerald-500/8 px-4 py-3 text-xs font-medium text-emerald-900">
              {vramTotal > 0 ? t.onboarding.hwAdviceGood : t.onboarding.hwAdviceCpu}
            </div>
          </div>
        )}

        {/* Step 2: Mirror Probe & Storage Dir + Scan Local */}
        {step === 2 && (
          <div className="mt-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <CategoryIcon category="cloud" size={28} />
                <h2 className="text-base font-semibold text-slate-900">{t.onboarding.step2}</h2>
              </div>
              <GlassButton
                size="sm"
                onClick={handleProbeSources}
                disabled={probingSources}
              >
                {probingSources ? t.onboarding.mirrorProbing : t.onboarding.mirrorProbeBtn}
              </GlassButton>
            </div>

            <div className="space-y-2">
              <label className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                {t.onboarding.mirrorLabel}
              </label>
              <div>
                <GlassTabs
                  aria-label={t.onboarding.mirrorLabel}
                  value={mirrorRegion}
                  onValueChange={setMirrorRegion}
                  options={[
                    { value: 'auto', label: t.onboarding.mirrorAuto },
                    { value: 'global', label: t.onboarding.mirrorGlobal },
                    { value: 'cn', label: t.onboarding.mirrorCn },
                  ]}
                />
              </div>
              {latencies && (
                <div className="flex flex-wrap gap-2 pt-1">
                  {Object.entries(latencies).map(([sourceName, ms]) => (
                    <StatusPill key={sourceName} tone={ms !== null ? 'emerald' : 'amber'}>
                      {sourceName}:{' '}
                      {ms !== null
                        ? fmtTemplate(t.onboarding.mirrorReachable, { ms: Math.round(ms) })
                        : t.onboarding.mirrorUnreachable}
                    </StatusPill>
                  ))}
                </div>
              )}
            </div>

            <div className="space-y-2">
              <label className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                {t.onboarding.modelsDirLabel}
              </label>
              <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center">
                <GlassInput
                  value={modelsDir}
                  onValueChange={setModelsDir}
                  placeholder={t.onboarding.modelsDirPlaceholder}
                  className="w-full flex-1"
                  start={<HugeiconsIcon icon={FolderSearchIcon} />}
                />
                <GlassButton
                  onClick={handleScanLocal}
                  disabled={scanning}
                >
                  {scanning ? t.common.loading : t.onboarding.scanLocalBtn}
                </GlassButton>
              </div>
              {scanSummary && (
                <p className="text-xs font-medium text-emerald-700">{scanSummary}</p>
              )}
            </div>

            <div className="space-y-3 rounded-2xl border border-white/75 bg-white/55 p-4">
              <div className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                {t.onboarding.downloadAccelTitle}
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-slate-700">
                    {t.onboarding.connectionsLabel}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {[1, 4, 6, 8].map((n) => (
                      <button
                        key={n}
                        type="button"
                        onClick={() => setDownloadConnections(n)}
                        className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold transition ${
                          downloadConnections === n
                            ? 'border-[#0A84FF] bg-[#0A84FF] text-white shadow-sm'
                            : 'border-slate-900/10 bg-white/80 text-slate-700 hover:border-[#0A84FF]'
                        }`}
                      >
                        {n}x
                      </button>
                    ))}
                  </div>
                </div>
                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-slate-700">
                    {t.onboarding.githubMirrorLabel}
                  </div>
                  <GlassInput
                    size="sm"
                    value={githubMirror}
                    onValueChange={setGithubMirror}
                    placeholder={t.onboarding.githubMirrorPlaceholder}
                    className="w-full"
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Step 3: Recommended Engine & Model */}
        {step === 3 && (
          <div className="mt-6 space-y-5">
            <div className="flex items-center gap-2.5">
              <CategoryIcon category="engine" size={28} />
              <h2 className="text-base font-semibold text-slate-900">{t.onboarding.step3}</h2>
            </div>

            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                  {t.onboarding.chooseEngine}
                </div>
                <GlassButton
                  size="sm"
                  icon={<HugeiconsIcon icon={FolderSearchIcon} />}
                  iconPosition="start"
                  disabled={scanningEngines}
                  onClick={() => void handleScanLocalEnginesInline()}
                >
                  {scanningEngines ? t.common.loading : t.onboarding.scanEnginesBtn}
                </GlassButton>
              </div>
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                <GlassInput
                  size="sm"
                  value={engineScanDir}
                  onValueChange={setEngineScanDir}
                  placeholder={t.onboarding.scanEnginesPlaceholder}
                  className="w-full flex-1"
                />
              </div>
              {engineScanSummary && (
                <p className="text-xs font-medium text-emerald-700">{engineScanSummary}</p>
              )}
              {(() => {
                const activeInstallEng = engines.find(
                  (e) =>
                    e.install_job &&
                    (e.install_job.status === 'running' || e.install_job.status === 'failed'),
                )
                return activeInstallEng?.install_job ? (
                  <EngineInstallProgress
                    job={activeInstallEng.install_job}
                    engineName={activeInstallEng.display_name}
                    variant="banner"
                    onCancel={() => void handleCancelEngineInline(activeInstallEng.id)}
                  />
                ) : null
              })()}
              <div className="grid max-h-80 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-2">
                {engines.map((eng) => {
                  const selected = selectedEngine === eng.id
                  const engJob = eng.install_job
                  const isInstalling = engJob?.status === 'running' || installingEngine === eng.id
                  const installFailed = engJob?.status === 'failed'
                  const pctLabel = Math.round(engJob?.progress ?? 0)
                  const isLocalDetected =
                    eng.installed &&
                    (eng.install_source === 'system' || eng.install_source === 'scanned')
                  return (
                    <div
                      key={eng.id}
                      onClick={() => eng.supported && setSelectedEngine(eng.id)}
                      className={`flex flex-col justify-between rounded-2xl border p-3.5 text-left transition ${
                        eng.supported ? 'cursor-pointer' : 'cursor-not-allowed opacity-55'
                      } ${
                        selected
                          ? 'border-[#0A84FF] bg-[#0A84FF]/8 ring-2 ring-[#0A84FF]/20'
                          : isInstalling
                            ? 'border-[#0A84FF]/30 bg-sky-50/45'
                            : 'border-white/70 bg-white/55 hover:bg-white/75'
                      }`}
                    >
                      <div>
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="text-sm font-semibold text-slate-900">
                              {eng.display_name}
                            </span>
                            {isLocalDetected && (
                              <StatusPill tone="emerald">{t.models.detectedLocalTag}</StatusPill>
                            )}
                          </div>
                          <StatusPill
                            tone={
                              isInstalling
                                ? 'blue'
                                : installFailed
                                  ? 'rose'
                                  : eng.installed
                                    ? 'emerald'
                                    : 'neutral'
                            }
                          >
                            {isInstalling
                              ? fmtTemplate(t.models.installingBtn, { pct: pctLabel })
                              : installFailed
                                ? t.models.installStages.failed
                                : eng.installed
                                  ? t.common.installed
                                  : t.common.notInstalled}
                          </StatusPill>
                        </div>
                        {eng.installed && eng.executable_path && (
                          <div
                            className="mt-1 truncate font-mono text-[10px] text-slate-500"
                            title={eng.executable_path}
                          >
                            {eng.executable_path}
                          </div>
                        )}
                        {engJob &&
                          (engJob.status === 'running' ||
                            engJob.status === 'failed' ||
                            (engJob.status === 'completed' && !eng.installed)) && (
                            <EngineInstallProgress
                              job={engJob}
                              variant="card"
                              onCancel={() => void handleCancelEngineInline(eng.id)}
                            />
                          )}
                        {(eng.warning || eng.reason) && (
                          <div className="mt-1.5 text-[11px] text-amber-700">
                            {eng.reason || eng.warning}
                          </div>
                        )}
                      </div>
                      {!eng.installed && eng.supported && (
                        <div className="mt-2.5 flex justify-end">
                          <GlassButton
                            size="sm"
                            disabled={isInstalling}
                            onClick={(e) => {
                              e.stopPropagation()
                              void handleInstallEngineInline(eng.id)
                            }}
                          >
                            {isInstalling
                              ? fmtTemplate(t.models.installingBtn, { pct: pctLabel })
                              : installFailed
                                ? t.models.retryInstallBtn
                                : t.common.install}
                          </GlassButton>
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>

            <div className="space-y-1.5 rounded-2xl border border-white/75 bg-white/55 p-4 text-xs text-slate-700">
              <div className="font-semibold text-slate-900">{t.onboarding.quickGuideTitle}</div>
              <div>{t.onboarding.quickGuide1}</div>
              <div>{t.onboarding.quickGuide2}</div>
              <div>{t.onboarding.quickGuide3}</div>
              <div>{t.onboarding.quickGuide4}</div>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                  {localModels.length > 0 ? t.onboarding.chooseLocalModel : t.onboarding.chooseModel}
                </span>
                {localModels.length > 0 && (
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-slate-500">{t.onboarding.quantLabel}:</span>
                    <GlassInput
                      size="sm"
                      value={quant}
                      onValueChange={setQuant}
                      className="w-28"
                      clearable={false}
                    />
                  </div>
                )}
              </div>
              {localModels.length > 0 ? (
                <div className="grid max-h-60 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-2">
                  {localModels.map((m) => {
                    const selected = selectedModel === m.id
                    return (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => {
                          setSelectedModel(m.id)
                          if (m.quant) setQuant(m.quant)
                        }}
                        className={`flex flex-col gap-1.5 rounded-2xl border p-3.5 text-left transition ${
                          selected
                            ? 'border-[#0A84FF] bg-[#0A84FF]/8 ring-2 ring-[#0A84FF]/20'
                            : 'border-white/70 bg-white/55 hover:bg-white/75'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-sm font-semibold text-slate-900">
                            {m.name ?? m.id}
                          </span>
                          {m.fit_tier && <FitBadge tier={m.fit_tier} vramMib={m.estimated_vram_mib} />}
                        </div>
                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                          {m.format && <span>{m.format}</span>}
                          {m.quant && <span>· {m.quant}</span>}
                        </div>
                      </button>
                    )
                  })}
                </div>
              ) : (
                <div className="space-y-2.5">
                  <p className="text-xs text-slate-500">{t.onboarding.catalogRefHint}</p>
                  <div className="grid max-h-52 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-2">
                    {catalog.slice(0, 6).map((m) => (
                      <div
                        key={m.id}
                        className="flex flex-col gap-1.5 rounded-2xl border border-white/70 bg-white/55 p-3.5 text-left"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <span className="text-sm font-semibold text-slate-900">
                            {m.name ?? m.id}
                          </span>
                          <FitBadge tier={m.fit_tier} vramMib={m.estimated_vram_mib} />
                        </div>
                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                          {m.license_spdx && <span>{m.license_spdx}</span>}
                          {m.quant && <span>· {m.quant}</span>}
                          {typeof m.est_tok_s === 'number' && (
                            <span>· {fmtTemplate(t.models.estSpeed, { v: m.est_tok_s })}</span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Step 4: Performance Mode & Live VRAM Preview */}
        {step === 4 && (
          <div className="mt-6 space-y-4">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
              <div className="flex items-start gap-2.5">
                <CategoryIcon category="tuning" size={28} />
                <div>
                  <h2 className="text-base font-semibold text-slate-900">{t.onboarding.tuningTitle}</h2>
                  <p className="mt-0.5 text-xs leading-relaxed text-slate-600">{t.onboarding.tuningDesc}</p>
                </div>
              </div>

              {engines.length > 0 && (
                <div className="flex shrink-0 flex-col gap-1 sm:w-56">
                  <span className="text-[11px] font-semibold text-slate-500">
                    {t.onboarding.targetEngineLabel}
                  </span>
                  <GlassSelect
                    size="sm"
                    value={selectedEngine || activeEngineInfo?.id || 'llama.cpp'}
                    onValueChange={(val) => setSelectedEngine(val)}
                    ariaLabel={t.onboarding.targetEngineLabel}
                    options={engines
                      .filter((e) => e.supported)
                      .map((e) => ({
                        value: e.id,
                        label: e.display_name,
                      }))}
                  />
                </div>
              )}
            </div>

            {engineCap && (engineCap.note_zh || engineCap.note_en) && (
              <div className="rounded-2xl border border-[#0A84FF]/15 bg-[#0A84FF]/6 px-4 py-2.5 text-xs leading-relaxed text-slate-700">
                {lang === 'zh' ? engineCap.note_zh : engineCap.note_en}
              </div>
            )}

            {scenarioPresets.length > 0 ? (
              <>
                <div className="grid gap-3 sm:grid-cols-2">
                  {scenarioPresets.map((preset) => {
                    const selected = activePreset?.key === preset.key
                    return (
                      <button
                        key={preset.key}
                        type="button"
                        onClick={() => setSelectedPreset(preset.key)}
                        className={`flex flex-col justify-between rounded-2xl border p-4 text-left transition ${
                          selected
                            ? 'border-[#0A84FF] bg-[#0A84FF]/8 ring-2 ring-[#0A84FF]/20'
                            : 'border-white/70 bg-white/55 hover:bg-white/75'
                        }`}
                      >
                        <div>
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-sm font-semibold text-slate-900">{preset.title}</span>
                            {selected && (
                              <HugeiconsIcon
                                icon={CheckmarkCircle02Icon}
                                className="size-4 shrink-0 text-[#0A84FF]"
                              />
                            )}
                          </div>
                          <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{preset.desc}</p>
                        </div>
                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {preset.tags.map((tag) => (
                            <span
                              key={tag}
                              className="rounded-full bg-slate-900/6 px-2.5 py-0.5 text-[11px] font-medium text-slate-700"
                            >
                              {tag}
                            </span>
                          ))}
                        </div>
                      </button>
                    )
                  })}
                </div>

                <p className="text-[11px] text-slate-500">
                  {fmtTemplate(t.onboarding.presetLimitDynamic, {
                    engine: activeEngineInfo?.display_name ?? selectedEngine,
                    max: formatCtxShort(Math.max(effectiveMaxCtx, engineMaxCtx)),
                  })}
                </p>

                {/* Live VRAM Preview */}
                {engineCap?.supports_live_vram_estimate !== false && (
                  <div className="space-y-3 rounded-2xl border border-white/75 bg-white/60 p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <CategoryIcon category="vram" size={22} />
                        <div>
                          <div className="text-sm font-semibold text-slate-900">
                            {t.tuning.solverPreview}
                          </div>
                          <div className="text-[11px] text-slate-500">
                            {fmtTemplate(t.tuning.modelContextRef, {
                              name: tuningData?.estimated_for_model ?? 'Qwen3-8B',
                            })}
                          </div>
                        </div>
                      </div>
                      {previewFit && <FitBadge tier={fitTier} vramMib={fitEstVram} />}
                    </div>

                    <div>
                      <div className="flex items-center justify-between font-mono text-[11px] text-slate-600">
                        <span>{previewFit ? `${Math.round(fitEstVram)} MiB` : '—'}</span>
                        <span>
                          {fitTotalVram > 0 ? `${Math.round(fitTotalVram)} MiB Total` : 'CPU / Unified'}
                        </span>
                      </div>
                      <div className="mt-1.5 h-3 w-full overflow-hidden rounded-full bg-slate-900/10 p-0.5">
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

                    <div className={`rounded-xl border px-3 py-2 text-xs leading-relaxed ${verdictBoxStyle}`}>
                      <div className="font-semibold">
                        {fitTier === 'red'
                          ? t.tuning.solverInvalid
                          : fitTier === 'yellow'
                            ? t.tuning.solverTight
                            : t.tuning.solverValid}
                      </div>
                      <div className="mt-0.5">{verdictText}</div>
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                      <div className="rounded-xl border border-white/75 bg-white/60 px-3 py-2">
                        <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
                          <span className="size-2 rounded-full bg-[#0A84FF]" />
                          <span>{t.overview.vramModelWeights}</span>
                        </div>
                        <div className="mt-0.5 font-mono font-semibold text-slate-900 tabular-nums">
                          {typeof previewFit?.weights_mib === 'number'
                            ? `${Math.round(previewFit.weights_mib)} MiB`
                            : '—'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/75 bg-white/60 px-3 py-2">
                        <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
                          <span className="size-2 rounded-full bg-[#6366F1]" />
                          <span>{t.overview.vramKvCache}</span>
                        </div>
                        <div className="mt-0.5 font-mono font-semibold text-slate-900 tabular-nums">
                          {typeof previewFit?.kv_cache_mib === 'number'
                            ? `${Math.round(previewFit.kv_cache_mib)} MiB`
                            : '—'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/75 bg-white/60 px-3 py-2">
                        <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
                          <span className="size-2 rounded-full bg-amber-400" />
                          <span>{t.overview.vramOverhead}</span>
                        </div>
                        <div className="mt-0.5 font-mono font-semibold text-slate-900 tabular-nums">
                          {typeof previewFit?.overhead_mib === 'number'
                            ? `${Math.round(previewFit.overhead_mib)} MiB`
                            : '—'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-white/75 bg-white/60 px-3 py-2">
                        <div className="text-[11px] text-slate-500">{t.overview.vramFree}</div>
                        <div className="mt-0.5 font-mono font-semibold text-slate-900 tabular-nums">
                          {typeof previewFit?.headroom_mib === 'number'
                            ? `${Math.round(previewFit.headroom_mib)} MiB`
                            : '—'}
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <div className="rounded-2xl border border-white/75 bg-white/60 p-5 text-xs leading-relaxed text-slate-700">
                <div className="text-sm font-semibold text-slate-900">{t.tuning.managedNoticeTitle}</div>
                <p className="mt-1.5">
                  {engineCap ? (lang === 'zh' ? engineCap.note_zh : engineCap.note_en) : ''}
                </p>
              </div>
            )}

            <div className="rounded-2xl border border-[#0A84FF]/15 bg-[#0A84FF]/6 px-4 py-3 text-xs leading-relaxed text-slate-700">
              {t.onboarding.tuningHint}
            </div>
          </div>
        )}

        {/* Step 5: Security Mode + Launch */}
        {step === 5 && (
          <div className="mt-6 space-y-5">
            <div className="flex items-center gap-2.5">
              <CategoryIcon category="shield" size={28} />
              <h2 className="text-base font-semibold text-slate-900">{t.onboarding.securityMode}</h2>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <div className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                  {t.onboarding.listenHostLabel}
                </div>
                <GlassTabs
                  aria-label={t.onboarding.listenHostLabel}
                  value={listenHost}
                  onValueChange={setListenHost}
                  options={[
                    { value: '127.0.0.1', label: t.onboarding.localOnly },
                    { value: '0.0.0.0', label: t.onboarding.lanAccess },
                  ]}
                />
              </div>

              <div className="space-y-2">
                <div className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                  {t.system.authModeLabel}
                </div>
                <GlassTabs
                  aria-label={t.system.authModeLabel}
                  value={authMode}
                  onValueChange={setAuthMode}
                  options={[
                    { value: 'none', label: t.onboarding.authNone },
                    { value: 'password', label: t.onboarding.authPassword },
                  ]}
                />
              </div>
            </div>

            {authMode === 'password' && (
              <div className="max-w-sm space-y-1.5">
                <div className="text-xs font-semibold tracking-wide text-slate-600 uppercase">
                  {t.onboarding.setPassword}
                </div>
                <GlassInput
                  type="password"
                  value={password}
                  onValueChange={setPassword}
                  placeholder={t.onboarding.setPasswordPlaceholder}
                  className="w-full"
                />
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-white/75 bg-white/55 px-4 py-3 text-xs">
              <span className="font-semibold text-slate-700">
                {t.onboarding.selectedPresetSummary}:{' '}
                <span className="text-slate-900">
                  {activeEngineInfo?.display_name ?? selectedEngine}
                  {activePreset ? ` · ${activePreset.title}` : ` · ${t.onboarding.managedEngineSummary}`}
                </span>
              </span>
              {activePreset && (
                <div className="flex flex-wrap gap-1.5">
                  {activePreset.tags.map((tag) => (
                    <span
                      key={tag}
                      className="rounded-full bg-[#0A84FF]/12 px-2.5 py-0.5 text-[11px] font-semibold text-[#0A84FF]"
                    >
                      {tag}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div className="space-y-2.5 rounded-2xl border border-white/75 bg-white/55 p-4 text-xs">
              <div className="font-semibold text-slate-900">{t.onboarding.readyEndpointsTitle}</div>
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-900/8 bg-white/75 px-3 py-2">
                <div className="min-w-0">
                  <div className="text-[11px] text-slate-500">{t.onboarding.openAiBaseLabel}</div>
                  <div className="truncate font-mono font-semibold text-slate-900">{openAiEndpoint}</div>
                </div>
                <CopySnippetButton text={openAiEndpoint} />
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-900/8 bg-white/75 px-3 py-2">
                <div className="min-w-0">
                  <div className="text-[11px] text-slate-500">{t.onboarding.mcpCommandLabel}</div>
                  <div className="truncate font-mono font-semibold text-slate-900">adrianserve mcp</div>
                </div>
                <CopySnippetButton text="adrianserve mcp" />
              </div>
            </div>
          </div>
        )}

        {/* Footer Controls */}
        <div className="mt-8 flex items-center justify-between border-t border-slate-900/8 pt-5">
          <div>
            {step > 1 && (
              <GlassButton
                icon={<HugeiconsIcon icon={ArrowLeft02Icon} />}
                iconPosition="start"
                onClick={() => setStep((s) => (s > 1 ? ((s - 1) as StepKey) : s))}
              >
                {t.onboarding.back}
              </GlassButton>
            )}
          </div>

          <div className="flex items-center gap-2">
            {step < 5 ? (
              <GlassButton
                material="tinted"
                className="bg-[#0A84FF] text-white"
                icon={<HugeiconsIcon icon={ArrowRight02Icon} />}
                onClick={() => {
                  if (step === 2) {
                    void api
                      .updateDownloadSettings({
                        mirror_region: mirrorRegion,
                        download_connections: downloadConnections,
                        github_mirror: githubMirror.trim(),
                      })
                      .catch(() => {})
                  }
                  setStep((s) => (s < 5 ? ((s + 1) as StepKey) : s))
                }}
              >
                {t.onboarding.next}
              </GlassButton>
            ) : (
              <GlassActionButton
                material="tinted"
                className="bg-[#0A84FF] text-white"
                pendingLabel={t.onboarding.launching}
                successLabel={t.common.ready}
                icon={<HugeiconsIcon icon={Rocket01Icon} />}
                onAction={handleComplete}
              >
                {t.onboarding.launch}
              </GlassActionButton>
            )}
          </div>
        </div>
      </GlassCard>
    </div>
  )
}
