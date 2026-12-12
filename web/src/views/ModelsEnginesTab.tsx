import { useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  Add01Icon,
  ArrowLeft02Icon,
  Cancel01Icon,
  CheckmarkCircle02Icon,
  Delete02Icon,
  Download04Icon,
  FolderSearchIcon,
  PauseIcon,
  PlayIcon,
  Search01Icon,
  SparklesIcon,
} from '@hugeicons/core-free-icons'

import { api, ApiError } from '@/api/client'
import type {
  BackgroundJob,
  ByoEndpoint,
  DownloadItem,
  DownloadTicket,
  EngineInfo,
  FitTier,
  InspectResponse,
  LocalModelItem,
  ModelCatalogItem,
  SearchRepoItem,
} from '@/api/types'
import { CategoryIcon } from '@/components/CategoryIcons'
import { EngineInstallProgress } from '@/components/EngineInstallProgress'
import {
  AppleSwitch,
  CopySnippetButton,
  FitBadge,
  GlassSelect,
  StatusPill,
  formatBytes,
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

type ConnectClient =
  | 'opencode'
  | 'claude'
  | 'cursor'
  | 'cline'
  | 'cherry'
  | 'openwebui'
  | 'curl'
  | 'python'

function formatEta(seconds?: number): string {
  if (!seconds || !Number.isFinite(seconds) || seconds <= 0) return '—'
  if (seconds < 60) return `${Math.round(seconds)}s`
  const m = Math.floor(seconds / 60)
  const s = Math.round(seconds % 60)
  return `${m}m ${s}s`
}

export function ModelsEnginesTab({
  engines,
  recommendedEngine,
  catalog,
  localModels,
  scanDirs = [],
  byoEndpoints,
  downloads,
  tickets,
  activeModel,
  activeEngine,
  job,
  onRefresh,
  downloadsSectionRef,
}: {
  engines: EngineInfo[]
  recommendedEngine?: string
  catalog: ModelCatalogItem[]
  localModels: LocalModelItem[]
  scanDirs?: string[]
  byoEndpoints: ByoEndpoint[]
  downloads: DownloadItem[]
  tickets: DownloadTicket[]
  activeModel?: string | null
  activeEngine?: string | null
  job?: BackgroundJob
  onRefresh: () => Promise<void> | void
  downloadsSectionRef?: React.RefObject<HTMLDivElement | null>
}) {
  const { t } = useI18n()

  const [busyEngineId, setBusyEngineId] = useState<string | null>(null)
  const [hubView, setHubView] = useState<'catalog' | 'remote' | 'local'>('catalog')
  const [fitFilter, setFitFilter] = useState<'all' | FitTier>('all')
  const [search, setSearch] = useState('')

  // Search & inspect remote repo
  const [inspectSource, setInspectSource] = useState<'hf' | 'modelscope'>('hf')
  const [inspectRepo, setInspectRepo] = useState('')
  const [inspecting, setInspecting] = useState(false)
  const [searchResults, setSearchResults] = useState<SearchRepoItem[] | null>(null)
  const [inspectResult, setInspectResult] = useState<InspectResponse | null>(null)
  const [remoteError, setRemoteError] = useState<string | null>(null)

  // Custom engine dialog
  const [customOpen, setCustomOpen] = useState(false)
  const [customKind, setCustomKind] = useState<'openai_endpoint' | 'local_binary'>('openai_endpoint')
  const [customName, setCustomName] = useState('')
  const [customBaseUrl, setCustomBaseUrl] = useState('http://127.0.0.1:1234/v1')
  const [customApiKey, setCustomApiKey] = useState('')
  const [customModelId, setCustomModelId] = useState('')
  const [customExePath, setCustomExePath] = useState('')
  const [customExtraArgs, setCustomExtraArgs] = useState('')
  const [probingCustom, setProbingCustom] = useState(false)
  const [detectedModels, setDetectedModels] = useState<string[]>([])
  const [savingCustom, setSavingCustom] = useState(false)

  // Local model deletion confirmation
  const [deleteTarget, setDeleteTarget] = useState<LocalModelItem | null>(null)
  const [deleteDiskFiles, setDeleteDiskFiles] = useState(true)
  const [deletingModel, setDeletingModel] = useState(false)

  // Scan local weights dialog & auto-scan state
  const [scanOpen, setScanOpen] = useState(false)
  const [scanDirsText, setScanDirsText] = useState('')
  const [scanning, setScanning] = useState(false)
  const [autoScanningLocal, setAutoScanningLocal] = useState(false)

  // Scan local engines dialog
  const [scanEngOpen, setScanEngOpen] = useState(false)
  const [scanEngDirsText, setScanEngDirsText] = useState('')
  const [scanningEngines, setScanningEngines] = useState(false)

  // Playground modal
  const [playgroundOpen, setPlaygroundOpen] = useState(false)
  const [pgModel, setPgModel] = useState(activeModel ?? '')
  const [pgPrompt, setPgPrompt] = useState<string>(t.models.promptDefault)
  const [pgEffort, setPgEffort] = useState<string>('')
  const [pgRunning, setPgRunning] = useState(false)
  const [pgOutput, setPgOutput] = useState<string | null>(null)
  const [pgMeta, setPgMeta] = useState<string | null>(null)

  // Connect Hub
  const [connectClient, setConnectClient] = useState<ConnectClient>('opencode')

  const baseApiV1 =
    typeof window !== 'undefined'
      ? `${window.location.origin}/v1`
      : 'http://127.0.0.1:8088/v1'
  const sampleModel = activeModel || localModels[0]?.id || catalog[0]?.id || 'default-model'

  const connectSnippet = useMemo(() => {
    switch (connectClient) {
      case 'opencode':
        return JSON.stringify(
          {
            provider: {
              adrianserve: {
                npm: '@ai-sdk/openai-compatible',
                options: { baseURL: baseApiV1, apiKey: 'local' },
                models: { [sampleModel]: { name: sampleModel } },
              },
            },
          },
          null,
          2,
        )
      case 'claude':
        return `# Connect Claude Code to AdrianServe via MCP (recommended)\nclaude mcp add adrianserve -- adrianserve mcp\n\n# Or point MCP stdio bridge at the running server:\nexport ADRIANSERVE_URL="${baseApiV1.replace(/\/v1$/, '')}"\n# OpenAI-compatible endpoint: ${baseApiV1} (model: ${sampleModel})`
      case 'cursor':
        return `Base URL: ${baseApiV1}\nAPI Key:  local\nModel:    ${sampleModel}`
      case 'cline':
        return `API Provider: OpenAI Compatible\nBase URL: ${baseApiV1}\nAPI Key: local\nModel ID: ${sampleModel}`
      case 'cherry':
        return `Provider Type: OpenAI\nAPI Host: ${baseApiV1.replace(/\/v1$/, '')}\nAPI Key: local\nModel: ${sampleModel}`
      case 'openwebui':
        return `OPENAI_API_BASE_URL=${baseApiV1}\nOPENAI_API_KEY=local`
      case 'curl':
        return `curl ${baseApiV1}/chat/completions \\\n  -H "Content-Type: application/json" \\\n  -d '{\n    "model": "${sampleModel}",\n    "messages": [{"role": "user", "content": "Hello"}]\n  }'`
      case 'python':
        return `from openai import OpenAI\n\nclient = OpenAI(base_url="${baseApiV1}", api_key="local")\nresp = client.chat.completions.create(\n    model="${sampleModel}",\n    messages=[{"role": "user", "content": "Hello"}],\n)\nprint(resp.choices[0].message.content)`
    }
  }, [baseApiV1, connectClient, sampleModel])

  const filteredCatalog = useMemo(() => {
    const q = search.trim().toLowerCase()
    return catalog.filter((m) => {
      if (fitFilter !== 'all' && m.fit_tier !== fitFilter) return false
      if (!q) return true
      return (
        m.id.toLowerCase().includes(q) ||
        (m.name ?? '').toLowerCase().includes(q) ||
        (m.repo_id ?? '').toLowerCase().includes(q)
      )
    })
  }, [catalog, fitFilter, search])

  const filteredLocal = useMemo(() => {
    const q = search.trim().toLowerCase()
    return localModels.filter((m) => {
      if (fitFilter !== 'all' && m.fit_tier && m.fit_tier !== fitFilter) return false
      if (!q) return true
      return (
        m.id.toLowerCase().includes(q) ||
        (m.name ?? '').toLowerCase().includes(q) ||
        (m.path ?? '').toLowerCase().includes(q)
      )
    })
  }, [localModels, fitFilter, search])

  const handleInstallEngine = async (id: string) => {
    setBusyEngineId(id)
    try {
      await api.installEngine(id)
      const label = engines.find((e) => e.id === id)?.display_name ?? id
      toast.success(fmtTemplate(t.models.installStartedToast, { name: label }))
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Engine install failed')
    } finally {
      setBusyEngineId(null)
    }
  }

  const handleCancelInstallEngine = async (id: string) => {
    try {
      await api.cancelEngineInstall(id)
      const label = engines.find((e) => e.id === id)?.display_name ?? id
      toast.info(fmtTemplate(t.models.installCancelledToast, { name: label }))
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Cancel failed')
    }
  }

  const handleScanLocalEngines = async () => {
    const dirs = scanEngDirsText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean)
    setScanningEngines(true)
    try {
      const res = await api.scanEngines(dirs.length > 0 ? dirs : undefined)
      const foundCount = res.found?.length ?? 0
      const addedCount = res.added ?? 0
      if (foundCount > 0) {
        toast.success(
          fmtTemplate(t.models.scanEnginesFoundToast, { found: foundCount, added: addedCount }),
        )
      } else {
        toast.info(t.models.scanEnginesNoneToast)
      }
      setScanEngOpen(false)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Engine scan failed')
    } finally {
      setScanningEngines(false)
    }
  }

  const handleActivateModel = async (modelId: string, quant?: string) => {
    const engineId =
      activeEngine ||
      recommendedEngine ||
      engines.find((e) => e.installed && e.supported)?.id ||
      engines[0]?.id
    if (!engineId) {
      toast.warning('No engine available')
      return
    }
    try {
      await api.activateEngine(engineId, { model_id: modelId, quant })
      toast.success(`${engineId} → ${modelId}`)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Model activation failed')
    }
  }

  const handlePull = async (payload: {
    source: string
    repo_id: string
    variant_name: string
    model_id?: string
    files?: Array<{ path: string; size_bytes?: number; sha256?: string | null }>
    total_bytes?: number
    format?: string
  }) => {
    try {
      await api.pullModel(payload)
      toast.success(`Queued download: ${payload.repo_id}`)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Download failed')
    }
  }

  const handleInspectDirect = async (repoId: string) => {
    const cleanRepo = repoId.trim()
    if (!cleanRepo) return
    setInspecting(true)
    setRemoteError(null)
    try {
      const res = await api.inspectModel(inspectSource, cleanRepo)
      setInspectResult(res)
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Inspection failed'
      setRemoteError(msg)
      toast.error(msg)
    } finally {
      setInspecting(false)
    }
  }

  const handleInspect = async (overrideQuery?: string) => {
    const query = (overrideQuery ?? inspectRepo).trim()
    if (!query) return
    if (overrideQuery !== undefined) setInspectRepo(query)
    setInspecting(true)
    setRemoteError(null)
    setInspectResult(null)
    try {
      if (query.includes('/')) {
        setSearchResults(null)
        const res = await api.inspectModel(inspectSource, query)
        setInspectResult(res)
      } else {
        const res = await api.searchModels(inspectSource, query, 12)
        setSearchResults(res.results ?? [])
      }
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : 'Search failed'
      setRemoteError(msg)
      toast.error(msg)
    } finally {
      setInspecting(false)
    }
  }

  const handleProbeCustom = async () => {
    const url = customBaseUrl.trim()
    if (!url) return
    setProbingCustom(true)
    setDetectedModels([])
    try {
      const res = await api.probeCustomEndpoint(url, customApiKey.trim() || undefined)
      const list = res.models ?? []
      setDetectedModels(list)
      if (list.length > 0 && !customModelId) {
        setCustomModelId(list[0])
      }
      toast.success(`Detected ${list.length} model(s)`)
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Endpoint probe failed')
    } finally {
      setProbingCustom(false)
    }
  }

  const handleAddCustomEngine = async () => {
    const name = customName.trim()
    if (!name) return
    setSavingCustom(true)
    try {
      await api.addCustomEngine({
        display_name: name,
        kind: customKind,
        base_url: customKind === 'openai_endpoint' ? customBaseUrl.trim() : undefined,
        api_key: customKind === 'openai_endpoint' ? customApiKey.trim() || undefined : undefined,
        default_model: customKind === 'openai_endpoint' ? customModelId.trim() || undefined : undefined,
        executable_path: customKind === 'local_binary' ? customExePath.trim() : undefined,
        extra_args:
          customKind === 'local_binary' && customExtraArgs.trim()
            ? customExtraArgs.trim().split(/\s+/)
            : [],
      })
      toast.success(`Added engine: ${name}`)
      setCustomOpen(false)
      setCustomName('')
      setCustomApiKey('')
      setCustomModelId('')
      setDetectedModels([])
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to add custom engine')
    } finally {
      setSavingCustom(false)
    }
  }

  const handleDeleteCustomEngine = async (id: string) => {
    setBusyEngineId(id)
    try {
      await api.deleteCustomEngine(id)
      toast.success(`Removed engine: ${id}`)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to remove engine')
    } finally {
      setBusyEngineId(null)
    }
  }

  const handleDeleteDownload = async (id: string) => {
    try {
      await api.deleteDownload(id, true)
      toast.success(`Removed download & local files`)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to delete download')
    }
  }

  const handleConfirmDeleteLocalModel = async () => {
    if (!deleteTarget) return
    setDeletingModel(true)
    try {
      await api.deleteLocalModel(deleteTarget.id, deleteDiskFiles)
      toast.success(`Removed ${deleteTarget.name ?? deleteTarget.id}`)
      setDeleteTarget(null)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to remove model')
    } finally {
      setDeletingModel(false)
    }
  }

  const handleAutoScanLocal = async () => {
    setAutoScanningLocal(true)
    try {
      const res = await api.scanModels(undefined, true)
      const foundCount = res.found?.length ?? 0
      const addedCount = res.added ?? 0
      if (foundCount > 0) {
        toast.success(
          fmtTemplate(t.onboarding.scanResult, {
            found: foundCount,
            added: addedCount,
          }),
        )
        setHubView('local')
      } else {
        toast.info(t.models.autoScanNoneToast)
      }
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Auto-scan failed')
    } finally {
      setAutoScanningLocal(false)
    }
  }

  const handleScanLocal = async () => {
    const dirs = scanDirsText
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean)
    if (dirs.length === 0) return
    setScanning(true)
    try {
      const res = await api.scanModels(dirs, true)
      const foundCount = res.found?.length ?? 0
      const addedCount = res.added ?? 0
      toast.success(
        fmtTemplate(t.onboarding.scanResult, {
          found: foundCount,
          added: addedCount,
        }),
      )
      setScanOpen(false)
      setScanDirsText('')
      if (foundCount > 0) {
        setHubView('local')
      }
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Scan failed')
    } finally {
      setScanning(false)
    }
  }

  const handleDownloadAction = async (
    id: string,
    action: 'pause' | 'resume' | 'cancel' | 'approve' | 'reject',
  ) => {
    try {
      await api.downloadAction(id, action)
      toast.success(`${action}: ${id}`)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : `Failed to ${action}`)
    }
  }

  const handleRunPlayground = async () => {
    const model = pgModel || sampleModel
    setPgRunning(true)
    setPgOutput(null)
    setPgMeta(null)
    try {
      const res = await api.testPlayground({
        model,
        prompt: pgPrompt,
        reasoning_effort: pgEffort || undefined,
      })
      setPgOutput(res.output ?? res.response ?? res.content ?? JSON.stringify(res, null, 2))
      const metaBits: string[] = []
      if (typeof res.ttft_ms === 'number') metaBits.push(`TTFT ${Math.round(res.ttft_ms)} ms`)
      if (typeof res.tps === 'number') metaBits.push(`${res.tps.toFixed(1)} tok/s`)
      if (typeof res.tokens === 'number') metaBits.push(`${res.tokens} tokens`)
      setPgMeta(metaBits.join(' · ') || null)
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Inference test failed')
    } finally {
      setPgRunning(false)
    }
  }

  return (
    <div className="space-y-6">
      {/* Pending Agent Tickets Banner */}
      {tickets.length > 0 && (
        <GlassCard className="border border-amber-500/30 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                {t.models.pendingTicketsTitle}
              </h2>
              <p className="text-xs text-slate-600">{t.models.pendingTicketsDesc}</p>
            </div>
            <StatusPill tone="amber">{tickets.length}</StatusPill>
          </div>
          <div className="mt-4 space-y-2.5">
            {tickets.map((tk) => (
              <div
                key={tk.id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-amber-500/20 bg-white/75 px-4 py-3"
              >
                <div className="space-y-0.5">
                  <div className="flex flex-wrap items-center gap-2 text-sm font-semibold text-slate-900">
                    <span>{tk.repo_id ?? tk.model_id ?? tk.id}</span>
                    {tk.variant_name && <StatusPill>{tk.variant_name}</StatusPill>}
                    {tk.fit_tier && (
                      <FitBadge tier={tk.fit_tier} vramMib={tk.estimated_vram_mib} />
                    )}
                  </div>
                  <div className="text-xs text-slate-500">
                    {[tk.source, tk.requested_by, tk.created_at].filter(Boolean).join(' · ')}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <GlassButton
                    size="sm"
                    onClick={() => handleDownloadAction(tk.id, 'reject')}
                    icon={<HugeiconsIcon icon={Cancel01Icon} />}
                    iconPosition="start"
                  >
                    {t.common.reject}
                  </GlassButton>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    className="bg-[#0A84FF] text-white"
                    onClick={() => handleDownloadAction(tk.id, 'approve')}
                    icon={<HugeiconsIcon icon={CheckmarkCircle02Icon} />}
                    iconPosition="start"
                  >
                    {t.common.approve}
                  </GlassButton>
                </div>
              </div>
            ))}
          </div>
        </GlassCard>
      )}

      {/* Engines Matrix */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <CategoryIcon category="engine" size={32} />
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                {t.models.enginesTitle}
              </h2>
              <p className="text-xs text-slate-500">{t.models.enginesDesc}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <GlassDialog open={scanEngOpen} onOpenChange={setScanEngOpen}>
              <GlassDialogTrigger
                size="sm"
                icon={<HugeiconsIcon icon={FolderSearchIcon} />}
                iconPosition="start"
              >
                {t.models.scanEnginesBtn}
              </GlassDialogTrigger>
              <GlassDialogContent className="w-[min(34rem,calc(100%-2rem))]">
                <GlassDialogIcon>
                  <HugeiconsIcon icon={FolderSearchIcon} className="text-[#0A84FF]" />
                </GlassDialogIcon>
                <GlassDialogTitle>{t.models.scanEnginesTitle}</GlassDialogTitle>
                <GlassDialogDescription>{t.models.scanEnginesDesc}</GlassDialogDescription>
                <div className="min-h-0 overflow-y-auto p-0.5">
                  <textarea
                    rows={4}
                    value={scanEngDirsText}
                    onChange={(e) => setScanEngDirsText(e.target.value)}
                    placeholder={t.models.scanEnginesPlaceholder}
                    className="w-full rounded-2xl border-2 border-slate-900/12 bg-white/80 p-3 font-mono text-xs text-slate-900 outline-none transition-colors focus:border-[#0A84FF]"
                  />
                </div>
                <GlassDialogFooter>
                  <GlassDialogClose>{t.common.cancel}</GlassDialogClose>
                  <GlassButton
                    material="tinted"
                    className="h-12 rounded-full bg-[#0088ff] px-5 text-[15px] font-semibold text-white"
                    onClick={handleScanLocalEngines}
                    disabled={scanningEngines}
                  >
                    {scanningEngines ? t.common.loading : t.models.scanEnginesAutoBtn}
                  </GlassButton>
                </GlassDialogFooter>
              </GlassDialogContent>
            </GlassDialog>

            <GlassDialog open={customOpen} onOpenChange={setCustomOpen}>
              <GlassDialogTrigger
                size="sm"
                icon={<HugeiconsIcon icon={Add01Icon} />}
                iconPosition="start"
              >
                {t.models.addCustomEngineBtn}
              </GlassDialogTrigger>
              <GlassDialogContent className="w-[min(36rem,calc(100%-2rem))]">
                <GlassDialogIcon>
                  <HugeiconsIcon icon={Add01Icon} className="text-[#0A84FF]" />
                </GlassDialogIcon>
                <GlassDialogTitle>{t.models.customEngineTitle}</GlassDialogTitle>
                <GlassDialogDescription>{t.models.customEngineDesc}</GlassDialogDescription>

                <div className="min-h-0 space-y-3 overflow-y-auto p-0.5 pr-1">
                  <GlassTabs<'openai_endpoint' | 'local_binary'>
                    aria-label="Custom engine kind"
                    size="sm"
                    value={customKind}
                    onValueChange={setCustomKind}
                    options={[
                      { value: 'openai_endpoint', label: t.models.customKindApi },
                      { value: 'local_binary', label: t.models.customKindBinary },
                    ]}
                  />

                  {customKind === 'openai_endpoint' && (
                    <div className="space-y-1.5">
                      <span className="text-[11px] font-semibold text-slate-500 uppercase">
                        {t.models.customPresetsLabel}
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {[
                          { label: 'Ollama (11434)', name: 'Local Ollama API', url: 'http://127.0.0.1:11434' },
                          { label: 'LM Studio (1234)', name: 'LM Studio', url: 'http://127.0.0.1:1234/v1' },
                          { label: 'vLLM / SGLang (8000)', name: 'Remote vLLM / SGLang', url: 'http://127.0.0.1:8000/v1' },
                        ].map((preset) => (
                          <button
                            key={preset.label}
                            type="button"
                            onClick={() => {
                              setCustomName(preset.name)
                              setCustomBaseUrl(preset.url)
                            }}
                            className="cursor-pointer rounded-full border border-slate-900/10 bg-white/80 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:border-[#0A84FF] hover:text-[#0A84FF]"
                          >
                            {preset.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="flex flex-col gap-1">
                    <span className="text-[11px] font-semibold text-slate-500 uppercase">
                      {t.models.customNameLabel}
                    </span>
                    <GlassInput
                      size="sm"
                      value={customName}
                      onValueChange={setCustomName}
                      placeholder="LM Studio / Remote Server"
                      className="w-full"
                    />
                  </div>

                  {customKind === 'openai_endpoint' ? (
                    <>
                      <div className="flex flex-col gap-1">
                        <span className="text-[11px] font-semibold text-slate-500 uppercase">
                          {t.models.customBaseUrlLabel}
                        </span>
                        <div className="flex items-center gap-2">
                          <GlassInput
                            size="sm"
                            value={customBaseUrl}
                            onValueChange={setCustomBaseUrl}
                            placeholder="http://127.0.0.1:1234/v1"
                            className="flex-1"
                          />
                          <GlassButton
                            size="sm"
                            onClick={handleProbeCustom}
                            disabled={probingCustom || !customBaseUrl.trim()}
                          >
                            {probingCustom ? t.common.loading : t.models.customProbeModelsBtn}
                          </GlassButton>
                        </div>
                      </div>

                      {detectedModels.length > 0 && (
                        <div className="flex flex-wrap gap-1.5">
                          {detectedModels.slice(0, 8).map((mid) => (
                            <button
                              key={mid}
                              type="button"
                              onClick={() => setCustomModelId(mid)}
                              className={`cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-mono ${
                                customModelId === mid
                                  ? 'border-[#0A84FF] bg-[#0A84FF]/10 font-semibold text-[#0A84FF]'
                                  : 'border-slate-900/10 bg-white/80 text-slate-700'
                              }`}
                            >
                              {mid}
                            </button>
                          ))}
                        </div>
                      )}

                      <div className="grid gap-2.5 sm:grid-cols-2">
                        <div className="flex flex-col gap-1">
                          <span className="text-[11px] font-semibold text-slate-500 uppercase">
                            {t.models.customModelIdLabel}
                          </span>
                          <GlassInput
                            size="sm"
                            value={customModelId}
                            onValueChange={setCustomModelId}
                            placeholder="qwen3:8b"
                            className="w-full"
                          />
                        </div>
                        <div className="flex flex-col gap-1">
                          <span className="text-[11px] font-semibold text-slate-500 uppercase">
                            {t.models.customApiKeyLabel}
                          </span>
                          <GlassInput
                            type="password"
                            size="sm"
                            value={customApiKey}
                            onValueChange={setCustomApiKey}
                            placeholder="sk-..."
                            className="w-full"
                          />
                        </div>
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="flex flex-col gap-1">
                        <span className="text-[11px] font-semibold text-slate-500 uppercase">
                          {t.models.customExePathLabel}
                        </span>
                        <GlassInput
                          size="sm"
                          value={customExePath}
                          onValueChange={setCustomExePath}
                          placeholder="C:\\Tools\\llama-server.exe"
                          className="w-full"
                        />
                      </div>
                      <div className="flex flex-col gap-1">
                        <span className="text-[11px] font-semibold text-slate-500 uppercase">
                          {t.models.customExtraArgsLabel}
                        </span>
                        <GlassInput
                          size="sm"
                          value={customExtraArgs}
                          onValueChange={setCustomExtraArgs}
                          placeholder="--ctx-size 8192 --flash-attn"
                          className="w-full"
                        />
                      </div>
                    </>
                  )}
                </div>

                <GlassDialogFooter>
                  <GlassDialogClose>{t.common.cancel}</GlassDialogClose>
                  <GlassButton
                    material="tinted"
                    className="h-12 rounded-full bg-[#0088ff] px-5 text-[15px] font-semibold text-white"
                    onClick={handleAddCustomEngine}
                    disabled={savingCustom || !customName.trim()}
                  >
                    {savingCustom ? t.common.loading : t.common.save}
                  </GlassButton>
                </GlassDialogFooter>
              </GlassDialogContent>
            </GlassDialog>

            <GlassDialog open={playgroundOpen} onOpenChange={setPlaygroundOpen}>
            <GlassDialogTrigger
              icon={<HugeiconsIcon icon={SparklesIcon} />}
              iconPosition="start"
            >
              {t.models.playgroundBtn}
            </GlassDialogTrigger>
            <GlassDialogContent className="w-[min(36rem,calc(100%-2rem))]">
              <GlassDialogIcon>
                <HugeiconsIcon icon={SparklesIcon} className="text-[#0A84FF]" />
              </GlassDialogIcon>
              <GlassDialogTitle>{t.models.playgroundTitle}</GlassDialogTitle>
              <GlassDialogDescription>{t.models.playgroundDesc}</GlassDialogDescription>

              <div className="min-h-0 space-y-3 overflow-y-auto p-0.5 pr-1">
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="flex flex-col gap-1">
                    <span className="text-[11px] font-semibold text-slate-500 uppercase">
                      {t.overview.selectModel}
                    </span>
                    <GlassInput
                      size="sm"
                      value={pgModel}
                      onValueChange={setPgModel}
                      placeholder={sampleModel}
                      className="w-full"
                    />
                  </label>
                  <div className="flex flex-col gap-1">
                    <span className="text-[11px] font-semibold text-slate-500 uppercase">
                      {t.models.reasoningEffort}
                    </span>
                    <GlassSelect
                      size="sm"
                      value={pgEffort}
                      onValueChange={setPgEffort}
                      ariaLabel={t.models.reasoningEffort}
                      options={[
                        { value: '', label: 'Default' },
                        { value: 'low', label: 'low' },
                        { value: 'medium', label: 'medium' },
                        { value: 'high', label: 'high' },
                      ]}
                    />
                  </div>
                </div>

                <label className="flex flex-col gap-1">
                  <span className="text-[11px] font-semibold text-slate-500 uppercase">
                    {t.models.promptLabel}
                  </span>
                  <textarea
                    rows={3}
                    value={pgPrompt}
                    onChange={(e) => setPgPrompt(e.target.value)}
                    className="w-full rounded-2xl border-2 border-slate-900/12 bg-white/80 p-3 text-sm text-slate-900 outline-none transition-colors focus:border-[#0A84FF]"
                  />
                </label>

                {pgOutput !== null && (
                  <div className="rounded-2xl border border-slate-900/8 bg-white/70 p-3">
                    <div className="mb-1 flex items-center justify-between text-[11px] font-semibold text-slate-500">
                      <span>{t.models.responseLabel}</span>
                      {pgMeta && <span className="font-mono text-[#0A84FF]">{pgMeta}</span>}
                    </div>
                    <pre className="max-h-48 overflow-y-auto whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-800">
                      {pgOutput}
                    </pre>
                  </div>
                )}
              </div>

              <GlassDialogFooter>
                <GlassDialogClose>{t.common.close}</GlassDialogClose>
                <GlassButton
                  material="tinted"
                  className="h-12 rounded-full bg-[#0088ff] px-5 text-[15px] font-semibold text-white"
                  onClick={handleRunPlayground}
                  disabled={pgRunning}
                >
                  {pgRunning ? t.common.loading : t.models.runInference}
                </GlassButton>
              </GlassDialogFooter>
            </GlassDialogContent>
          </GlassDialog>
          </div>
        </div>

        {job?.kind === 'engine_install' &&
          (job.status === 'running' || job.status === 'failed') && (
            <div className="mt-4">
              <EngineInstallProgress
                job={job}
                engineName={engines.find((e) => e.id === job.engine_id)?.display_name}
                variant="banner"
                onCancel={
                  job.engine_id ? () => void handleCancelInstallEngine(job.engine_id!) : undefined
                }
              />
            </div>
          )}

        <div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {engines.map((eng) => {
            const isRec = recommendedEngine === eng.id
            const showWslNotice =
              eng.id.toLowerCase().includes('vllm') || Boolean(eng.warning)
            const engJob =
              eng.install_job ??
              (job?.kind === 'engine_install' && job.engine_id === eng.id ? job : null)
            const isInstalling = engJob?.status === 'running' || busyEngineId === eng.id
            const installFailed = engJob?.status === 'failed'
            const pctLabel = Math.round(engJob?.progress ?? 0)
            return (
              <div
                key={eng.id}
                className={`flex flex-col justify-between rounded-2xl border p-4 transition ${
                  eng.running
                    ? 'border-[#0A84FF]/40 bg-[#0A84FF]/6'
                    : isInstalling
                      ? 'border-[#0A84FF]/30 bg-sky-50/45'
                      : 'border-white/75 bg-white/55'
                }`}
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-sm font-semibold text-slate-900">
                          {eng.display_name}
                        </span>
                        {isRec && (
                          <StatusPill tone="blue">{t.models.recommendedTag}</StatusPill>
                        )}
                        {eng.installed &&
                          (eng.install_source === 'system' || eng.install_source === 'scanned') && (
                            <StatusPill tone="emerald">{t.models.detectedLocalTag}</StatusPill>
                          )}
                        {eng.custom && (
                          <StatusPill tone="emerald">{t.models.customTag}</StatusPill>
                        )}
                      </div>
                      {eng.backend_variant && (
                        <div className="mt-0.5 text-[11px] text-slate-500">
                          {eng.backend_variant}
                        </div>
                      )}
                    </div>

                    <StatusPill
                      tone={
                        eng.running
                          ? 'emerald'
                          : isInstalling
                            ? 'blue'
                            : installFailed
                              ? 'rose'
                              : eng.installed
                                ? 'blue'
                                : 'neutral'
                      }
                    >
                      {eng.running
                        ? t.common.running
                        : isInstalling
                          ? fmtTemplate(t.models.installingBtn, { pct: pctLabel })
                          : installFailed
                            ? t.models.installStages.failed
                            : eng.installed
                              ? t.common.installed
                              : t.common.notInstalled}
                    </StatusPill>
                  </div>

                  <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-600">
                    {eng.license_spdx && <StatusPill>{eng.license_spdx}</StatusPill>}
                    {eng.supported_formats?.map((f) => (
                      <span
                        key={f}
                        className="rounded-md bg-slate-900/5 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase"
                      >
                        {f}
                      </span>
                    ))}
                  </div>

                  {engJob &&
                    (engJob.status === 'running' ||
                      engJob.status === 'failed' ||
                      (engJob.status === 'completed' && !eng.installed)) && (
                      <EngineInstallProgress
                        job={engJob}
                        variant="card"
                        onCancel={() => void handleCancelInstallEngine(eng.id)}
                      />
                    )}

                  {showWslNotice && (
                    <div className="mt-2.5 rounded-xl border border-amber-500/20 bg-amber-50/75 px-2.5 py-1.5 text-[11px] text-amber-800">
                      {eng.warning || t.models.wsl2Notice}
                    </div>
                  )}
                  {eng.reason && !eng.supported && (
                    <div className="mt-2 text-[11px] text-rose-600">{eng.reason}</div>
                  )}
                </div>

                <div className="mt-4 flex items-center justify-between gap-2 border-t border-slate-900/6 pt-3">
                  <span
                    className="truncate font-mono text-[11px] text-slate-400"
                    title={
                      (eng.installed && eng.executable_path) ||
                      eng.upstream_repo ||
                      eng.base_url ||
                      eng.id
                    }
                  >
                    {(eng.installed && eng.executable_path) ||
                      eng.upstream_repo ||
                      eng.base_url ||
                      eng.id}
                  </span>
                  <div className="flex shrink-0 items-center gap-1.5">
                    {!eng.installed && eng.supported && (
                      <GlassButton
                        size="sm"
                        disabled={isInstalling}
                        onClick={() => handleInstallEngine(eng.id)}
                      >
                        {isInstalling
                          ? fmtTemplate(t.models.installingBtn, { pct: pctLabel })
                          : installFailed
                            ? t.models.retryInstallBtn
                            : t.common.install}
                      </GlassButton>
                    )}
                    {eng.custom && (
                      <GlassButton
                        size="sm"
                        disabled={busyEngineId === eng.id}
                        onClick={() => handleDeleteCustomEngine(eng.id)}
                        icon={<HugeiconsIcon icon={Delete02Icon} />}
                        iconPosition="start"
                      >
                        {t.common.delete}
                      </GlassButton>
                    )}
                  </div>
                </div>
              </div>
            )
          })}
        </div>

        {byoEndpoints.length > 0 && (
          <div className="mt-5 border-t border-slate-900/8 pt-4">
            <div className="mb-2 text-xs font-semibold tracking-wide text-slate-500 uppercase">
              {t.models.byoTitle}
            </div>
            <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
              {byoEndpoints.map((ep) => (
                <div
                  key={ep.id}
                  className="flex items-center justify-between rounded-2xl border border-white/75 bg-white/55 px-3.5 py-2.5 text-xs"
                >
                  <div className="min-w-0">
                    <div className="truncate font-semibold text-slate-900">{ep.name}</div>
                    <div className="truncate font-mono text-[11px] text-slate-500">
                      {ep.base_url}
                    </div>
                  </div>
                  <StatusPill tone={ep.healthy === false ? 'rose' : 'emerald'}>
                    {ep.healthy === false ? 'Offline' : t.common.ready}
                  </StatusPill>
                </div>
              ))}
            </div>
          </div>
        )}
      </GlassCard>

      {/* Model Hub + Inspect Custom Repo + Scan Local */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <CategoryIcon category="vram" size={32} />
            <div>
              <h2 className="text-base font-semibold text-slate-900">{t.models.hubTitle}</h2>
              <p className="text-xs text-slate-500">
                {catalog.length} catalog · {localModels.length} local
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <GlassTabs<'catalog' | 'remote' | 'local'>
              aria-label="Model view"
              size="sm"
              value={hubView}
              onValueChange={setHubView}
              options={[
                { value: 'catalog', label: t.models.catalogTab },
                { value: 'remote', label: t.models.remoteTab },
                { value: 'local', label: t.models.localTab },
              ]}
            />

            <GlassButton
              size="sm"
              icon={<HugeiconsIcon icon={FolderSearchIcon} />}
              iconPosition="start"
              onClick={() => void handleAutoScanLocal()}
              disabled={autoScanningLocal}
            >
              {autoScanningLocal ? t.common.loading : t.models.autoScanLocalBtn}
            </GlassButton>

            <GlassDialog open={scanOpen} onOpenChange={setScanOpen}>
              <GlassDialogTrigger
                size="sm"
                icon={<HugeiconsIcon icon={Add01Icon} />}
                iconPosition="start"
              >
                {t.models.addManualPathBtn}
              </GlassDialogTrigger>
              <GlassDialogContent>
                <GlassDialogIcon>
                  <HugeiconsIcon icon={FolderSearchIcon} className="text-[#0A84FF]" />
                </GlassDialogIcon>
                <GlassDialogTitle>{t.models.scanLocalTitle}</GlassDialogTitle>
                <GlassDialogDescription>{t.models.scanLocalDesc}</GlassDialogDescription>
                {scanDirs.length > 0 && (
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-semibold text-slate-500">
                      {t.models.savedScanDirsLabel}
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {scanDirs.map((dir) => (
                        <span
                          key={dir}
                          className="max-w-full truncate rounded-full border border-slate-900/10 bg-white/80 px-2.5 py-0.5 font-mono text-[11px] text-slate-700"
                          title={dir}
                        >
                          {dir}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
                <div className="min-h-0 overflow-y-auto p-0.5">
                  <textarea
                    rows={4}
                    value={scanDirsText}
                    onChange={(e) => setScanDirsText(e.target.value)}
                    placeholder={t.models.scanDirsPlaceholder}
                    className="w-full rounded-2xl border-2 border-slate-900/12 bg-white/80 p-3 font-mono text-xs text-slate-900 outline-none transition-colors focus:border-[#0A84FF]"
                  />
                </div>
                <GlassDialogFooter>
                  <GlassDialogClose>{t.common.cancel}</GlassDialogClose>
                  <GlassButton
                    material="tinted"
                    className="h-12 rounded-full bg-[#0088ff] px-5 text-[15px] font-semibold text-white"
                    onClick={handleScanLocal}
                    disabled={scanning || !scanDirsText.trim()}
                  >
                    {scanning ? t.common.loading : t.models.scanAndRememberBtn}
                  </GlassButton>
                </GlassDialogFooter>
              </GlassDialogContent>
            </GlassDialog>
          </div>
        </div>

        {/* Tab 1: Curated Catalog */}
        {hubView === 'catalog' && (
          <>
            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <GlassInput
                size="sm"
                value={search}
                onValueChange={setSearch}
                placeholder={t.models.searchPlaceholder}
                start={<HugeiconsIcon icon={Search01Icon} />}
                className="w-full sm:w-72"
              />

              <GlassTabs<'all' | FitTier>
                aria-label="Fit tier filter"
                size="sm"
                value={fitFilter}
                onValueChange={setFitFilter}
                options={[
                  { value: 'all', label: t.common.all },
                  { value: 'green', label: t.common.green },
                  { value: 'yellow', label: t.common.yellow },
                  { value: 'red', label: t.common.red },
                ]}
              />
            </div>

            {search.trim() && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-slate-900/8 bg-white/55 px-3.5 py-2 text-xs text-slate-600">
                <span>
                  {fmtTemplate(t.models.searchInRemoteHint, { q: search.trim() })}
                </span>
                <GlassButton
                  size="sm"
                  onClick={() => {
                    const q = search.trim()
                    setHubView('remote')
                    void handleInspect(q)
                  }}
                >
                  {t.models.remoteTab}
                </GlassButton>
              </div>
            )}

            <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {filteredCatalog.length === 0 ? (
                <div className="col-span-full rounded-2xl border border-white/70 bg-white/45 p-8 text-center text-sm text-slate-500">
                  {t.common.noData}
                </div>
              ) : (
                filteredCatalog.map((m) => (
                  <div
                    key={m.id}
                    className="flex flex-col justify-between rounded-2xl border border-white/80 bg-white/60 p-4"
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="truncate text-sm font-semibold text-slate-900">
                            {m.name ?? m.id}
                          </div>
                          {m.repo_id && (
                            <div className="truncate font-mono text-[11px] text-slate-500">
                              {m.repo_id}
                            </div>
                          )}
                        </div>
                        <FitBadge tier={m.fit_tier} vramMib={m.estimated_vram_mib} />
                      </div>

                      {m.description && (
                        <p className="mt-2 line-clamp-2 text-xs text-slate-600">
                          {m.description}
                        </p>
                      )}

                      <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
                        {m.quant && <StatusPill>{m.quant}</StatusPill>}
                        {m.format && <StatusPill>{m.format}</StatusPill>}
                        {m.license_spdx &&
                          (m.license_url ? (
                            <a
                              href={m.license_url}
                              target="_blank"
                              rel="noreferrer"
                              className="rounded-full border border-slate-900/10 bg-white/70 px-2 py-0.5 font-semibold text-slate-700 hover:text-[#0A84FF]"
                            >
                              {m.license_spdx}
                            </a>
                          ) : (
                            <StatusPill>{m.license_spdx}</StatusPill>
                          ))}
                        {typeof m.est_tok_s === 'number' && (
                          <span className="font-mono text-[11px] font-semibold text-slate-700">
                            {fmtTemplate(t.models.estSpeed, { v: m.est_tok_s })}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="mt-4 flex items-center justify-between gap-2 border-t border-slate-900/6 pt-3">
                      <span className="text-[11px] text-slate-400">
                        {formatBytes(m.size_bytes)}
                      </span>
                      <div className="flex items-center gap-2">
                        {m.installed ? (
                          <GlassButton
                            size="sm"
                            material="tinted"
                            className="bg-[#0A84FF] text-white"
                            icon={<HugeiconsIcon icon={PlayIcon} />}
                            iconPosition="start"
                            onClick={() => handleActivateModel(m.id, m.quant)}
                          >
                            {t.common.activate}
                          </GlassButton>
                        ) : (
                          <GlassButton
                            size="sm"
                            icon={<HugeiconsIcon icon={Download04Icon} />}
                            iconPosition="start"
                            onClick={() =>
                              handlePull({
                                source: m.source ?? 'hf',
                                repo_id: m.repo_id ?? m.id,
                                variant_name: m.filename_hint || m.quant || 'default',
                                model_id: m.id,
                                total_bytes: m.size_bytes,
                                format: m.format,
                              })
                            }
                          >
                            {t.common.pull}
                          </GlassButton>
                        )}
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </>
        )}

        {/* Tab 2: Remote Search & Variant Inspector */}
        {hubView === 'remote' && (
          <div className="mt-5 rounded-2xl border border-white/80 bg-white/50 p-4">
            <div className="mb-2 text-xs font-semibold text-slate-700">
              {t.models.inspectTitle}
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <GlassTabs<'hf' | 'modelscope'>
                aria-label="Inspect source"
                size="sm"
                value={inspectSource}
                onValueChange={(next) => {
                  setInspectSource(next)
                  setSearchResults(null)
                  setInspectResult(null)
                  setRemoteError(null)
                }}
                options={[
                  { value: 'hf', label: 'Hugging Face' },
                  { value: 'modelscope', label: 'ModelScope' },
                ]}
              />
              <GlassInput
                size="md"
                value={inspectRepo}
                onValueChange={setInspectRepo}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && inspectRepo.trim() && !inspecting) {
                    e.preventDefault()
                    void handleInspect()
                  }
                }}
                placeholder={t.models.inspectPlaceholder}
                className="min-w-[240px] flex-1"
              />
              <GlassButton
                material="tinted"
                className="bg-[#0A84FF] text-white"
                onClick={() => void handleInspect()}
                disabled={inspecting || !inspectRepo.trim()}
              >
                {inspecting ? t.common.loading : t.models.searchBtn}
              </GlassButton>
            </div>

            {!inspectResult && searchResults === null && (
              <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs">
                <span className="text-slate-500">{t.models.quickTopicsLabel}</span>
                {['Qwen3', 'DeepSeek', 'Kimi', 'Llama-3.1', 'Gemma-3'].map((topic) => (
                  <button
                    key={topic}
                    type="button"
                    onClick={() => void handleInspect(topic)}
                    className="cursor-pointer rounded-full border border-slate-900/10 bg-white/80 px-2.5 py-0.5 text-[11px] font-medium text-slate-700 hover:border-[#0A84FF] hover:text-[#0A84FF]"
                  >
                    {topic}
                  </button>
                ))}
              </div>
            )}

            {remoteError && (
              <div className="mt-3 rounded-xl border border-rose-500/20 bg-rose-50/80 px-3 py-2 text-xs text-rose-700">
                {remoteError}
              </div>
            )}

            {inspectResult ? (
              <div className="mt-4 space-y-3 border-t border-slate-900/8 pt-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    {searchResults && searchResults.length > 0 && (
                      <GlassButton
                        size="sm"
                        icon={<HugeiconsIcon icon={ArrowLeft02Icon} />}
                        iconPosition="start"
                        onClick={() => setInspectResult(null)}
                      >
                        {t.models.backToResults}
                      </GlassButton>
                    )}
                    <span className="font-semibold text-slate-900">{inspectResult.repo_id}</span>
                    {inspectResult.license_spdx && (
                      <StatusPill>{inspectResult.license_spdx}</StatusPill>
                    )}
                    {inspectResult.gated && (
                      <StatusPill tone="amber">{t.models.gatedTag}</StatusPill>
                    )}
                  </div>

                  <GlassTabs<'all' | FitTier>
                    aria-label="Variant fit filter"
                    size="sm"
                    value={fitFilter}
                    onValueChange={setFitFilter}
                    options={[
                      { value: 'all', label: t.common.all },
                      { value: 'green', label: t.common.green },
                      { value: 'yellow', label: t.common.yellow },
                      { value: 'red', label: t.common.red },
                    ]}
                  />
                </div>
                <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                  {inspectResult.variants
                    .filter((v) => fitFilter === 'all' || v.fit_tier === fitFilter)
                    .map((v) => {
                      const shardCount = Array.isArray(v.shards)
                        ? v.shards.length
                        : (v.shards ?? 0)
                      return (
                        <div
                          key={v.name}
                          className="flex flex-col justify-between rounded-xl border border-white/80 bg-white/75 p-3 text-xs"
                        >
                          <div>
                            <div className="flex items-start justify-between gap-2">
                              <span className="min-w-0 font-semibold break-all text-slate-900">
                                {v.name}
                              </span>
                              <FitBadge tier={v.fit_tier} vramMib={v.estimated_vram_mib} />
                            </div>
                            <div className="mt-1.5 flex flex-wrap gap-1.5 text-[11px] text-slate-500">
                              {v.quant && <span>{v.quant}</span>}
                              {v.format && <span>· {v.format}</span>}
                              {v.total_bytes && <span>· {formatBytes(v.total_bytes)}</span>}
                              {shardCount > 1 && (
                                <span>
                                  · {shardCount} {t.models.shardsLabel}
                                </span>
                              )}
                              {v.has_mmproj && (
                                <StatusPill tone="blue">{t.models.mmprojTag}</StatusPill>
                              )}
                            </div>
                            {v.reason && (
                              <div className="mt-1 text-[11px] text-slate-500">{v.reason}</div>
                            )}
                          </div>
                          <div className="mt-3 flex justify-end">
                            <GlassButton
                              size="sm"
                              icon={<HugeiconsIcon icon={Download04Icon} />}
                              iconPosition="start"
                              onClick={() =>
                                handlePull({
                                  source: inspectSource,
                                  repo_id: inspectResult.repo_id,
                                  variant_name: v.name,
                                  files: v.files,
                                  total_bytes: v.total_bytes,
                                  format: v.format,
                                })
                              }
                            >
                              {t.common.pull}
                            </GlassButton>
                          </div>
                        </div>
                      )
                    })}
                </div>
              </div>
            ) : (
              searchResults !== null && (
                <div className="mt-4 space-y-2 border-t border-slate-900/8 pt-3">
                  <div className="flex items-center justify-between text-xs font-semibold text-slate-700">
                    <span>
                      {t.models.searchResultsTitle} ({searchResults.length})
                    </span>
                  </div>
                  {searchResults.length === 0 ? (
                    <div className="rounded-xl border border-white/80 bg-white/70 p-4 text-center text-xs text-slate-500">
                      {t.common.noData}
                    </div>
                  ) : (
                    <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
                      {searchResults.map((item) => (
                        <div
                          key={item.repo_id}
                          className="flex flex-col justify-between rounded-xl border border-white/80 bg-white/75 p-3 text-xs"
                        >
                          <div>
                            <div className="truncate font-semibold text-slate-900">
                              {item.name}
                            </div>
                            <div className="truncate font-mono text-[11px] text-slate-500">
                              {item.repo_id}
                            </div>
                            <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
                              <span>↓ {item.downloads.toLocaleString()}</span>
                              <span>★ {item.likes.toLocaleString()}</span>
                              {item.license_spdx && item.license_spdx !== 'UNKNOWN' && (
                                <StatusPill>{item.license_spdx}</StatusPill>
                              )}
                            </div>
                          </div>
                          <div className="mt-3 flex justify-end">
                            <GlassButton
                              size="sm"
                              disabled={inspecting}
                              onClick={() => void handleInspectDirect(item.repo_id)}
                            >
                              {t.models.inspectFilesBtn}
                            </GlassButton>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )
            )}
          </div>
        )}

        {/* Tab 3: Local Models */}
        {hubView === 'local' && (
          <>
            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <GlassInput
                size="sm"
                value={search}
                onValueChange={setSearch}
                placeholder={t.models.searchPlaceholder}
                start={<HugeiconsIcon icon={Search01Icon} />}
                className="w-full sm:w-72"
              />

              <GlassTabs<'all' | FitTier>
                aria-label="Local fit filter"
                size="sm"
                value={fitFilter}
                onValueChange={setFitFilter}
                options={[
                  { value: 'all', label: t.common.all },
                  { value: 'green', label: t.common.green },
                  { value: 'yellow', label: t.common.yellow },
                  { value: 'red', label: t.common.red },
                ]}
              />
            </div>

            <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {filteredLocal.length === 0 ? (
                <div className="col-span-full space-y-3 rounded-2xl border border-white/70 bg-white/45 p-8 text-center text-sm text-slate-600">
                  <p>{localModels.length === 0 ? t.models.localEmptyHint : t.common.noData}</p>
                  {localModels.length === 0 && (
                    <div className="flex flex-wrap items-center justify-center gap-2">
                      <GlassButton
                        size="sm"
                        material="tinted"
                        className="bg-[#0A84FF] text-white"
                        icon={<HugeiconsIcon icon={FolderSearchIcon} />}
                        iconPosition="start"
                        onClick={() => void handleAutoScanLocal()}
                        disabled={autoScanningLocal}
                      >
                        {autoScanningLocal ? t.common.loading : t.models.autoScanLocalBtn}
                      </GlassButton>
                      <GlassButton
                        size="sm"
                        icon={<HugeiconsIcon icon={Add01Icon} />}
                        iconPosition="start"
                        onClick={() => setScanOpen(true)}
                      >
                        {t.models.addManualPathBtn}
                      </GlassButton>
                    </div>
                  )}
                </div>
              ) : (
                filteredLocal.map((m) => (
                  <div
                    key={m.id}
                    className="flex flex-col justify-between rounded-2xl border border-white/80 bg-white/60 p-4"
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0">
                          <div className="truncate text-sm font-semibold text-slate-900">
                            {m.name ?? m.id}
                          </div>
                          {m.path && (
                            <div className="truncate font-mono text-[11px] text-slate-500">
                              {m.path}
                            </div>
                          )}
                        </div>
                        {m.fit_tier && (
                          <FitBadge tier={m.fit_tier} vramMib={m.estimated_vram_mib} />
                        )}
                      </div>
                      <div className="mt-2 flex flex-wrap gap-1.5 text-[11px]">
                        {m.quant && <StatusPill>{m.quant}</StatusPill>}
                        {m.format && <StatusPill>{m.format}</StatusPill>}
                        {m.size_bytes && <StatusPill>{formatBytes(m.size_bytes)}</StatusPill>}
                      </div>
                    </div>
                    <div className="mt-4 flex items-center justify-end gap-2 border-t border-slate-900/6 pt-3">
                      <GlassButton
                        size="sm"
                        icon={<HugeiconsIcon icon={Delete02Icon} />}
                        iconPosition="start"
                        onClick={() => {
                          setDeleteDiskFiles(true)
                          setDeleteTarget(m)
                        }}
                      >
                        {t.common.delete}
                      </GlassButton>
                      <GlassButton
                        size="sm"
                        material="tinted"
                        className="bg-[#0A84FF] text-white"
                        icon={<HugeiconsIcon icon={PlayIcon} />}
                        iconPosition="start"
                        onClick={() => handleActivateModel(m.id, m.quant)}
                      >
                        {t.common.activate}
                      </GlassButton>
                    </div>
                  </div>
                ))
              )}
            </div>
          </>
        )}

        <GlassDialog
          open={deleteTarget !== null}
          onOpenChange={(open) => {
            if (!open) setDeleteTarget(null)
          }}
        >
          <GlassDialogContent>
            <GlassDialogIcon>
              <HugeiconsIcon icon={Delete02Icon} className="text-rose-500" />
            </GlassDialogIcon>
            <GlassDialogTitle>{t.models.deleteModelTitle}</GlassDialogTitle>
            <GlassDialogDescription>{t.models.deleteModelDesc}</GlassDialogDescription>
            {deleteTarget && (
              <div className="space-y-3">
                <div className="rounded-2xl border border-slate-900/8 bg-white/70 px-3.5 py-2.5 text-xs">
                  <div className="font-semibold text-slate-900">
                    {deleteTarget.name ?? deleteTarget.id}
                  </div>
                  {deleteTarget.path && (
                    <div className="mt-0.5 truncate font-mono text-[11px] text-slate-500">
                      {deleteTarget.path}
                    </div>
                  )}
                </div>
                <div className="flex items-center justify-between rounded-2xl border border-slate-900/8 bg-white/55 px-3.5 py-2.5">
                  <span className="text-xs font-medium text-slate-800">
                    {t.models.deleteFilesToggle}
                  </span>
                  <AppleSwitch
                    checked={deleteDiskFiles}
                    onChange={setDeleteDiskFiles}
                    label={t.models.deleteFilesToggle}
                  />
                </div>
              </div>
            )}
            <GlassDialogFooter>
              <GlassDialogClose>{t.common.cancel}</GlassDialogClose>
              <GlassButton
                material="tinted"
                className="h-12 rounded-full bg-rose-600 px-5 text-[15px] font-semibold text-white"
                onClick={handleConfirmDeleteLocalModel}
                disabled={deletingModel}
              >
                {deletingModel ? t.common.loading : t.common.delete}
              </GlassButton>
            </GlassDialogFooter>
          </GlassDialogContent>
        </GlassDialog>
      </GlassCard>

      {/* Bottom Grid: Download Queue + Connect Hub */}
      <div ref={downloadsSectionRef} className="grid gap-4 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-5">
          <div className="flex items-center gap-2.5">
            <CategoryIcon category="cloud" size={30} />
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                {t.models.downloadsTitle}
              </h2>
              <p className="text-xs text-slate-500">{downloads.length} active</p>
            </div>
          </div>

          <div className="mt-4 space-y-3">
            {downloads.length === 0 ? (
              <div className="rounded-2xl border border-white/75 bg-white/45 p-6 text-center text-xs text-slate-500">
                {t.models.noDownloads}
              </div>
            ) : (
              downloads.map((dl) => {
                const pct = Math.min(100, Math.max(0, dl.progress_pct ?? 0))
                const st = (dl.status || '').toLowerCase()
                const isRunningDl = st === 'downloading' || st === 'queued'
                const canResume = st === 'paused' || st === 'cancelled' || st === 'failed'
                const tone =
                  st === 'cancelled' || st === 'failed'
                    ? 'rose'
                    : st === 'paused'
                      ? 'amber'
                      : st === 'completed'
                        ? 'emerald'
                        : 'blue'
                return (
                  <div
                    key={dl.id}
                    className="rounded-2xl border border-white/80 bg-white/60 p-3.5"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="truncate text-xs font-semibold text-slate-900">
                          {dl.repo_id ?? dl.model_id ?? dl.id}
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {dl.variant_name ?? dl.status}
                        </div>
                      </div>
                      <StatusPill tone={tone}>{dl.status}</StatusPill>
                    </div>

                    <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-slate-900/10">
                      <div
                        className="h-full rounded-full bg-[#0A84FF] transition-all duration-300"
                        style={{ width: `${pct}%` }}
                      />
                    </div>

                    <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 tabular-nums">
                      <span>
                        {pct.toFixed(1)}% ·{' '}
                        {typeof dl.speed_mb_s === 'number'
                          ? `${dl.speed_mb_s.toFixed(1)} MB/s`
                          : '—'}{' '}
                        · ETA {formatEta(dl.eta_seconds)}
                      </span>
                      <div className="flex items-center gap-1.5">
                        {isRunningDl && (
                          <GlassButton
                            size="sm"
                            onClick={() => handleDownloadAction(dl.id, 'pause')}
                            icon={<HugeiconsIcon icon={PauseIcon} />}
                            iconPosition="start"
                          >
                            {t.common.pause}
                          </GlassButton>
                        )}
                        {canResume && (
                          <GlassButton
                            size="sm"
                            onClick={() => handleDownloadAction(dl.id, 'resume')}
                            icon={<HugeiconsIcon icon={PlayIcon} />}
                            iconPosition="start"
                          >
                            {st === 'paused' ? t.common.resume : t.common.retry}
                          </GlassButton>
                        )}
                        <GlassButton
                          size="sm"
                          onClick={() => void handleDeleteDownload(dl.id)}
                          icon={<HugeiconsIcon icon={Delete02Icon} />}
                          iconPosition="start"
                          aria-label={t.common.delete}
                        >
                          {t.common.delete}
                        </GlassButton>
                      </div>
                    </div>
                  </div>
                )
              })
            )}
          </div>
        </GlassCard>

        <GlassCard className="p-6 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <CategoryIcon category="ide" size={30} />
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  {t.models.connectHubTitle}
                </h2>
                <p className="text-xs text-slate-500">{t.models.connectHubDesc}</p>
              </div>
            </div>
            <CopySnippetButton text={connectSnippet} />
          </div>

          <div className="mt-4 overflow-x-auto pb-1">
            <GlassTabs<ConnectClient>
              aria-label="Connect client"
              size="sm"
              value={connectClient}
              onValueChange={setConnectClient}
              options={[
                { value: 'opencode', label: 'OpenCode' },
                { value: 'claude', label: 'Claude Code' },
                { value: 'cursor', label: 'Cursor' },
                { value: 'cline', label: 'Cline' },
                { value: 'cherry', label: 'Cherry Studio' },
                { value: 'openwebui', label: 'Open WebUI' },
                { value: 'curl', label: 'cURL' },
                { value: 'python', label: 'Python' },
              ]}
            />
          </div>

          <pre className="as-code-dark mt-3 max-h-56 overflow-auto rounded-2xl border border-slate-900/10 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-sky-100">
            {connectSnippet}
          </pre>
        </GlassCard>
      </div>
    </div>
  )
}
