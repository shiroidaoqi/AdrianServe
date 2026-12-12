import { useCallback, useEffect, useRef, useState } from 'react'

import { api, ApiError } from '@/api/client'
import type {
  ByoEndpoint,
  DownloadItem,
  DownloadTicket,
  EngineInfo,
  EngineInstallJob,
  LocalModelItem,
  ModelCatalogItem,
  StatusResponse,
} from '@/api/types'
import { BrandMark } from '@/components/BrandMark'
import { PastelWallpaper } from '@/components/PastelWallpaper'
import { TopBar, type NavTab } from '@/components/TopBar'
import { GlassCard } from '@/components/liquid-glass/glass-card'
import { GlassToaster, toast } from '@/components/liquid-glass/glass-toast'
import { I18nProvider, useI18n } from '@/i18n'
import { LoginView } from '@/views/LoginView'
import { ModelsEnginesTab } from '@/views/ModelsEnginesTab'
import { MonitorTab } from '@/views/MonitorTab'
import { OnboardingWizard } from '@/views/OnboardingWizard'
import { OverviewTab } from '@/views/OverviewTab'
import { SystemPluginsTab } from '@/views/SystemPluginsTab'
import { TuningLabTab } from '@/views/TuningLabTab'

function ConsoleShell() {
  const { t } = useI18n()
  const [status, setStatus] = useState<StatusResponse | null>(null)
  const [bootError, setBootError] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const [activeTab, setActiveTab] = useState<NavTab>('overview')
  const [replayOnboarding, setReplayOnboarding] = useState(false)

  const [engines, setEngines] = useState<EngineInfo[]>([])
  const [recommendedEngine, setRecommendedEngine] = useState<string | undefined>(undefined)
  const [catalog, setCatalog] = useState<ModelCatalogItem[]>([])
  const [localModels, setLocalModels] = useState<LocalModelItem[]>([])
  const [modelScanDirs, setModelScanDirs] = useState<string[]>([])
  const [byoEndpoints, setByoEndpoints] = useState<ByoEndpoint[]>([])
  const [downloads, setDownloads] = useState<DownloadItem[]>([])
  const [tickets, setTickets] = useState<DownloadTicket[]>([])

  const downloadsSectionRef = useRef<HTMLDivElement | null>(null)

  const refreshCore = useCallback(async () => {
    setRefreshing(true)
    try {
      const st = await api.getStatus()
      setStatus(st)
      setBootError(null)

      if ((!st.auth_required || st.authenticated) && st.onboarding_completed) {
        const [engRes, modRes, dlRes] = await Promise.all([
          api.getEngines().catch(() => null),
          api.getModels().catch(() => null),
          api.getDownloads().catch(() => null),
        ])
        if (engRes) {
          setEngines(engRes.engines ?? [])
          setRecommendedEngine(engRes.recommended_engine)
        }
        if (modRes) {
          setCatalog(modRes.catalog ?? [])
          setLocalModels(modRes.local ?? [])
          setModelScanDirs(modRes.scan_dirs ?? [])
          setByoEndpoints(modRes.byo_endpoints ?? [])
        }
        if (dlRes) {
          setDownloads(dlRes.active ?? [])
          setTickets(dlRes.tickets ?? [])
        }
      }
    } catch (err) {
      setBootError(err instanceof ApiError ? err.message : 'Unable to reach AdrianServe API')
    } finally {
      setRefreshing(false)
    }
  }, [])

  useEffect(() => {
    void refreshCore()
  }, [refreshCore])

  const isConsoleReady = Boolean(
    status && (!status.auth_required || status.authenticated) && status.onboarding_completed,
  )

  // Periodic background status & download refresh + live SSE stream
  useEffect(() => {
    if (!isConsoleReady) return

    let lastRefreshAt = 0
    let debounceTimer: ReturnType<typeof setTimeout> | null = null

    const pollNow = () => {
      api
        .getStatus()
        .then((st) => setStatus(st))
        .catch(() => {})
      api
        .getDownloads()
        .then((dl) => {
          setDownloads(dl.active ?? [])
          setTickets(dl.tickets ?? [])
        })
        .catch(() => {})
      api
        .getEngines()
        .then((eng) => {
          setEngines(eng.engines ?? [])
          setRecommendedEngine(eng.recommended_engine)
        })
        .catch(() => {})
    }

    const scheduleSseRefresh = () => {
      const elapsed = Date.now() - lastRefreshAt
      if (elapsed >= 400) {
        lastRefreshAt = Date.now()
        pollNow()
        return
      }
      if (!debounceTimer) {
        debounceTimer = setTimeout(() => {
          debounceTimer = null
          lastRefreshAt = Date.now()
          pollNow()
        }, 400 - elapsed)
      }
    }

    const timer = setInterval(pollNow, 5000)

    let es: EventSource | null = null
    if (typeof EventSource !== 'undefined') {
      es = new EventSource('./api/v1/events')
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
            setStatus((prev) => (prev ? { ...prev, job: isCancelled ? null : jobPatch } : prev))
            setEngines((prev) =>
              prev.map((e) =>
                e.id === msg.engine_id ? { ...e, install_job: isCancelled ? null : jobPatch } : e,
              ),
            )
            if (msg.status === 'completed' || msg.status === 'failed' || isCancelled) {
              pollNow()
            }
            return
          }
          if (
            msg.type &&
            [
              'download_progress',
              'download_complete',
              'download_failed',
              'lifecycle',
              'tuning_applied',
              'tuning_rollback',
              'engine_install',
            ].includes(msg.type)
          ) {
            scheduleSseRefresh()
          }
        } catch {
          // ignore malformed SSE frame
        }
      }
    }

    return () => {
      clearInterval(timer)
      if (debounceTimer) clearTimeout(debounceTimer)
      es?.close()
    }
  }, [isConsoleReady])

  const handleLogout = async () => {
    try {
      await api.logout()
      toast.info(t.common.logout)
      await refreshCore()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Sign out failed')
    }
  }

  const jumpToDownloads = () => {
    setActiveTab('models')
    setTimeout(() => {
      downloadsSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 80)
  }

  if (!status && !bootError) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6">
        <GlassCard className="flex items-center gap-3.5 px-6 py-5">
          <BrandMark size={36} />
          <div className="text-sm font-semibold text-slate-800">{t.common.loading}</div>
        </GlassCard>
      </div>
    )
  }

  if (!status && bootError) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6">
        <GlassCard className="max-w-md space-y-4 p-7 text-center">
          <BrandMark size={44} className="mx-auto" />
          <h1 className="text-lg font-semibold text-slate-900">AdrianServe</h1>
          <p className="text-xs text-rose-700">{bootError}</p>
          <button
            type="button"
            onClick={() => void refreshCore()}
            className="rounded-full bg-[#0A84FF] px-5 py-2 text-xs font-semibold text-white"
          >
            {t.common.refresh}
          </button>
        </GlassCard>
      </div>
    )
  }

  if (status && status.auth_required && !status.authenticated) {
    return <LoginView onAuthenticated={refreshCore} />
  }

  if (status && (!status.onboarding_completed || replayOnboarding)) {
    return (
      <OnboardingWizard
        status={status}
        isReplay={replayOnboarding}
        onCompleted={async () => {
          setReplayOnboarding(false)
          await refreshCore()
        }}
      />
    )
  }

  if (!status) return null

  const activeDownloadCount = downloads.filter((d) =>
    ['queued', 'downloading', 'paused'].includes((d.status || '').toLowerCase()),
  ).length

  return (
    <div className="min-h-screen pb-14">
      <TopBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        status={status}
        activeDownloadsCount={activeDownloadCount}
        onOpenDownloads={jumpToDownloads}
        onRefresh={() => void refreshCore()}
        onLogout={() => void handleLogout()}
        refreshing={refreshing}
      />

      <main className="mx-auto max-w-[1400px] px-4 pt-6 sm:px-6">
        {activeTab === 'overview' && (
          <OverviewTab
            status={status}
            engines={engines}
            catalog={catalog}
            localModels={localModels}
            byoEndpoints={byoEndpoints}
            onRefresh={refreshCore}
            onJumpToTickets={() => setActiveTab('models')}
            onOpenModels={() => setActiveTab('models')}
          />
        )}

        {activeTab === 'models' && (
          <ModelsEnginesTab
            engines={engines}
            recommendedEngine={recommendedEngine}
            catalog={catalog}
            localModels={localModels}
            scanDirs={modelScanDirs}
            byoEndpoints={byoEndpoints}
            downloads={downloads}
            tickets={tickets}
            activeModel={status.active_model}
            activeEngine={status.active_engine}
            job={status.job}
            onRefresh={refreshCore}
            downloadsSectionRef={downloadsSectionRef}
          />
        )}

        {activeTab === 'tuning' && <TuningLabTab />}

        {activeTab === 'monitor' && <MonitorTab />}

        {activeTab === 'system' && (
          <SystemPluginsTab
            status={status}
            onRefresh={refreshCore}
            onReplayOnboarding={() => setReplayOnboarding(true)}
          />
        )}
      </main>
    </div>
  )
}

export function App() {
  return (
    <I18nProvider>
      <PastelWallpaper />
      <GlassToaster side="bottom" align="end" maxVisible={3} gather={false} offset={20} />
      <ConsoleShell />
    </I18nProvider>
  )
}

export default App
