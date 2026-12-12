import type {
  AuditEvent,
  BenchmarkRun,
  BoostPreviewResponse,
  DownloadSettings,
  DownloadsResponse,
  EngineInstallJob,
  EnginesResponse,
  InspectResponse,
  IntegrationsResponse,
  ModelsResponse,
  ProposeTuningResponse,
  RecipeItem,
  ScanEnginesResponse,
  SearchModelsResponse,
  SelfTestResponse,
  StatusResponse,
  TuningParams,
  TuningResponse,
  UsageResponse,
} from './types'

const BASE = './api/v1'

export class ApiError extends Error {
  status: number
  detail: unknown

  constructor(message: string, status: number, detail?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    Accept: 'application/json',
    ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
    ...((init?.headers as Record<string, string> | undefined) ?? {}),
  }

  const res = await fetch(`${BASE}${path}`, {
    credentials: 'same-origin',
    ...init,
    headers,
  })

  const text = await res.text()
  let parsed: unknown = null
  if (text) {
    try {
      parsed = JSON.parse(text)
    } catch {
      parsed = text
    }
  }

  if (!res.ok) {
    const msg =
      typeof parsed === 'object' && parsed !== null && ('error' in parsed || 'detail' in parsed || 'message' in parsed)
        ? String(
            (parsed as Record<string, unknown>).error ??
              (parsed as Record<string, unknown>).detail ??
              (parsed as Record<string, unknown>).message,
          )
        : `HTTP ${res.status}`
    throw new ApiError(msg, res.status, parsed)
  }

  return parsed as T
}

export const api = {
  // Auth & Onboarding & Status
  getStatus: () => request<StatusResponse>('/status'),
  login: (password: string) =>
    request<{ ok: boolean }>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ password }),
    }),
  logout: () =>
    request<{ ok: boolean }>('/auth/logout', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  completeOnboarding: (payload: {
    skip?: boolean
    mirror_region?: string
    github_mirror?: string
    download_connections?: number
    models_dir?: string
    engine_id?: string
    model_id?: string
    quant?: string
    tuning_patch?: TuningParams
    auth_mode?: string
    password?: string
    listen_host?: string
  }) =>
    request<{ ok: boolean; status?: StatusResponse }>('/onboarding/complete', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Engines & Models & Downloads
  getEngines: () => request<EnginesResponse>('/engines'),
  scanEngines: (directories?: string[]) =>
    request<ScanEnginesResponse>('/engines/scan', {
      method: 'POST',
      body: JSON.stringify(directories && directories.length > 0 ? { directories } : {}),
    }),
  getDownloadSettings: () => request<DownloadSettings>('/settings/download'),
  updateDownloadSettings: (payload: Partial<DownloadSettings>) =>
    request<{ ok: boolean } & DownloadSettings>('/settings/download', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  addCustomEngine: (payload: {
    display_name: string
    kind: 'openai_endpoint' | 'local_binary'
    base_url?: string
    default_model?: string
    api_key?: string
    executable_path?: string
    extra_args?: string[]
    supported_formats?: string[]
  }) =>
    request<{ ok: boolean; engine?: unknown }>('/engines/custom', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteCustomEngine: (id: string) =>
    request<{ ok: boolean; deleted_id: string }>(`/engines/custom/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  probeCustomEndpoint: (base_url: string, api_key?: string) =>
    request<{ ok: boolean; base_url?: string; models?: string[]; error?: string }>(
      '/engines/custom/probe',
      {
        method: 'POST',
        body: JSON.stringify({ base_url, api_key }),
      },
    ),
  installEngine: (id: string) =>
    request<{
      ok: boolean
      job_id?: string
      already_running?: boolean
      job?: EngineInstallJob
    }>(`/engines/${encodeURIComponent(id)}/install`, {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  cancelEngineInstall: (id: string) =>
    request<{ ok: boolean; engine_id: string; cancelled: boolean; job?: EngineInstallJob }>(
      `/engines/${encodeURIComponent(id)}/install/cancel`,
      {
        method: 'POST',
        body: JSON.stringify({}),
      },
    ),
  activateEngine: (id: string, payload: { model_id: string; quant?: string; base_url?: string }) =>
    request<{ ok: boolean; message?: string }>(`/engines/${encodeURIComponent(id)}/activate`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  probeSources: () =>
    request<{ latencies_ms: Record<string, number | null> }>('/sources/probe'),
  getModels: () => request<ModelsResponse>('/models'),
  deleteLocalModel: (id: string, delete_files = true) =>
    request<{ ok: boolean; deleted_id: string }>(
      `/models/local/${encodeURIComponent(id)}?delete_files=${delete_files ? 'true' : 'false'}`,
      { method: 'DELETE' },
    ),
  searchModels: (source: 'hf' | 'modelscope', query: string, limit = 12) =>
    request<SearchModelsResponse>('/models/search', {
      method: 'POST',
      body: JSON.stringify({ source, query, limit }),
    }),
  inspectModel: (source: 'hf' | 'modelscope', repo_id: string) =>
    request<InspectResponse>('/models/inspect', {
      method: 'POST',
      body: JSON.stringify({ source, repo_id }),
    }),
  scanModels: (directories?: string[], includeCaches = true) =>
    request<{ ok?: boolean; found: unknown[]; added: number; saved_dirs?: string[] }>(
      '/models/scan',
      {
        method: 'POST',
        body: JSON.stringify({
          ...(directories && directories.length > 0 ? { directories } : {}),
          include_caches: includeCaches,
        }),
      },
    ),
  pullModel: (payload: {
    source: string
    repo_id: string
    variant_name: string
    model_id?: string
    files?: Array<{ path: string; size_bytes?: number; sha256?: string | null }>
    total_bytes?: number
    format?: string
  }) =>
    request<{ ok: boolean; ticket?: unknown }>('/models/pull', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getDownloads: () => request<DownloadsResponse>('/downloads'),
  downloadAction: (id: string, action: 'pause' | 'resume' | 'cancel' | 'approve' | 'reject' | 'delete') =>
    request<{ ok: boolean }>(`/downloads/${encodeURIComponent(id)}/${action}`, {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  deleteDownload: (id: string, delete_files = true) =>
    request<{ ok: boolean; deleted_files?: number }>(
      `/downloads/${encodeURIComponent(id)}?delete_files=${delete_files ? 'true' : 'false'}`,
      { method: 'DELETE' },
    ),
  testPlayground: (payload: { model: string; prompt: string; reasoning_effort?: string }) =>
    request<{
      ok?: boolean
      output?: string
      response?: string
      content?: string
      ttft_ms?: number
      tps?: number
      tokens?: number
    }>('/playground/test', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  // Tuning Lab, Benchmark, Recipes
  getTuning: (engineId?: string) =>
    request<TuningResponse>(
      engineId ? `/tuning?engine_id=${encodeURIComponent(engineId)}` : '/tuning',
    ),
  proposeTuning: (patch: TuningParams, engineId?: string) =>
    request<ProposeTuningResponse>('/tuning/propose', {
      method: 'POST',
      body: JSON.stringify(engineId ? { patch, engine_id: engineId } : { patch }),
    }),
  applyTuning: (patch: TuningParams, run_smoke = false) =>
    request<{
      ok: boolean
      rolled_back?: boolean
      error?: string
      active_tuning?: TuningParams
      benchmark?: BenchmarkRun
    }>('/tuning/apply', {
      method: 'POST',
      body: JSON.stringify({ patch, run_smoke }),
    }),
  rollbackTuning: () =>
    request<{ ok: boolean; active_tuning?: TuningParams }>('/tuning/rollback', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  autoTune: () =>
    request<{
      ok: boolean
      trials?: number
      best_patch?: TuningParams
      committed?: boolean
      best_benchmark?: BenchmarkRun
    }>('/tuning/auto', {
      method: 'POST',
      body: JSON.stringify({}),
    }),
  getBenchmarkRuns: () => request<{ runs: BenchmarkRun[] }>('/benchmark/runs'),
  clearBenchmarks: () =>
    request<{ ok: boolean; deleted: number }>('/benchmark/runs', {
      method: 'DELETE',
    }),
  runBenchmark: (payload: { prompt_tokens?: number; max_tokens?: number }) =>
    request<{ ok: boolean; run: BenchmarkRun }>('/benchmark/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getRecipes: () => request<{ recipes: RecipeItem[] }>('/recipes'),
  exportRecipe: (title: string, contributor?: string) =>
    request<{ ok: boolean; yaml: string }>('/recipes/export', {
      method: 'POST',
      body: JSON.stringify({ title, contributor }),
    }),

  // Monitor & Telemetry
  getUsage: (range: '24h' | '7d' | '30d') =>
    request<UsageResponse>(`/usage?range=${encodeURIComponent(range)}`),
  getUsageExportUrl: (range: '24h' | '7d' | '30d') =>
    `${BASE}/usage/export?range=${encodeURIComponent(range)}&format=csv`,
  runSelfTest: (probe_inference: boolean) =>
    request<SelfTestResponse>('/self-test', {
      method: 'POST',
      body: JSON.stringify({ probe_inference }),
    }),
  getAudit: (limit = 30) => request<{ events: AuditEvent[] }>(`/audit?limit=${limit}`),

  // System, Lifecycle, Boost & Integrations
  setGameMode: (locked: boolean) =>
    request<{ ok: boolean; locked: boolean }>('/lifecycle/game-mode', {
      method: 'POST',
      body: JSON.stringify({ locked }),
    }),
  setIdleUnload: (minutes: number) =>
    request<{ ok: boolean; minutes: number }>('/lifecycle/idle-unload', {
      method: 'POST',
      body: JSON.stringify({ minutes }),
    }),
  updateSecurity: (payload: { host: string; auth_mode: string; password?: string }) =>
    request<{ ok: boolean }>('/security/config', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getBoostPreview: () => request<BoostPreviewResponse>('/boost/preview'),
  updateBoostConfig: (payload: { enabled: boolean; targets: string[]; whitelist: string[] }) =>
    request<{ ok: boolean }>('/boost/config', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  executeBoost: (dry_run = true) =>
    request<{
      ok: boolean
      dry_run?: boolean
      candidates?: Array<{ pid: number; name: string; rss_mib: number; category?: string }>
      reclaimed_mib?: number
      affected?: number
    }>('/boost/execute', {
      method: 'POST',
      body: JSON.stringify({ dry_run }),
    }),
  getIntegrations: () => request<IntegrationsResponse>('/integrations'),
  updateIntegrations: (payload: Record<string, unknown>) =>
    request<{ ok: boolean; integrations?: IntegrationsResponse }>('/integrations/update', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
}
