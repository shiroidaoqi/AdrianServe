export type FitTier = 'green' | 'yellow' | 'red'

export type HardwareProfile = {
  gpu_name?: string
  gpus?: Array<{ name?: string; vram_mib?: number; vendor?: string; driver?: string }>
  vram_total_mib?: number
  vram_free_mib?: number
  cpu_name?: string
  cpu_cores?: number
  ram_total_mib?: number
  os?: string
  arch?: string
  backend_capabilities?: string[]
  recommended_backend?: string
}

export type GpuMetrics = {
  name?: string
  vram_used_mib?: number
  vram_total_mib?: number
  weights_mib?: number
  kv_cache_mib?: number
  overhead_mib?: number
  utilization_pct?: number
  temp_c?: number
  power_w?: number
  tps_history?: number[]
  current_tps?: number
}

export type LifecycleState = {
  idle_unload_minutes: number
  game_mode_locked: boolean
  engine_state?: string
  idle_seconds?: number
}

export type SystemHealth = {
  healthy?: boolean
  status?: string
  warnings?: string[]
  checks?: Array<{ name: string; ok: boolean; detail?: string }>
}

export type EngineInstallJob = {
  id?: string
  kind?: string
  engine_id?: string
  status?: 'running' | 'completed' | 'failed' | 'cancelled' | string
  stage?: string
  progress?: number
  filename?: string | null
  downloaded_bytes?: number | null
  total_bytes?: number | null
  speed_bps?: number | null
  eta_seconds?: number | null
  connections?: number | null
  file_index?: number | null
  file_count?: number | null
  message?: string
  error?: string | null
}

export type BackgroundJob = EngineInstallJob | null

export type TuningParams = {
  ctx_size?: number
  n_gpu_layers?: number
  batch_size?: number
  ubatch_size?: number
  threads?: number
  parallel?: number
  flash_attn?: boolean
  kv_cache_type?: string
  mlock?: boolean
  rope_freq_scale?: number
  gpu_memory_utilization?: number
  tensor_parallel_size?: number
  [key: string]: unknown
}

export type EngineProfileKind =
  | 'llamacpp'
  | 'strata'
  | 'vllm_sglang'
  | 'managed_daemon'
  | 'external_api'
  | 'custom_binary'

export type EngineTuningCapabilities = {
  profile_kind: EngineProfileKind
  supported_params: string[]
  max_ctx_size: number
  supports_live_vram_estimate: boolean
  note_en: string
  note_zh: string
}

export type StatusResponse = {
  authenticated: boolean
  auth_required: boolean
  auth_mode?: string
  onboarding_completed: boolean
  hardware?: HardwareProfile
  active_engine?: string | null
  active_model?: string | null
  active_quant?: string | null
  tuning?: TuningParams
  lifecycle: LifecycleState
  gpu_metrics?: GpuMetrics
  system_health?: SystemHealth
  job?: BackgroundJob
  pending_tickets_count?: number
  listen_host?: string
  models_dir?: string
  version?: string
}

export type EngineInfo = {
  id: string
  display_name: string
  license_spdx?: string
  upstream_repo?: string
  supported: boolean
  backend_variant?: string
  installed: boolean
  install_source?: 'managed' | 'system' | 'scanned' | 'custom' | 'external' | string | null
  running: boolean
  warning?: string | null
  reason?: string | null
  supported_formats?: string[]
  custom?: boolean
  kind?: 'builtin' | 'openai_endpoint' | 'local_binary' | string
  tuning_capabilities?: EngineTuningCapabilities
  install_job?: EngineInstallJob | null
  base_url?: string | null
  default_model?: string | null
  executable_path?: string | null
}

export type EnginesResponse = {
  engines: EngineInfo[]
  recommended_engine?: string
}

export type ScanEnginesResponse = EnginesResponse & {
  ok: boolean
  found: Array<{ engine_id: string; executable_path: string; source: string }>
  added: number
}

export type DownloadSettings = {
  mirror_region: 'auto' | 'global' | 'cn' | string
  github_mirror: string
  proxy_url: string
  download_connections: number
}

export type ModelCatalogItem = {
  id: string
  name?: string
  repo_id?: string
  ms_repo?: string
  source?: 'hf' | 'modelscope' | string
  quant?: string
  filename_hint?: string
  format?: string
  size_bytes?: number
  fit_tier: FitTier
  estimated_vram_mib: number
  license_spdx?: string
  license_url?: string
  recommended_tuning?: TuningParams
  est_tok_s?: number
  description?: string
  tags?: string[]
  installed?: boolean
}

export type LocalModelItem = {
  id: string
  name?: string
  path?: string
  format?: string
  quant?: string
  size_bytes?: number
  fit_tier?: FitTier
  estimated_vram_mib?: number
}

export type ByoEndpoint = {
  id: string
  name: string
  base_url: string
  model?: string
  healthy?: boolean
}

export type ModelsResponse = {
  catalog: ModelCatalogItem[]
  local: LocalModelItem[]
  byo_endpoints?: ByoEndpoint[]
  scan_dirs?: string[]
}

export type InspectVariant = {
  name: string
  quant?: string
  format?: string
  total_bytes?: number
  shards?: string[] | number
  files?: Array<{ path: string; size_bytes?: number; sha256?: string | null }>
  has_mmproj?: boolean
  fit_tier: FitTier
  estimated_vram_mib?: number
  reason?: string
}

export type InspectResponse = {
  repo_id: string
  license_spdx?: string
  gated?: boolean
  variants: InspectVariant[]
}

export type SearchRepoItem = {
  source: string
  repo_id: string
  name: string
  downloads: number
  likes: number
  license_spdx?: string
  tags?: string[]
}

export type SearchModelsResponse = {
  source: string
  query: string
  results: SearchRepoItem[]
}

export type DownloadItem = {
  id: string
  model_id?: string
  repo_id?: string
  variant_name?: string
  status: string
  progress_pct?: number
  downloaded_bytes?: number
  total_bytes?: number
  speed_mb_s?: number
  eta_seconds?: number
}

export type DownloadTicket = {
  id: string
  source?: string
  repo_id?: string
  variant_name?: string
  model_id?: string
  requested_by?: string
  created_at?: string
  status?: string
  estimated_vram_mib?: number
  fit_tier?: FitTier
}

export type DownloadsResponse = {
  active: DownloadItem[]
  tickets: DownloadTicket[]
}

export type PreviewFit = {
  fit_tier?: FitTier
  estimated_vram_mib?: number
  total_vram_mib?: number
  estimated_ram_mib?: number
  total_ram_mib?: number
  weights_mib?: number
  kv_cache_mib?: number
  overhead_mib?: number
  headroom_mib?: number
  recommended_max_ctx?: number
  engine_max_ctx?: number
  memory_basis?: 'vram' | 'vram_ram_hybrid' | 'ram' | string
  notes?: string[]
}

export type LkgSnapshot = {
  id?: string
  timestamp?: string
  tuning?: TuningParams
  benchmark_tps?: number
}

export type RecipeItem = {
  id?: string
  title: string
  contributor?: string
  hardware?: string
  model?: string
  tuning: TuningParams
  notes?: string
}

export type TuningResponse = {
  active_tuning: TuningParams
  solver_baseline?: TuningParams
  preview_fit?: PreviewFit
  lkg_available?: boolean
  lkg_history?: LkgSnapshot[]
  presets_from_recipes?: RecipeItem[]
  active_model?: string | null
  active_engine?: string | null
  target_engine?: string
  target_engine_name?: string
  engine_capabilities?: EngineTuningCapabilities
  engine_running?: boolean
  estimated_for_model?: string
  hardware_vram_mib?: number
  hardware_ram_mib?: number
  hardware_cpu_cores?: number
  recommended_max_ctx?: number
  engine_max_ctx?: number
  memory_basis?: 'vram' | 'vram_ram_hybrid' | 'ram' | string
}

export type ProposeTuningResponse = {
  valid: boolean
  errors?: string[]
  diff?: Record<string, { from: unknown; to: unknown }>
  preview_fit?: PreviewFit
}

export type BenchmarkRun = {
  id?: string
  timestamp?: string
  model?: string
  engine?: string
  prompt_tokens?: number
  max_tokens?: number
  pp_tps?: number
  tg_tps?: number
  ttft_ms?: number
  total_ms?: number
  status?: string
  error?: string | null
  tuning?: TuningParams
}

export type UsageSummary = {
  total_requests?: number
  total_tokens?: number
  prompt_tokens?: number
  completion_tokens?: number
  avg_ttft_ms?: number
  avg_tps?: number
  error_rate_pct?: number
}

export type UsageTimeseriesPoint = {
  timestamp: string
  label?: string
  requests?: number
  tokens?: number
  avg_tps?: number
  avg_ttft_ms?: number
}

export type UsageResponse = {
  range: '24h' | '7d' | '30d'
  summary: UsageSummary
  by_model: Array<{ model: string; requests: number; tokens: number; avg_tps?: number; avg_ttft_ms?: number }>
  by_client: Array<{ client: string; category?: string; requests: number; tokens: number }>
  timeseries: UsageTimeseriesPoint[]
  recent: Array<{
    id?: string
    timestamp?: string
    model?: string
    client?: string
    tokens?: number
    ttft_ms?: number
    tps?: number
    status?: string | number
  }>
}

export type SelfTestResponse = {
  ok: boolean
  checks: Array<{ name: string; ok: boolean; detail?: string; duration_ms?: number }>
  probe?: { ok: boolean; response?: string; latency_ms?: number; tps?: number }
}

export type AuditEvent = {
  id?: string
  timestamp?: string
  event?: string
  action?: string
  actor?: string
  source?: string
  outcome?: string
  detail?: string
}

export type BoostCandidate = {
  pid: number
  name: string
  rss_mib: number
  category?: string
}

export type BoostPreviewResponse = {
  enabled: boolean
  dry_run_default: boolean
  targets: string[]
  whitelist: string[]
  candidates: BoostCandidate[]
  total_reclaimable_mib?: number
}

export type IntegrationsResponse = {
  new_api?: { enabled: boolean; base_url?: string; api_key_set?: boolean }
  prometheus?: { enabled: boolean; path?: string }
  webhook?: { enabled: boolean; url?: string; events?: string[] }
  proxy_snippets?: {
    nginx?: string
    caddy?: string
  }
}
