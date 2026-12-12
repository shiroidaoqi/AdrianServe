import type { EngineInstallJob } from '@/api/types'
import { fmtTemplate, useI18n } from '@/i18n'

function formatBytes(bytes?: number | null): string {
  if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes <= 0) return '0 B'
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`
  return `${Math.round(bytes)} B`
}

function formatSpeed(bps?: number | null): string | null {
  if (typeof bps !== 'number' || !Number.isFinite(bps) || bps <= 0) return null
  if (bps >= 1024 * 1024) return `${(bps / (1024 * 1024)).toFixed(1)} MB/s`
  return `${Math.round(bps / 1024)} KB/s`
}

function formatEta(secs?: number | null): string | null {
  if (typeof secs !== 'number' || !Number.isFinite(secs) || secs <= 0) return null
  const s = Math.round(secs)
  if (s >= 60) {
    const mins = Math.floor(s / 60)
    const rem = s % 60
    return `${mins}m ${rem}s`
  }
  return `${s}s`
}

const INDETERMINATE_STAGES = new Set([
  'starting',
  'resolving',
  'verifying',
  'extracting',
  'creating_venv',
  'installing_packages',
])

export function EngineInstallProgress({
  job,
  engineName,
  variant = 'card',
  onCancel,
}: {
  job: EngineInstallJob
  engineName?: string
  variant?: 'card' | 'banner'
  onCancel?: () => void
}) {
  const { t } = useI18n()
  const status = job.status || 'running'
  const stageKey = (job.stage || (status === 'failed' ? 'failed' : 'starting')) as keyof typeof t.models.installStages
  const stageLabel = t.models.installStages[stageKey] ?? job.message ?? stageKey
  const pct = Math.max(0, Math.min(100, Math.round(job.progress ?? 0)))
  const isRunning = status === 'running'
  const isFailed = status === 'failed'
  const isCancelled = status === 'cancelled'
  const isCompleted = status === 'completed'
  const isIndeterminate = isRunning && INDETERMINATE_STAGES.has(stageKey)

  const fileSuffix =
    typeof job.file_count === 'number' && job.file_count > 1 && typeof job.file_index === 'number'
      ? ` (${job.file_index}/${job.file_count})`
      : ''

  const hasBytes = typeof job.total_bytes === 'number' && job.total_bytes > 0
  const downloadedLabel =
    typeof job.downloaded_bytes === 'number' && job.downloaded_bytes > 0
      ? hasBytes
        ? `${formatBytes(job.downloaded_bytes)} / ${formatBytes(job.total_bytes)}`
        : formatBytes(job.downloaded_bytes)
      : null
  const speedLabel = formatSpeed(job.speed_bps)
  const etaVal = formatEta(job.eta_seconds)
  const etaLabel = etaVal ? fmtTemplate(t.models.etaLabel, { t: etaVal }) : null
  const streamBadge =
    isRunning &&
    stageKey === 'downloading' &&
    typeof job.connections === 'number' &&
    job.connections > 1
      ? fmtTemplate(t.models.streamsBadge, { n: job.connections })
      : null
  const metricsParts = [downloadedLabel, speedLabel, etaLabel, streamBadge].filter(Boolean)

  const containerCls = isFailed
    ? 'border-rose-500/25 bg-rose-50/80 text-rose-800'
    : isCancelled
      ? 'border-slate-900/12 bg-slate-100/80 text-slate-600'
      : isCompleted
        ? 'border-emerald-500/25 bg-emerald-50/80 text-emerald-800'
        : 'border-[#0A84FF]/20 bg-sky-50/80 text-slate-800'

  const barFillCls = isFailed
    ? 'bg-rose-500'
    : isCancelled
      ? 'bg-slate-400'
      : isCompleted
        ? 'bg-emerald-500'
        : isIndeterminate
          ? 'animate-pulse bg-gradient-to-r from-[#0A84FF] via-[#38BDF8] to-[#6366F1]'
          : 'bg-gradient-to-r from-[#0A84FF] to-[#38BDF8]'

  const visualWidth = isFailed || isCompleted ? 100 : isCancelled ? 0 : Math.max(isIndeterminate ? 12 : 4, pct)

  return (
    <div
      className={`rounded-2xl border ${
        variant === 'banner' ? 'px-4 py-3' : 'mt-2.5 px-3 py-2.5'
      } text-xs transition-all ${containerCls}`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="truncate font-semibold">
          {variant === 'banner' && (engineName || job.engine_id)
            ? `${engineName || job.engine_id} · `
            : ''}
          {stageLabel}
          {fileSuffix}
        </span>
        <div className="flex shrink-0 items-center gap-2">
          {!isFailed && !isCancelled && (
            <span className="font-mono font-semibold tabular-nums">{pct}%</span>
          )}
          {isRunning && onCancel && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation()
                onCancel()
              }}
              className="cursor-pointer rounded-full border border-slate-900/12 bg-white/80 px-2 py-0.5 text-[10px] font-semibold text-slate-700 transition hover:border-rose-300 hover:bg-rose-50 hover:text-rose-700"
            >
              {t.models.cancelInstallBtn}
            </button>
          )}
        </div>
      </div>

      {!isCancelled && (
        <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-slate-900/10">
          <div
            className={`h-full rounded-full transition-all duration-300 ${barFillCls}`}
            style={{ width: `${visualWidth}%` }}
          />
        </div>
      )}

      {isFailed ? (
        <div className="mt-1.5 line-clamp-2 text-[11px] leading-snug text-rose-700">
          {job.error || job.message}
        </div>
      ) : (
        (metricsParts.length > 0 || job.filename) &&
        !isCancelled && (
          <div className="mt-1.5 flex items-center justify-between gap-2 font-mono text-[10px] text-slate-600">
            <span className="truncate">{metricsParts.join(' · ') || '—'}</span>
            {job.filename && <span className="max-w-[40%] truncate text-slate-400">{job.filename}</span>}
          </div>
        )
      )}
    </div>
  )
}
