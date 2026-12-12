import { useEffect, useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { Download04Icon } from '@hugeicons/core-free-icons'

import { api, ApiError } from '@/api/client'
import type { UsageResponse } from '@/api/types'
import { CategoryIcon, mapRawCategory } from '@/components/CategoryIcons'
import { SplineAreaChart, type SplinePoint } from '@/components/Charts'
import { StatusPill } from '@/components/GlassUIHelpers'
import { GlassButton } from '@/components/liquid-glass/glass-button'
import { GlassCard } from '@/components/liquid-glass/glass-card'
import { GlassTabs } from '@/components/liquid-glass/glass-tabs'
import { toast } from '@/components/liquid-glass/glass-toast'
import { useI18n } from '@/i18n'

type RangeKey = '24h' | '7d' | '30d'

export function MonitorTab() {
  const { t } = useI18n()
  const [range, setRange] = useState<RangeKey>('24h')
  const [usage, setUsage] = useState<UsageResponse | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    let active = true
    setLoading(true)
    api
      .getUsage(range)
      .then((res) => {
        if (active) setUsage(res)
      })
      .catch((err) => {
        if (active) {
          toast.error(err instanceof ApiError ? err.message : 'Failed to load usage telemetry')
        }
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [range])

  const splineData: SplinePoint[] = useMemo(() => {
    const pts = usage?.timeseries ?? []
    return pts.map((p) => ({
      label: p.label ?? p.timestamp,
      value: Number.isFinite(p.tokens)
        ? (p.tokens ?? 0)
        : Number.isFinite(p.requests)
          ? (p.requests ?? 0)
          : 0,
    }))
  }, [usage])

  const summary = usage?.summary
  const clients = usage?.by_client ?? []
  const maxClientTokens = Math.max(1, ...clients.map((c) => c.tokens || c.requests || 0))

  return (
    <div className="space-y-6">
      {/* Header + Range + CSV Export */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <CategoryIcon category="benchmark" size={34} />
            <div>
              <h1 className="text-lg font-semibold text-slate-900">{t.monitor.title}</h1>
              <p className="text-xs text-slate-500">{t.monitor.subtitle}</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <GlassTabs<RangeKey>
              aria-label="Usage range"
              size="sm"
              value={range}
              onValueChange={setRange}
              options={[
                { value: '24h', label: t.monitor.range24h },
                { value: '7d', label: t.monitor.range7d },
                { value: '30d', label: t.monitor.range30d },
              ]}
            />

            <GlassButton asChild size="sm" icon={<HugeiconsIcon icon={Download04Icon} />} iconPosition="start">
              <a href={api.getUsageExportUrl(range)} download={`adrianserve-usage-${range}.csv`}>
                {t.common.exportCsv}
              </a>
            </GlassButton>
          </div>
        </div>
      </GlassCard>

      {/* 4 KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <GlassCard className="p-5">
          <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
            {t.monitor.kpiRequests}
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900 tabular-nums">
            {(summary?.total_requests ?? 0).toLocaleString()}
          </div>
        </GlassCard>

        <GlassCard className="p-5">
          <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
            {t.monitor.kpiTokens}
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900 tabular-nums">
            {(summary?.total_tokens ?? 0).toLocaleString()}
          </div>
        </GlassCard>

        <GlassCard className="p-5">
          <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
            {t.monitor.kpiTtft}
          </div>
          <div className="mt-2 flex items-baseline gap-1">
            <span className="text-2xl font-semibold text-slate-900 tabular-nums">
              {typeof summary?.avg_ttft_ms === 'number' ? Math.round(summary.avg_ttft_ms) : '—'}
            </span>
            <span className="text-xs font-medium text-slate-500">ms</span>
          </div>
        </GlassCard>

        <GlassCard className="p-5">
          <div className="text-xs font-semibold tracking-wide text-slate-500 uppercase">
            {t.monitor.kpiTps}
          </div>
          <div className="mt-2 flex items-baseline gap-1">
            <span className="text-2xl font-semibold text-slate-900 tabular-nums">
              {typeof summary?.avg_tps === 'number' ? summary.avg_tps.toFixed(1) : '—'}
            </span>
            <span className="text-xs font-medium text-slate-500">tok/s</span>
          </div>
        </GlassCard>
      </div>

      {/* Spline Area Chart + Client Attribution */}
      <div className="grid gap-4 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-8">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-900">
              {t.monitor.chartTitle}
            </h2>
            {loading && <span className="text-xs text-slate-400">{t.common.loading}</span>}
          </div>

          <SplineAreaChart
            data={splineData}
            height={230}
            unit="tok"
            emptyLabel={t.common.noData}
          />
        </GlassCard>

        <GlassCard className="p-6 lg:col-span-4">
          <h2 className="text-base font-semibold text-slate-900">
            {t.monitor.clientAttribution}
          </h2>
          <div className="mt-4 space-y-3">
            {clients.length === 0 ? (
              <div className="rounded-2xl border border-white/70 bg-white/45 p-6 text-center text-xs text-slate-500">
                {t.common.noData}
              </div>
            ) : (
              clients.map((c) => {
                const val = c.tokens || c.requests || 0
                const pct = Math.min(100, (val / maxClientTokens) * 100)
                return (
                  <div key={c.client} className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <div className="flex items-center gap-2 font-semibold text-slate-800">
                        <CategoryIcon category={mapRawCategory(c.category || c.client)} size={22} />
                        <span className="truncate">{c.client}</span>
                      </div>
                      <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                        {c.requests} req · {c.tokens.toLocaleString()} tok
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-900/8">
                      <div
                        className="h-full rounded-full bg-[#0A84FF]"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                )
              })
            )}
          </div>
        </GlassCard>
      </div>

      {/* Model Table + Recent Requests */}
      <div className="grid gap-4 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-5">
          <h2 className="text-base font-semibold text-slate-900">
            {t.monitor.modelBreakdown}
          </h2>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-900/8 text-[11px] font-semibold text-slate-500 uppercase">
                  <th className="pb-2">{t.monitor.colModel}</th>
                  <th className="pb-2 text-right">{t.monitor.colTokens}</th>
                  <th className="pb-2 text-right">{t.monitor.colSpeed}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-900/6">
                {(usage?.by_model ?? []).length === 0 ? (
                  <tr>
                    <td colSpan={3} className="py-6 text-center text-slate-500">
                      {t.common.noData}
                    </td>
                  </tr>
                ) : (
                  usage?.by_model.map((m) => (
                    <tr key={m.model}>
                      <td className="py-2.5 pr-2 font-semibold text-slate-800">{m.model}</td>
                      <td className="py-2.5 text-right font-mono text-slate-600 tabular-nums">
                        {m.tokens.toLocaleString()}
                      </td>
                      <td className="py-2.5 text-right font-mono text-[#0A84FF] tabular-nums">
                        {typeof m.avg_tps === 'number' ? `${m.avg_tps.toFixed(1)}` : '—'}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </GlassCard>

        <GlassCard className="p-6 lg:col-span-7">
          <h2 className="text-base font-semibold text-slate-900">
            {t.monitor.recentRequests}
          </h2>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-900/8 text-[11px] font-semibold text-slate-500 uppercase">
                  <th className="pb-2">{t.monitor.colTime}</th>
                  <th className="pb-2">{t.monitor.colModel}</th>
                  <th className="pb-2">{t.monitor.colClient}</th>
                  <th className="pb-2 text-right">{t.monitor.colTtft}</th>
                  <th className="pb-2 text-right">{t.monitor.colTokens}</th>
                  <th className="pb-2 text-right">{t.monitor.colStatus}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-900/6">
                {(usage?.recent ?? []).length === 0 ? (
                  <tr>
                    <td colSpan={6} className="py-6 text-center text-slate-500">
                      {t.common.noData}
                    </td>
                  </tr>
                ) : (
                  usage?.recent.map((r, i) => (
                    <tr key={r.id ?? i}>
                      <td className="py-2.5 pr-2 font-mono text-[11px] text-slate-500 tabular-nums">
                        {r.timestamp ?? '—'}
                      </td>
                      <td className="py-2.5 pr-2 font-semibold text-slate-800">
                        {r.model ?? '—'}
                      </td>
                      <td className="py-2.5 pr-2 text-slate-600">{r.client ?? '—'}</td>
                      <td className="py-2.5 text-right font-mono text-slate-700 tabular-nums">
                        {typeof r.ttft_ms === 'number' ? `${Math.round(r.ttft_ms)} ms` : '—'}
                      </td>
                      <td className="py-2.5 text-right font-mono text-slate-700 tabular-nums">
                        {typeof r.tokens === 'number' ? r.tokens.toLocaleString() : '—'}
                      </td>
                      <td className="py-2.5 text-right">
                        <StatusPill
                          tone={
                            String(r.status ?? '200').startsWith('2') || r.status === 'ok'
                              ? 'emerald'
                              : 'rose'
                          }
                        >
                          {String(r.status ?? '200')}
                        </StatusPill>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </GlassCard>
      </div>
    </div>
  )
}
