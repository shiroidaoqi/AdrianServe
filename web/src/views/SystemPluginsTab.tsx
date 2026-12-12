import { useEffect, useMemo, useState } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import {
  FlashIcon,
  PlayIcon,
  Shield01Icon,
} from '@hugeicons/core-free-icons'

import { api, ApiError } from '@/api/client'
import type {
  AuditEvent,
  BoostCandidate,
  IntegrationsResponse,
  StatusResponse,
} from '@/api/types'
import { CategoryIcon, mapRawCategory } from '@/components/CategoryIcons'
import { AppleSwitch, CopySnippetButton, StatusPill } from '@/components/GlassUIHelpers'
import { GlassActionButton } from '@/components/liquid-glass/glass-action-button'
import { GlassButton } from '@/components/liquid-glass/glass-button'
import { GlassCard } from '@/components/liquid-glass/glass-card'
import { GlassInput } from '@/components/liquid-glass/glass-input'
import { GlassTabs } from '@/components/liquid-glass/glass-tabs'
import { toast } from '@/components/liquid-glass/glass-toast'
import { useI18n } from '@/i18n'

export function SystemPluginsTab({
  status,
  onRefresh,
  onReplayOnboarding,
}: {
  status: StatusResponse
  onRefresh: () => Promise<void> | void
  onReplayOnboarding?: () => void
}) {
  const { t } = useI18n()

  // Security
  const [host, setHost] = useState(status.listen_host ?? '127.0.0.1')
  const [authMode, setAuthMode] = useState<'none' | 'password'>(
    status.auth_mode === 'password' ? 'password' : 'none',
  )
  const [newPassword, setNewPassword] = useState('')

  // Boost
  const [boostEnabled, setBoostEnabled] = useState(false)
  const [targetsText, setTargetsText] = useState('')
  const [whitelistText, setWhitelistText] = useState('')
  const [candidates, setCandidates] = useState<BoostCandidate[]>([])
  const [boostBusy, setBoostBusy] = useState(false)

  // Integrations
  const [integrations, setIntegrations] = useState<IntegrationsResponse>({})
  const [newApiEnabled, setNewApiEnabled] = useState(false)
  const [newApiUrl, setNewApiUrl] = useState('')
  const [promEnabled, setPromEnabled] = useState(false)
  const [webhookEnabled, setWebhookEnabled] = useState(false)
  const [webhookUrl, setWebhookUrl] = useState('')
  const [proxyKind, setProxyKind] = useState<'nginx' | 'caddy'>('nginx')

  // Audit
  const [auditEvents, setAuditEvents] = useState<AuditEvent[]>([])

  // Download acceleration & mirrors
  const [mirrorRegion, setMirrorRegion] = useState<'auto' | 'global' | 'cn'>('auto')
  const [downloadConnections, setDownloadConnections] = useState<number>(6)
  const [githubMirror, setGithubMirror] = useState<string>('')
  const [proxyUrl, setProxyUrl] = useState<string>('')

  const loadAll = async () => {
    const [boostRes, intRes, audRes, dlRes] = await Promise.all([
      api.getBoostPreview().catch(() => null),
      api.getIntegrations().catch(() => null),
      api.getAudit(30).catch(() => null),
      api.getDownloadSettings().catch(() => null),
    ])
    if (dlRes) {
      if (dlRes.mirror_region === 'auto' || dlRes.mirror_region === 'global' || dlRes.mirror_region === 'cn') {
        setMirrorRegion(dlRes.mirror_region)
      }
      if (typeof dlRes.download_connections === 'number') {
        setDownloadConnections(dlRes.download_connections)
      }
      setGithubMirror(dlRes.github_mirror ?? '')
      setProxyUrl(dlRes.proxy_url ?? '')
    }
    if (boostRes) {
      setBoostEnabled(Boolean(boostRes.enabled))
      setTargetsText((boostRes.targets ?? []).join(', '))
      setWhitelistText((boostRes.whitelist ?? []).join(', '))
      setCandidates(boostRes.candidates ?? [])
    }
    if (intRes) {
      setIntegrations(intRes)
      setNewApiEnabled(Boolean(intRes.new_api?.enabled))
      setNewApiUrl(intRes.new_api?.base_url ?? '')
      setPromEnabled(Boolean(intRes.prometheus?.enabled))
      setWebhookEnabled(Boolean(intRes.webhook?.enabled))
      setWebhookUrl(intRes.webhook?.url ?? '')
    }
    if (audRes?.events) {
      setAuditEvents(audRes.events)
    }
  }

  useEffect(() => {
    void loadAll()
  }, [])

  const parseCsvList = (s: string) =>
    s
      .split(',')
      .map((x) => x.trim())
      .filter(Boolean)

  const handleSaveSecurity = async () => {
    try {
      await api.updateSecurity({
        host: host.trim() || '127.0.0.1',
        auth_mode: authMode,
        password: newPassword.trim() || undefined,
      })
      setNewPassword('')
      toast.success('Security configuration updated')
      await onRefresh()
      await loadAll()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Security update failed')
      throw err
    }
  }

  const handleScanBoost = async () => {
    setBoostBusy(true)
    try {
      await api.updateBoostConfig({
        enabled: boostEnabled,
        targets: parseCsvList(targetsText),
        whitelist: parseCsvList(whitelistText),
      })
      const res = await api.getBoostPreview()
      setCandidates(res.candidates ?? [])
      toast.info(
        `${res.candidates?.length ?? 0} candidate(s) (${Math.round(res.total_reclaimable_mib ?? 0)} MiB)`,
      )
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Process scan failed')
    } finally {
      setBoostBusy(false)
    }
  }

  const handleExecuteBoost = async () => {
    setBoostBusy(true)
    try {
      await api.updateBoostConfig({
        enabled: boostEnabled,
        targets: parseCsvList(targetsText),
        whitelist: parseCsvList(whitelistText),
      })
      const res = await api.executeBoost(false)
      toast.success(
        `Boost executed (${res.affected ?? 0} process(es), ${Math.round(res.reclaimed_mib ?? 0)} MiB)`,
      )
      await loadAll()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Boost execution failed')
    } finally {
      setBoostBusy(false)
    }
  }

  const handleSaveIntegrations = async () => {
    try {
      const res = await api.updateIntegrations({
        new_api: { enabled: newApiEnabled, base_url: newApiUrl.trim() },
        prometheus: { enabled: promEnabled },
        webhook: { enabled: webhookEnabled, url: webhookUrl.trim() },
      })
      if (res.integrations) setIntegrations(res.integrations)
      toast.success('Integrations saved')
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to update integrations')
      throw err
    }
  }

  const handleSaveDownloadSettings = async () => {
    try {
      await api.updateDownloadSettings({
        mirror_region: mirrorRegion,
        download_connections: downloadConnections,
        github_mirror: githubMirror.trim(),
        proxy_url: proxyUrl.trim(),
      })
      toast.success(t.system.downloadSavedToast)
      await onRefresh()
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : 'Failed to save download settings')
      throw err
    }
  }

  const proxySnippet = useMemo(() => {
    if (proxyKind === 'nginx') {
      return (
        integrations.proxy_snippets?.nginx ??
        `server {\n  listen 443 ssl;\n  server_name ai.example.local;\n\n  location / {\n    proxy_pass http://127.0.0.1:8088;\n    proxy_http_version 1.1;\n    proxy_set_header Host $host;\n    proxy_buffering off;\n  }\n}`
      )
    }
    return (
      integrations.proxy_snippets?.caddy ??
      `ai.example.local {\n  reverse_proxy 127.0.0.1:8088 {\n    flush_interval -1\n  }\n}`
    )
  }, [integrations.proxy_snippets, proxyKind])

  return (
    <div className="space-y-6">
      {/* Page Title */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <CategoryIcon category="plugin" size={34} />
            <div>
              <h1 className="text-lg font-semibold text-slate-900">{t.system.title}</h1>
              <p className="text-xs text-slate-500">{t.system.subtitle}</p>
            </div>
          </div>
          {onReplayOnboarding && (
            <GlassButton size="sm" onClick={onReplayOnboarding}>
              {t.system.replayOnboarding}
            </GlassButton>
          )}
        </div>
      </GlassCard>

      {/* Network & Security + Opt-In Process Boost */}
      <div className="grid gap-4 lg:grid-cols-12">
        <GlassCard className="p-6 lg:col-span-5">
          <div className="flex items-center gap-2.5">
            <CategoryIcon category="shield" size={30} />
            <h2 className="text-base font-semibold text-slate-900">
              {t.system.securityTitle}
            </h2>
          </div>

          <div className="mt-5 space-y-4">
            <div className="space-y-1.5">
              <span className="text-xs font-semibold text-slate-600">
                {t.system.hostLabel}
              </span>
              <GlassInput
                size="md"
                value={host}
                onValueChange={setHost}
                placeholder="127.0.0.1"
                className="w-full"
              />
            </div>

            <div className="space-y-1.5">
              <span className="text-xs font-semibold text-slate-600">
                {t.system.authModeLabel}
              </span>
              <div>
                <GlassTabs<'none' | 'password'>
                  aria-label={t.system.authModeLabel}
                  size="sm"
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
              <div className="space-y-1.5">
                <span className="text-xs font-semibold text-slate-600">
                  {t.system.newPasswordLabel}
                </span>
                <GlassInput
                  type="password"
                  size="md"
                  value={newPassword}
                  onValueChange={setNewPassword}
                  placeholder="••••••••"
                  className="w-full"
                />
              </div>
            )}

            <div className="flex justify-end pt-2">
              <GlassActionButton
                material="tinted"
                className="bg-[#0A84FF] text-white"
                icon={<HugeiconsIcon icon={Shield01Icon} />}
                pendingLabel={t.common.loading}
                successLabel={t.common.ready}
                onAction={handleSaveSecurity}
              >
                {t.system.saveSecurity}
              </GlassActionButton>
            </div>
          </div>
        </GlassCard>

        {/* Opt-In Process Boost */}
        <GlassCard className="p-6 lg:col-span-7">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <CategoryIcon category="process" size={30} />
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  {t.system.boostTitle}
                </h2>
                <p className="text-xs text-slate-500">{t.system.boostSubtitle}</p>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-slate-700">
                {boostEnabled ? t.common.enabled : t.common.disabled}
              </span>
              <AppleSwitch
                checked={boostEnabled}
                onChange={setBoostEnabled}
                label={t.system.boostEnableLabel}
              />
            </div>
          </div>

          <div className="mt-4 grid gap-3 sm:grid-cols-2">
            <div className="space-y-1.5">
              <span className="text-xs font-semibold text-slate-600">
                {t.system.targetsLabel}
              </span>
              <GlassInput
                size="sm"
                value={targetsText}
                onValueChange={setTargetsText}
                placeholder="browser-helper, indexer"
                className="w-full"
              />
            </div>
            <div className="space-y-1.5">
              <span className="text-xs font-semibold text-slate-600">
                {t.system.whitelistLabel}
              </span>
              <GlassInput
                size="sm"
                value={whitelistText}
                onValueChange={setWhitelistText}
                placeholder="sshd, explorer, systemd"
                className="w-full"
              />
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-end gap-2">
            <GlassButton size="sm" onClick={handleScanBoost} disabled={boostBusy}>
              {t.system.previewBoost}
            </GlassButton>
            <GlassButton
              size="sm"
              material="tinted"
              className="bg-[#0A84FF] text-white"
              icon={<HugeiconsIcon icon={FlashIcon} />}
              iconPosition="start"
              onClick={handleExecuteBoost}
              disabled={boostBusy || !boostEnabled}
            >
              {t.system.executeBoost}
            </GlassButton>
          </div>

          <div className="mt-4 space-y-2">
            <div className="text-xs font-semibold text-slate-600">
              {t.system.boostCandidates} ({candidates.length})
            </div>
            <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
              {candidates.length === 0 ? (
                <div className="rounded-xl border border-white/75 bg-white/45 p-4 text-center text-xs text-slate-500">
                  {t.common.noData}
                </div>
              ) : (
                candidates.map((c) => (
                  <div
                    key={`${c.pid}-${c.name}`}
                    className="flex items-center justify-between gap-2 rounded-xl border border-white/75 bg-white/60 px-3 py-2 text-xs"
                  >
                    <div className="flex items-center gap-2.5">
                      <CategoryIcon category={mapRawCategory(c.category)} size={24} />
                      <div>
                        <span className="font-semibold text-slate-900">{c.name}</span>
                        <span className="ml-2 font-mono text-[11px] text-slate-400">
                          PID {c.pid}
                        </span>
                      </div>
                    </div>
                    <span className="font-mono font-semibold text-slate-700 tabular-nums">
                      {Math.round(c.rss_mib)} MiB
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </GlassCard>
      </div>

      {/* Download Acceleration & Mirrors */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <CategoryIcon category="cloud" size={30} />
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                {t.system.downloadTitle}
              </h2>
              <p className="text-xs text-slate-500">{t.system.downloadDesc}</p>
            </div>
          </div>

          <GlassActionButton
            size="sm"
            material="tinted"
            className="bg-[#0A84FF] text-white"
            icon={<HugeiconsIcon icon={PlayIcon} />}
            pendingLabel={t.common.loading}
            successLabel={t.common.ready}
            onAction={handleSaveDownloadSettings}
          >
            {t.system.saveDownloadBtn}
          </GlassActionButton>
        </div>

        <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="space-y-1.5">
            <span className="text-xs font-semibold text-slate-600">
              {t.system.mirrorRegionLabel}
            </span>
            <div>
              <GlassTabs<'auto' | 'global' | 'cn'>
                aria-label={t.system.mirrorRegionLabel}
                size="sm"
                value={mirrorRegion}
                onValueChange={setMirrorRegion}
                options={[
                  { value: 'auto', label: t.onboarding.mirrorAuto },
                  { value: 'global', label: 'Global' },
                  { value: 'cn', label: 'CN' },
                ]}
              />
            </div>
          </div>

          <div className="space-y-1.5">
            <span className="text-xs font-semibold text-slate-600">
              {t.system.connectionsLabel}
            </span>
            <div className="flex flex-wrap gap-1.5">
              {[1, 4, 6, 8, 12].map((n) => (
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
            <span className="text-xs font-semibold text-slate-600">
              {t.system.githubMirrorLabel}
            </span>
            <GlassInput
              size="sm"
              value={githubMirror}
              onValueChange={setGithubMirror}
              placeholder="https://ghfast.top"
              className="w-full"
            />
          </div>

          <div className="space-y-1.5">
            <span className="text-xs font-semibold text-slate-600">
              {t.system.proxyUrlLabel}
            </span>
            <GlassInput
              size="sm"
              value={proxyUrl}
              onValueChange={setProxyUrl}
              placeholder="http://127.0.0.1:7890"
              className="w-full"
            />
          </div>
        </div>
      </GlassCard>

      {/* Optional Integrations & Reverse Proxy */}
      <GlassCard className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <CategoryIcon category="mcp" size={30} />
            <h2 className="text-base font-semibold text-slate-900">
              {t.system.integrationsTitle}
            </h2>
          </div>

          <GlassActionButton
            size="sm"
            material="tinted"
            className="bg-[#0A84FF] text-white"
            icon={<HugeiconsIcon icon={PlayIcon} />}
            pendingLabel={t.common.loading}
            successLabel={t.common.ready}
            onAction={handleSaveIntegrations}
          >
            {t.system.saveIntegrations}
          </GlassActionButton>
        </div>

        <div className="mt-5 grid gap-5 lg:grid-cols-12">
          <div className="space-y-4 lg:col-span-6">
            {/* New API */}
            <div className="rounded-2xl border border-white/75 bg-white/55 p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-900">
                  {t.system.newApiLabel}
                </span>
                <AppleSwitch
                  checked={newApiEnabled}
                  onChange={setNewApiEnabled}
                  label={t.system.newApiLabel}
                />
              </div>
              {newApiEnabled && (
                <div className="mt-3">
                  <GlassInput
                    size="sm"
                    value={newApiUrl}
                    onValueChange={setNewApiUrl}
                    placeholder="https://relay.example.local/v1"
                    className="w-full"
                  />
                </div>
              )}
            </div>

            {/* Prometheus */}
            <div className="flex items-center justify-between rounded-2xl border border-white/75 bg-white/55 p-4">
              <div>
                <div className="text-xs font-semibold text-slate-900">
                  {t.system.prometheusLabel}
                </div>
                <div className="font-mono text-[11px] text-slate-500">
                  {integrations.prometheus?.path ?? '/metrics'}
                </div>
              </div>
              <AppleSwitch
                checked={promEnabled}
                onChange={setPromEnabled}
                label={t.system.prometheusLabel}
              />
            </div>

            {/* Webhook */}
            <div className="rounded-2xl border border-white/75 bg-white/55 p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-slate-900">
                  {t.system.webhookLabel}
                </span>
                <AppleSwitch
                  checked={webhookEnabled}
                  onChange={setWebhookEnabled}
                  label={t.system.webhookLabel}
                />
              </div>
              {webhookEnabled && (
                <div className="mt-3">
                  <GlassInput
                    size="sm"
                    value={webhookUrl}
                    onValueChange={setWebhookUrl}
                    placeholder="https://hooks.example.local/adrianserve"
                    className="w-full"
                  />
                </div>
              )}
            </div>
          </div>

          {/* Reverse Proxy Snippet Generator */}
          <div className="space-y-3 lg:col-span-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-700">
                {t.system.proxyPreviewLabel}
              </span>
              <div className="flex items-center gap-2">
                <GlassTabs<'nginx' | 'caddy'>
                  aria-label="Proxy flavor"
                  size="sm"
                  value={proxyKind}
                  onValueChange={setProxyKind}
                  options={[
                    { value: 'nginx', label: 'Nginx' },
                    { value: 'caddy', label: 'Caddy' },
                  ]}
                />
                <CopySnippetButton text={proxySnippet} />
              </div>
            </div>
            <pre className="as-code-dark max-h-60 overflow-auto rounded-2xl border border-slate-900/10 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-sky-100">
              {proxySnippet}
            </pre>
          </div>
        </div>
      </GlassCard>

      {/* Security Audit Log */}
      <GlassCard className="p-6">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900">{t.system.auditTitle}</h2>
          <StatusPill>{auditEvents.length}</StatusPill>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-900/8 text-[11px] font-semibold text-slate-500 uppercase">
                <th className="pb-2">{t.system.auditColTime}</th>
                <th className="pb-2">{t.system.auditColEvent}</th>
                <th className="pb-2">{t.system.auditColActor}</th>
                <th className="pb-2">{t.system.auditColDetail}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-900/6">
              {auditEvents.length === 0 ? (
                <tr>
                  <td colSpan={4} className="py-6 text-center text-slate-500">
                    {t.common.noData}
                  </td>
                </tr>
              ) : (
                auditEvents.map((ev, i) => (
                  <tr key={ev.id ?? i}>
                    <td className="py-2.5 pr-3 font-mono text-[11px] whitespace-nowrap text-slate-500 tabular-nums">
                      {ev.timestamp ?? '—'}
                    </td>
                    <td className="py-2.5 pr-3 font-semibold text-slate-800">
                      {ev.event ?? ev.action ?? '—'}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-600">
                      {ev.actor ?? ev.source ?? 'system'}
                    </td>
                    <td className="py-2.5 text-slate-600">
                      {ev.detail ?? ev.outcome ?? '—'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </GlassCard>
    </div>
  )
}
