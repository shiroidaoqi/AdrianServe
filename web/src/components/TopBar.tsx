import { HugeiconsIcon } from '@hugeicons/react'
import {
  Download04Icon,
  Logout02Icon,
  RefreshIcon,
} from '@hugeicons/core-free-icons'

import type { StatusResponse } from '@/api/types'
import { BrandMark } from '@/components/BrandMark'
import { GlassButton } from '@/components/liquid-glass/glass-button'
import { GlassTabs } from '@/components/liquid-glass/glass-tabs'
import { useI18n } from '@/i18n'

export type NavTab = 'overview' | 'models' | 'tuning' | 'monitor' | 'system'

export function TopBar({
  activeTab,
  onTabChange,
  status,
  activeDownloadsCount,
  onOpenDownloads,
  onRefresh,
  onLogout,
  refreshing,
}: {
  activeTab: NavTab
  onTabChange: (tab: NavTab) => void
  status: StatusResponse
  activeDownloadsCount: number
  onOpenDownloads: () => void
  onRefresh: () => void
  onLogout: () => void
  refreshing: boolean
}) {
  const { lang, toggleLang, t } = useI18n()

  const vramUsed = status.gpu_metrics?.vram_used_mib ?? 0
  const vramTotal = status.gpu_metrics?.vram_total_mib ?? status.hardware?.vram_total_mib ?? 0
  const pendingTickets = status.pending_tickets_count ?? 0
  const badgeTotal = activeDownloadsCount + pendingTickets
  const gameLocked = status.lifecycle?.game_mode_locked

  const isEngineRunning =
    status.lifecycle?.engine_state === 'running' && Boolean(status.active_model)
  const engineLabel = isEngineRunning
    ? `${status.active_engine ?? 'engine'} · ${status.active_model}`
    : gameLocked
      ? t.overview.lockedDone
      : t.topbar.engineIdle

  return (
    <header className="sticky top-0 z-50 isolate border-b border-slate-900/10 bg-[#f5f8fd] shadow-[0_4px_20px_rgba(15,23,42,0.07)]">
      <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        {/* Left: BrandMark + Live Engine/VRAM Pill */}
        <div className="order-1 flex items-center gap-3.5">
          <BrandMark size={34} showWordmark subtitle={t.brandSubtitle} />

          <div className="hidden items-center gap-2 rounded-full border border-slate-900/8 bg-white/85 px-3 py-1.5 text-xs shadow-xs lg:inline-flex">
            <span
              className={`size-2 rounded-full ${
                gameLocked
                  ? 'bg-pink-500'
                  : isEngineRunning
                    ? 'bg-emerald-500'
                    : 'bg-slate-400'
              }`}
            />
            <span className="max-w-[210px] truncate font-semibold text-slate-800">
              {engineLabel}
            </span>
            {vramTotal > 0 && (
              <span className="border-l border-slate-900/10 pl-2 font-mono text-[11px] font-medium text-slate-500 tabular-nums">
                GPU {Math.round(vramUsed)}/{Math.round(vramTotal)} {t.topbar.vramUnit}
              </span>
            )}
          </div>
        </div>

        {/* Center: 5-Tab GlassTabs */}
        <div className="no-scrollbar relative z-50 order-3 flex w-full justify-center overflow-x-auto overflow-y-hidden py-0.5 xl:order-2 xl:w-auto xl:overflow-visible xl:py-0">
          <GlassTabs<NavTab>
            key={lang}
            aria-label="Primary navigation"
            size="sm"
            value={activeTab}
            onValueChange={onTabChange}
            className="relative z-50"
            options={[
              { value: 'overview', label: t.nav.overview },
              { value: 'models', label: t.nav.models },
              { value: 'tuning', label: t.nav.tuning },
              { value: 'monitor', label: t.nav.monitor },
              { value: 'system', label: t.nav.system },
            ]}
          />
        </div>

        {/* Right: Downloads Badge + EN/中 + Refresh + Logout */}
        <div className="relative z-50 order-2 flex items-center gap-2 xl:order-3">
          <GlassButton
            size="sm"
            onClick={onOpenDownloads}
            aria-label={t.topbar.downloadsTooltip}
            title={t.topbar.downloadsTooltip}
            icon={<HugeiconsIcon icon={Download04Icon} />}
            iconPosition="start"
            className="relative z-50"
          >
            <span className="tabular-nums">{badgeTotal}</span>
            {pendingTickets > 0 && (
              <span className="ml-0.5 inline-block size-2 rounded-full bg-amber-500" />
            )}
          </GlassButton>

          <GlassButton size="sm" onClick={toggleLang} className="relative z-50">
            {lang === 'en' ? '中' : 'EN'}
          </GlassButton>

          <GlassButton
            size="sm"
            onClick={onRefresh}
            disabled={refreshing}
            aria-label={t.common.refresh}
            title={t.common.refresh}
            className="relative z-50 w-8 !px-0"
          >
            <HugeiconsIcon
              icon={RefreshIcon}
              className={refreshing ? 'animate-spin' : ''}
            />
          </GlassButton>

          {status.auth_required && (
            <GlassButton
              size="sm"
              onClick={onLogout}
              aria-label={t.common.logout}
              title={t.common.logout}
              className="relative z-50 w-8 !px-0"
            >
              <HugeiconsIcon icon={Logout02Icon} />
            </GlassButton>
          )}
        </div>
      </div>
    </header>
  )
}
