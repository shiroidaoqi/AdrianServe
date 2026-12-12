import { useState, type ReactNode } from 'react'
import { HugeiconsIcon } from '@hugeicons/react'
import { ArrowDown01Icon, Copy01Icon, Tick02Icon } from '@hugeicons/core-free-icons'

import type { FitTier } from '@/api/types'
import { GlassButton } from '@/components/liquid-glass/glass-button'
import {
  GlassPopover,
  GlassPopoverContent,
  GlassPopoverTrigger,
} from '@/components/liquid-glass/glass-popover'
import { useI18n } from '@/i18n'

export function FitBadge({ tier, vramMib }: { tier?: FitTier; vramMib?: number }) {
  const { t } = useI18n()
  const resolved = tier ?? 'yellow'
  const styles: Record<FitTier, string> = {
    green: 'border-emerald-500/25 bg-emerald-500/12 text-emerald-700',
    yellow: 'border-amber-500/25 bg-amber-500/12 text-amber-700',
    red: 'border-rose-500/25 bg-rose-500/12 text-rose-700',
  }
  const dots: Record<FitTier, string> = {
    green: 'bg-emerald-500',
    yellow: 'bg-amber-500',
    red: 'bg-rose-500',
  }
  const label =
    resolved === 'green' ? t.common.green : resolved === 'red' ? t.common.red : t.common.yellow

  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold whitespace-nowrap tabular-nums ${styles[resolved]}`}
    >
      <span className={`size-1.5 rounded-full ${dots[resolved]}`} />
      <span>{label}</span>
      {typeof vramMib === 'number' && Number.isFinite(vramMib) && (
        <span className="opacity-75">· {(vramMib / 1024).toFixed(1)} GB</span>
      )}
    </span>
  )
}

export function StatusPill({
  tone = 'neutral',
  children,
}: {
  tone?: 'neutral' | 'emerald' | 'blue' | 'amber' | 'rose'
  children: ReactNode
}) {
  const map = {
    neutral: 'border-slate-900/10 bg-white/60 text-slate-700',
    emerald: 'border-emerald-500/25 bg-emerald-500/12 text-emerald-700',
    blue: 'border-sky-500/25 bg-sky-500/12 text-sky-700',
    amber: 'border-amber-500/25 bg-amber-500/12 text-amber-700',
    rose: 'border-rose-500/25 bg-rose-500/12 text-rose-700',
  }
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${map[tone]}`}
    >
      {children}
    </span>
  )
}

export function AppleSwitch({
  checked,
  onChange,
  label,
  disabled = false,
}: {
  checked: boolean
  onChange: (next: boolean) => void
  label?: string
  disabled?: boolean
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full p-0.5 transition-colors duration-200 focus-visible:ring-2 focus-visible:ring-[#0A84FF] focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-45 ${
        checked ? 'bg-[#34C759]' : 'bg-slate-900/15'
      }`}
    >
      <span
        className={`pointer-events-none block size-5 rounded-full bg-white shadow-[0_2px_6px_rgba(15,23,42,0.22)] transition-transform duration-200 ${
          checked ? 'translate-x-5' : 'translate-x-0'
        }`}
      />
    </button>
  )
}

export function CopySnippetButton({ text, size = 'sm' }: { text: string; size?: 'sm' | 'md' }) {
  const { t } = useI18n()
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      // ignore clipboard errors
    }
  }

  return (
    <GlassButton
      size={size}
      onClick={handleCopy}
      icon={<HugeiconsIcon icon={copied ? Tick02Icon : Copy01Icon} />}
      iconPosition="start"
    >
      {copied ? t.common.copied : t.common.copy}
    </GlassButton>
  )
}

export type GlassSelectOption = {
  value: string
  label: string
  badge?: string
  disabled?: boolean
}

export function GlassSelect({
  value,
  onValueChange,
  options,
  placeholder = '—',
  size = 'md',
  className = '',
  disabled = false,
  ariaLabel,
}: {
  value: string
  onValueChange: (val: string) => void
  options: GlassSelectOption[]
  placeholder?: string
  size?: 'sm' | 'md'
  className?: string
  disabled?: boolean
  ariaLabel?: string
}) {
  const [open, setOpen] = useState(false)
  const selected = options.find((opt) => opt.value === value)
  const heightCls = size === 'sm' ? '!h-9 text-xs' : '!h-10 text-sm'

  return (
    <GlassPopover open={open} onOpenChange={setOpen} tempo="quick">
      <GlassPopoverTrigger
        disabled={disabled}
        aria-label={ariaLabel}
        className={`w-full min-w-0 !px-4 font-medium text-slate-900 [&>span]:w-full [&>span]:justify-between [&>span]:gap-2 ${heightCls} ${className}`}
      >
        <span className={`truncate ${selected ? 'text-slate-900' : 'text-slate-400'}`}>
          {selected ? selected.label : placeholder}
        </span>
        <HugeiconsIcon
          icon={ArrowDown01Icon}
          className={`size-4 shrink-0 text-slate-500 transition-transform duration-200 ${
            open ? 'rotate-180' : ''
          }`}
        />
      </GlassPopoverTrigger>
      <GlassPopoverContent
        over="edge"
        side="bottom"
        align="start"
        sideOffset={6}
        className="z-50 max-h-64 w-[max(13rem,var(--anchor-width))] overflow-y-auto rounded-[22px] p-1.5"
      >
        <div role="listbox" className="flex flex-col gap-0.5">
          {options.length === 0 ? (
            <div className="px-3 py-2 text-xs text-slate-500">{placeholder}</div>
          ) : (
            options.map((opt) => {
              const isSelected = opt.value === value
              return (
                <button
                  key={opt.value}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  disabled={opt.disabled}
                  data-glass-item=""
                  onClick={() => {
                    if (opt.disabled) return
                    onValueChange(opt.value)
                    setOpen(false)
                  }}
                  className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-2xl px-3 py-2 text-left text-xs transition outline-none disabled:cursor-not-allowed disabled:opacity-45 ${
                    isSelected
                      ? 'bg-[#0A84FF]/12 font-semibold text-[#0A84FF]'
                      : 'font-medium text-slate-800 hover:bg-slate-900/5'
                  }`}
                >
                  <span className="min-w-0 flex-1 truncate">{opt.label}</span>
                  <span className="flex shrink-0 items-center gap-1.5">
                    {opt.badge && (
                      <span className="rounded-full bg-slate-900/6 px-2 py-0.5 text-[10px] font-medium text-slate-500">
                        {opt.badge}
                      </span>
                    )}
                    {isSelected && <HugeiconsIcon icon={Tick02Icon} className="size-3.5 text-[#0A84FF]" />}
                  </span>
                </button>
              )
            })
          )}
        </div>
      </GlassPopoverContent>
    </GlassPopover>
  )
}

export function formatBytes(bytes?: number): string {
  if (!bytes || !Number.isFinite(bytes) || bytes <= 0) return '—'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let v = bytes
  let idx = 0
  while (v >= 1024 && idx < units.length - 1) {
    v /= 1024
    idx++
  }
  return `${v.toFixed(v >= 10 || idx === 0 ? 1 : 2)} ${units[idx]}`
}
