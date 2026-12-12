import { useId } from 'react'

export type SemanticCategory =
  | 'engine'
  | 'gpu'
  | 'vram'
  | 'tuning'
  | 'benchmark'
  | 'mcp'
  | 'browser'
  | 'ide'
  | 'game'
  | 'cloud'
  | 'chat'
  | 'peripheral'
  | 'media'
  | 'process'
  | 'plugin'
  | 'shield'

type PaletteSpec = {
  from: string
  via: string
  to: string
}

const PALETTES: Record<SemanticCategory, PaletteSpec> = {
  engine: { from: '#38BDF8', via: '#0A84FF', to: '#2563EB' },
  gpu: { from: '#34D399', via: '#10B981', to: '#059669' },
  vram: { from: '#818CF8', via: '#6366F1', to: '#4F46E5' },
  tuning: { from: '#FB923C', via: '#F97316', to: '#EA580C' },
  benchmark: { from: '#FBBF24', via: '#F59E0B', to: '#D97706' },
  mcp: { from: '#A78BFA', via: '#8B5CF6', to: '#6D28D9' },
  browser: { from: '#60A5FA', via: '#3B82F6', to: '#1D4ED8' },
  ide: { from: '#2DD4BF', via: '#14B8A6', to: '#0D9488' },
  game: { from: '#F472B6', via: '#EC4899', to: '#DB2777' },
  cloud: { from: '#7DD3FC', via: '#0EA5E9', to: '#0284C7' },
  chat: { from: '#6EE7B7', via: '#10B981', to: '#047857' },
  peripheral: { from: '#94A3B8', via: '#64748B', to: '#475569' },
  media: { from: '#FB7185', via: '#F43F5E', to: '#E11D48' },
  process: { from: '#93C5FD', via: '#3B82F6', to: '#4338CA' },
  plugin: { from: '#C084FC', via: '#A855F7', to: '#7E22CE' },
  shield: { from: '#38BDF8', via: '#0284C7', to: '#1E40AF' },
}

function renderGlyph(category: SemanticCategory) {
  switch (category) {
    case 'engine':
      return (
        <g stroke="#FFFFFF" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="16" cy="16" r="4.5" />
          <path d="M16 7.5v2.2M16 22.3v2.2M7.5 16h2.2M22.3 16h2.2M10 10l1.6 1.6M20.4 20.4L22 22M22 10l-1.6 1.6M11.6 20.4L10 22" />
        </g>
      )
    case 'gpu':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <rect x="8.5" y="10.5" width="15" height="11" rx="2.5" />
          <circle cx="13.5" cy="16" r="2.2" />
          <circle cx="19" cy="16" r="1.4" />
          <path d="M11 8v2.5M16 8v2.5M21 8v2.5M11 21.5V24M16 21.5V24M21 21.5V24" />
        </g>
      )
    case 'vram':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <rect x="8.5" y="9" width="15" height="14" rx="2.2" />
          <path d="M12 13h8M12 16h8M12 19h5" />
          <path d="M12 7v2M20 7v2M12 23v2M20 23v2" />
        </g>
      )
    case 'tuning':
      return (
        <g stroke="#FFFFFF" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
          <path d="M9 11h14M9 16h14M9 21h14" />
          <circle cx="13" cy="11" r="2" fill="#FFFFFF" />
          <circle cx="19.5" cy="16" r="2" fill="#FFFFFF" />
          <circle cx="14.5" cy="21" r="2" fill="#FFFFFF" />
        </g>
      )
    case 'benchmark':
      return (
        <g stroke="#FFFFFF" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
          <path d="M9.5 22V16.5M14 22V12M18.5 22v-7M23 22V9.5" />
          <path d="M8.5 22.5h15" />
        </g>
      )
    case 'mcp':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="16" cy="9.5" r="2.3" />
          <circle cx="10" cy="21" r="2.3" />
          <circle cx="22" cy="21" r="2.3" />
          <path d="M14.8 11.6L11.2 18.8M17.2 11.6l3.6 7.2M12.5 21h7" />
        </g>
      )
    case 'browser':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="16" cy="16" r="7.5" />
          <ellipse cx="16" cy="16" rx="3.2" ry="7.5" />
          <path d="M8.8 16h14.4" />
        </g>
      )
    case 'ide':
      return (
        <g stroke="#FFFFFF" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12.5 12l-4 4 4 4M19.5 12l4 4-4 4M17.2 10.5l-2.4 11" />
        </g>
      )
    case 'game':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <rect x="7.5" y="11" width="17" height="10" rx="5" />
          <path d="M12 14v4M10 16h4" />
          <circle cx="19.5" cy="15" r="0.9" fill="#FFFFFF" />
          <circle cx="21.5" cy="17" r="0.9" fill="#FFFFFF" />
        </g>
      )
    case 'cloud':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M11.5 21.5h9.5a3.5 3.5 0 0 0 .4-6.98 5 5 0 0 0-9.6-1.32A3.8 3.8 0 0 0 11.5 21.5Z" />
        </g>
      )
    case 'chat':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M9.5 11.5a3 3 0 0 1 3-3h7a3 3 0 0 1 3 3v5.5a3 3 0 0 1-3 3h-5.2L10 23v-3a3 3 0 0 1-.5-1.6v-6.9Z" />
          <path d="M13 13.5h6M13 16.5h4" />
        </g>
      )
    case 'peripheral':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <rect x="11.5" y="8" width="9" height="16" rx="4.5" />
          <path d="M16 11v3.5" />
        </g>
      )
    case 'media':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <rect x="8.5" y="9.5" width="15" height="13" rx="3" />
          <path d="M14.2 13.2l5 2.8-5 2.8v-5.6Z" fill="#FFFFFF" />
        </g>
      )
    case 'process':
      return (
        <g stroke="#FFFFFF" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
          <path d="M7.5 16h3.2l2.2-5 3.2 10 2.5-5h5.9" />
        </g>
      )
    case 'plugin':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M13 9v3.5M19 9v3.5M10 12.5h12v3a6 6 0 0 1-12 0v-3ZM16 18.5V23" />
        </g>
      )
    case 'shield':
      return (
        <g stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M16 8.5l6.5 2.6v4.6c0 4.1-2.8 7.1-6.5 8.3-3.7-1.2-6.5-4.2-6.5-8.3v-4.6L16 8.5Z" />
          <path d="M13.5 16l1.7 1.7 3.5-3.6" />
        </g>
      )
  }
}

export function CategoryIcon({
  category,
  size = 32,
  className = '',
}: {
  category: SemanticCategory
  size?: number
  className?: string
}) {
  const uid = useId().replace(/:/g, '')
  const gradId = `cat-${category}-${uid}`
  const spec = PALETTES[category] ?? PALETTES.process

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={`shrink-0 drop-shadow-[0_2px_6px_rgba(15,23,42,0.14)] ${className}`}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={gradId} x1="2" y1="2" x2="30" y2="30" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor={spec.from} />
          <stop offset="55%" stopColor={spec.via} />
          <stop offset="100%" stopColor={spec.to} />
        </linearGradient>
      </defs>
      {/* macOS Tahoe-grade squircle tile */}
      <rect x="1" y="1" width="30" height="30" rx="8.5" fill={`url(#${gradId})`} />
      <rect
        x="1.5"
        y="1.5"
        width="29"
        height="29"
        rx="8"
        stroke="#FFFFFF"
        strokeOpacity="0.38"
        strokeWidth="1"
      />
      {/* Top specular highlight */}
      <path
        d="M4 9.5C4 5.9 6.9 3 10.5 3h11C25.1 3 28 5.9 28 9.5v2.2C24 14.2 8 14.2 4 11.7V9.5Z"
        fill="#FFFFFF"
        fillOpacity="0.16"
      />
      {renderGlyph(category)}
    </svg>
  )
}

export function mapRawCategory(raw?: string): SemanticCategory {
  const norm = (raw ?? '').toLowerCase()
  if (norm.includes('gpu') || norm.includes('cuda') || norm.includes('rocm') || norm.includes('vulkan')) return 'gpu'
  if (norm.includes('vram') || norm.includes('mem')) return 'vram'
  if (norm.includes('engine') || norm.includes('llama')) return 'engine'
  if (norm.includes('tun')) return 'tuning'
  if (norm.includes('bench')) return 'benchmark'
  if (norm.includes('mcp')) return 'mcp'
  if (norm.includes('browser') || norm.includes('web')) return 'browser'
  if (norm.includes('ide') || norm.includes('code') || norm.includes('editor') || norm.includes('cursor') || norm.includes('cline')) return 'ide'
  if (norm.includes('game')) return 'game'
  if (norm.includes('cloud') || norm.includes('sync') || norm.includes('drive')) return 'cloud'
  if (norm.includes('chat') || norm.includes('social') || norm.includes('msg')) return 'chat'
  if (norm.includes('periph') || norm.includes('input') || norm.includes('hid')) return 'peripheral'
  if (norm.includes('media') || norm.includes('audio') || norm.includes('video')) return 'media'
  if (norm.includes('plug') || norm.includes('ext')) return 'plugin'
  if (norm.includes('shield') || norm.includes('sec') || norm.includes('auth')) return 'shield'
  return 'process'
}
