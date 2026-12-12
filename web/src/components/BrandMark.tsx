import { useId } from 'react'

export type BrandMarkProps = {
  size?: number
  className?: string
  showWordmark?: boolean
  subtitle?: string
}

export function BrandMark({
  size = 34,
  className = '',
  showWordmark = false,
  subtitle,
}: BrandMarkProps) {
  const uid = useId().replace(/:/g, '')
  const bgId = `as-bg-${uid}`
  const leftId = `as-left-${uid}`
  const rightId = `as-right-${uid}`
  const bridgeId = `as-bridge-${uid}`
  const rimId = `as-rim-${uid}`

  return (
    <div className={`inline-flex items-center gap-2.5 select-none ${className}`}>
      <svg
        width={size}
        height={size}
        viewBox="0 0 64 64"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="shrink-0 drop-shadow-[0_4px_12px_rgba(37,99,235,0.18)]"
        aria-hidden="true"
      >
        <defs>
          <linearGradient id={bgId} x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#FFFFFF" />
            <stop offset="52%" stopColor="#EAF2FF" />
            <stop offset="100%" stopColor="#DCE7FE" />
          </linearGradient>
          <linearGradient id={leftId} x1="15" y1="12" x2="34" y2="51" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#38BDF8" />
            <stop offset="50%" stopColor="#0A84FF" />
            <stop offset="100%" stopColor="#4F46E5" />
          </linearGradient>
          <linearGradient id={rightId} x1="32" y1="12" x2="49" y2="51" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#93C5FD" />
            <stop offset="52%" stopColor="#6366F1" />
            <stop offset="100%" stopColor="#7C3AED" />
          </linearGradient>
          <linearGradient id={bridgeId} x1="24" y1="36" x2="40" y2="42" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#E0F2FE" />
            <stop offset="50%" stopColor="#FFFFFF" />
            <stop offset="100%" stopColor="#E0E7FF" />
          </linearGradient>
          <linearGradient id={rimId} x1="8" y1="6" x2="56" y2="58" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.95" />
            <stop offset="100%" stopColor="#BFDBFE" stopOpacity="0.65" />
          </linearGradient>
        </defs>

        {/* Optical crystal squircle housing */}
        <rect
          x="3"
          y="3"
          width="58"
          height="58"
          rx="16"
          fill={`url(#${bgId})`}
          stroke={`url(#${rimId})`}
          strokeWidth="2"
        />

        {/* Left crystal facet of the "A" prism */}
        <path d="M32 12L15.5 49.5H24.2L32 30.8V12Z" fill={`url(#${leftId})`} />

        {/* Right refractive facet of the "A" prism */}
        <path d="M32 12L48.5 49.5H39.8L32 30.8V12Z" fill={`url(#${rightId})`} fillOpacity="0.92" />

        {/* Luminous optical bridge */}
        <path d="M24.8 36.2H39.2L37.1 41.2H26.9L24.8 36.2Z" fill={`url(#${bridgeId})`} />

        {/* Apex specular dispersion */}
        <path d="M32 12L28.4 23.6L32 30.8L35.6 23.6L32 12Z" fill="#FFFFFF" fillOpacity="0.46" />
      </svg>

      {showWordmark && (
        <div className="flex flex-col leading-tight">
          <span className="text-[15px] font-semibold tracking-tight text-slate-900">
            AdrianServe
          </span>
          {subtitle && (
            <span className="text-[11px] font-medium text-slate-500">
              {subtitle}
            </span>
          )}
        </div>
      )}
    </div>
  )
}
