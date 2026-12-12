import { useId, useMemo, useState } from 'react'

export type SparklineProps = {
  values: number[]
  width?: number
  height?: number
  color?: string
  className?: string
}

export function MiniSparkline({
  values,
  width = 120,
  height = 36,
  color = '#0A84FF',
  className = '',
}: SparklineProps) {
  const uid = useId().replace(/:/g, '')
  const gradId = `spark-${uid}`

  const clean = useMemo(
    () => values.filter((v) => Number.isFinite(v)),
    [values],
  )

  if (clean.length < 2) {
    const midY = Math.round(height * 0.65)
    return (
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        className={`overflow-visible ${className}`}
        aria-hidden="true"
      >
        <line
          x1={2}
          y1={midY}
          x2={width - 2}
          y2={midY}
          stroke={color}
          strokeOpacity={0.35}
          strokeWidth={1.75}
          strokeDasharray="3 3"
          strokeLinecap="round"
        />
      </svg>
    )
  }

  const padX = 2
  const padY = 4
  const plotW = Math.max(1, width - padX * 2)
  const plotH = Math.max(1, height - padY * 2)
  const minVal = Math.min(...clean)
  const maxVal = Math.max(...clean)
  const span = maxVal - minVal

  const pts = clean.map((v, i) => {
    const x = padX + (i / (clean.length - 1)) * plotW
    const ratio = span > 1e-9 ? (v - minVal) / span : 0.5
    const y = padY + (1 - ratio) * plotH
    return { x: Number(x.toFixed(2)), y: Number(y.toFixed(2)) }
  })

  if (pts.length < 2) return null

  const linePath = pts
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${p.x} ${p.y}`)
    .join(' ')
  const areaPath = `${linePath} L ${pts[pts.length - 1].x} ${height} L ${pts[0].x} ${height} Z`

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      className={`overflow-visible ${className}`}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.28" />
          <stop offset="100%" stopColor={color} stopOpacity="0.01" />
        </linearGradient>
      </defs>
      <path d={areaPath} fill={`url(#${gradId})`} />
      <path
        d={linePath}
        fill="none"
        stroke={color}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle
        cx={pts[pts.length - 1].x}
        cy={pts[pts.length - 1].y}
        r="2.8"
        fill={color}
        stroke="#FFFFFF"
        strokeWidth="1.5"
      />
    </svg>
  )
}

export type SplinePoint = {
  label: string
  value: number
  secondary?: number
}

export type SplineAreaChartProps = {
  data: SplinePoint[]
  height?: number
  color?: string
  unit?: string
  emptyLabel?: string
  className?: string
}

/**
 * Computes a Fritsch-Carlson monotone cubic spline SVG path over >= 2 points.
 */
function buildFritschCarlsonPath(
  pts: Array<{ x: number; y: number }>,
  minY: number,
  maxY: number,
): string {
  const n = pts.length
  if (n < 2) return ''

  const dx: number[] = []
  const dy: number[] = []
  const slopes: number[] = []

  for (let i = 0; i < n - 1; i++) {
    const h = Math.max(1e-6, pts[i + 1].x - pts[i].x)
    const d = pts[i + 1].y - pts[i].y
    dx.push(h)
    dy.push(d)
    slopes.push(d / h)
  }

  const m = new Array<number>(n).fill(0)
  m[0] = slopes[0]
  m[n - 1] = slopes[n - 2]

  for (let i = 1; i < n - 1; i++) {
    const s0 = slopes[i - 1]
    const s1 = slopes[i]
    if (s0 * s1 <= 0) {
      m[i] = 0
    } else {
      m[i] = (s0 + s1) / 2
    }
  }

  for (let i = 0; i < n - 1; i++) {
    const sk = slopes[i]
    if (Math.abs(sk) < 1e-12) {
      m[i] = 0
      m[i + 1] = 0
    } else {
      const alpha = m[i] / sk
      const beta = m[i + 1] / sk
      const sq = alpha * alpha + beta * beta
      if (sq > 9) {
        const tau = 3 / Math.sqrt(sq)
        m[i] = tau * alpha * sk
        m[i + 1] = tau * beta * sk
      }
    }
  }

  const clampY = (y: number) => Math.max(minY, Math.min(maxY, y))
  const parts: string[] = [`M ${pts[0].x.toFixed(2)} ${pts[0].y.toFixed(2)}`]

  for (let i = 0; i < n - 1; i++) {
    const h3 = dx[i] / 3
    const cp1x = pts[i].x + h3
    const cp1y = clampY(pts[i].y + m[i] * h3)
    const cp2x = pts[i + 1].x - h3
    const cp2y = clampY(pts[i + 1].y - m[i + 1] * h3)
    if (
      !Number.isFinite(cp1x) ||
      !Number.isFinite(cp1y) ||
      !Number.isFinite(cp2x) ||
      !Number.isFinite(cp2y)
    ) {
      parts.push(`L ${pts[i + 1].x.toFixed(2)} ${pts[i + 1].y.toFixed(2)}`)
    } else {
      parts.push(
        `C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${pts[i + 1].x.toFixed(2)} ${pts[i + 1].y.toFixed(2)}`,
      )
    }
  }

  return parts.join(' ')
}

export function SplineAreaChart({
  data,
  height = 220,
  color = '#0A84FF',
  unit = '',
  emptyLabel = 'Not enough samples yet',
  className = '',
}: SplineAreaChartProps) {
  const uid = useId().replace(/:/g, '')
  const areaGradId = `spline-area-${uid}`
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  const width = 680
  const padLeft = 46
  const padRight = 18
  const padTop = 18
  const padBottom = 30
  const plotW = width - padLeft - padRight
  const plotH = height - padTop - padBottom

  const valid = useMemo(
    () => data.filter((d) => Number.isFinite(d.value)),
    [data],
  )

  if (valid.length < 2) {
    return (
      <div
        className={`flex flex-col items-center justify-center rounded-2xl border border-slate-900/5 bg-white/45 px-4 text-center ${className}`}
        style={{ height }}
      >
        <svg width="160" height="36" viewBox="0 0 160 36" aria-hidden="true" className="mb-2 opacity-60">
          <line
            x1="8"
            y1="22"
            x2="152"
            y2="22"
            stroke={color}
            strokeWidth="2"
            strokeDasharray="4 4"
            strokeLinecap="round"
          />
          {valid.length === 1 && (
            <circle cx="80" cy="22" r="4" fill={color} />
          )}
        </svg>
        <p className="text-xs font-medium text-slate-500">
          {valid.length === 1
            ? `${valid[0].label}: ${valid[0].value.toLocaleString()}${unit ? ` ${unit}` : ''}`
            : emptyLabel}
        </p>
      </div>
    )
  }

  const maxRaw = Math.max(...valid.map((d) => d.value), 0)
  const minRaw = 0
  const maxVal = maxRaw > 0 ? maxRaw * 1.12 : 10
  const span = Math.max(1e-6, maxVal - minRaw)

  const pts = valid.map((d, idx) => {
    const x = padLeft + (idx / (valid.length - 1)) * plotW
    const y = padTop + (1 - (d.value - minRaw) / span) * plotH
    return {
      x: Number.isFinite(x) ? x : padLeft,
      y: Number.isFinite(y) ? y : padTop + plotH,
      label: d.label,
      value: d.value,
      secondary: d.secondary,
    }
  })

  const linePath = buildFritschCarlsonPath(pts, padTop, padTop + plotH)
  const baselineY = padTop + plotH
  const areaPath = `${linePath} L ${pts[pts.length - 1].x.toFixed(2)} ${baselineY.toFixed(2)} L ${pts[0].x.toFixed(2)} ${baselineY.toFixed(2)} Z`

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => ({
    y: padTop + (1 - t) * plotH,
    val: Math.round(minRaw + t * span),
  }))

  const labelStep = Math.max(1, Math.ceil(pts.length / 6))
  const activePt = hoverIdx !== null && pts[hoverIdx] ? pts[hoverIdx] : null

  return (
    <div className={`relative w-full select-none ${className}`}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="h-auto w-full overflow-visible"
        onMouseLeave={() => setHoverIdx(null)}
      >
        <defs>
          <linearGradient id={areaGradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.30" />
            <stop offset="80%" stopColor={color} stopOpacity="0.06" />
            <stop offset="100%" stopColor={color} stopOpacity="0" />
          </linearGradient>
        </defs>

        {/* Horizontal gridlines */}
        {yTicks.map((tick, idx) => (
          <g key={idx}>
            <line
              x1={padLeft}
              y1={tick.y}
              x2={width - padRight}
              y2={tick.y}
              stroke="rgba(15, 23, 42, 0.07)"
              strokeDasharray={idx === 0 ? undefined : '3 4'}
            />
            <text
              x={padLeft - 8}
              y={tick.y + 3.5}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-medium tabular-nums"
            >
              {tick.val >= 1000 ? `${(tick.val / 1000).toFixed(1)}k` : tick.val}
            </text>
          </g>
        ))}

        {/* X-axis labels */}
        {pts.map((pt, idx) => {
          if (idx % labelStep !== 0 && idx !== pts.length - 1) return null
          return (
            <text
              key={`${pt.label}-${idx}`}
              x={pt.x}
              y={height - 8}
              textAnchor={idx === 0 ? 'start' : idx === pts.length - 1 ? 'end' : 'middle'}
              className="fill-slate-400 text-[10px] font-medium"
            >
              {pt.label}
            </text>
          )
        })}

        {/* Area & Monotone Cubic Spline Curve */}
        <path d={areaPath} fill={`url(#${areaGradId})`} />
        <path
          d={linePath}
          fill="none"
          stroke={color}
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {/* Hover guide + active point */}
        {activePt && (
          <g>
            <line
              x1={activePt.x}
              y1={padTop}
              x2={activePt.x}
              y2={baselineY}
              stroke={color}
              strokeOpacity="0.3"
              strokeDasharray="3 3"
            />
            <circle
              cx={activePt.x}
              cy={activePt.y}
              r="5"
              fill={color}
              stroke="#FFFFFF"
              strokeWidth="2"
            />
          </g>
        )}

        {/* Invisible hit columns */}
        {pts.map((pt, idx) => {
          const prevX = idx === 0 ? padLeft : (pts[idx - 1].x + pt.x) / 2
          const nextX = idx === pts.length - 1 ? width - padRight : (pt.x + pts[idx + 1].x) / 2
          return (
            <rect
              key={`hit-${idx}`}
              x={prevX}
              y={padTop}
              width={Math.max(4, nextX - prevX)}
              height={plotH}
              fill="transparent"
              className="cursor-crosshair"
              onMouseEnter={() => setHoverIdx(idx)}
            />
          )
        })}
      </svg>

      {activePt && (
        <div
          className="pointer-events-none absolute top-2 rounded-xl border border-white/80 bg-white/90 px-3 py-1.5 text-xs shadow-lg backdrop-blur-md"
          style={{
            left: `${Math.min(82, Math.max(8, (activePt.x / width) * 100))}%`,
            transform: 'translateX(-50%)',
          }}
        >
          <div className="font-semibold text-slate-800">{activePt.label}</div>
          <div className="font-mono text-[11px] font-semibold text-[#0A84FF] tabular-nums">
            {activePt.value.toLocaleString()}
            {unit ? ` ${unit}` : ''}
          </div>
        </div>
      )}
    </div>
  )
}
