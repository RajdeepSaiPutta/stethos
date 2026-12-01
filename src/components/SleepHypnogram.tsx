import {
  EPOCH_SECONDS,
  STAGE_ORDER,
  hypnogramSegments,
  nightHours,
  stageColor,
  stageLabel,
} from '../lib/sleep/hypnogram.ts'

/**
 * The hypnogram of a night of sleep.
 *
 * The picture is drawn from the stages the model predicted, one block
 * per run of epochs in the same stage, and from nothing else: there is
 * no smoothing and no gap filling, because a smoothed hypnogram is not
 * the answer of the model any more.
 */
export function SleepHypnogram({ stages }: { stages: string[] }) {
  if (!stages || stages.length === 0) return null

  const width = 420
  const height = 176
  const padding = { left: 44, right: 10, top: 8, bottom: 24 }
  const plotWidth = width - padding.left - padding.right
  const plotHeight = height - padding.top - padding.bottom
  const rowHeight = plotHeight / STAGE_ORDER.length

  const total = stages.length
  const x = (epoch: number) => padding.left + (epoch / total) * plotWidth

  const segments = hypnogramSegments(stages)
  const hours = nightHours(total)

  // The stage of a block is the stage of its row. A stage the model
  // named that is **not** one of the five has no row: drawing it in the
  // wake row would say the patient was awake, which is not what the
  // model said. Its time stays blank in every row and the picture says
  // underneath which stages it could not place.
  const rowOf = (stage: string) => {
    const index = STAGE_ORDER.indexOf(stage as (typeof STAGE_ORDER)[number])
    return index >= 0 ? index : null
  }
  const unplaced = Array.from(
    new Set(segments.filter((segment) => rowOf(segment.stage) === null).map((segment) => segment.stage)),
  )

  // The hours of the night, thinned so the labels cannot run into each
  // other: a 22-hour recording with a label at every hour is a line of
  // text, not a scale. The step is chosen so that about eight labels
  // fit, and the first hour is always there.
  const wholeHours = Math.floor(hours)
  const step = Math.max(1, Math.ceil(wholeHours / 8))
  const ticks: number[] = []
  for (let hour = 0; hour <= wholeHours; hour += step) {
    ticks.push(hour)
  }
  if (wholeHours - ticks[ticks.length - 1] >= step) {
    ticks.push(wholeHours)
  }

  return (
    <div className="space-y-2">
      <p className="section-title">hypnogram</p>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        style={{ maxHeight: 220 }}
        role="img"
        aria-label={`The hypnogram of the night: ${total} epochs of ${EPOCH_SECONDS} seconds, ${hours.toFixed(1)} hours, with the stage of every epoch as the model predicted it`}
      >
        {STAGE_ORDER.map((stage, index) => (
          <g key={stage}>
            <line
              x1={padding.left}
              y1={padding.top + index * rowHeight}
              x2={width - padding.right}
              y2={padding.top + index * rowHeight}
              stroke="var(--border-soft)"
              strokeWidth="1"
            />
            <text
              x={padding.left - 6}
              y={padding.top + index * rowHeight + rowHeight / 2 + 3}
              fontSize="9.5"
              fill="var(--text-faint)"
              textAnchor="end"
            >
              {stageLabel(stage)}
            </text>
          </g>
        ))}

        {segments.map((segment, index) => {
          const row = rowOf(segment.stage)
          // A stage the picture has no row for is not drawn: the time
          // stays blank, and the line under the picture names it.
          if (row === null) return null
          const left = x(segment.from)
          const right = x(segment.to)
          return (
            <rect
              key={`${segment.stage}-${segment.from}-${index}`}
              x={left}
              y={padding.top + row * rowHeight + 1}
              width={Math.max(0.5, right - left)}
              height={Math.max(1, rowHeight - 2)}
              fill={stageColor(segment.stage)}
              opacity="0.9"
            >
              <title>
                {`${stageLabel(segment.stage)} · ${segment.epochs} epochs · ${segment.minutes.toFixed(1)} min`}
              </title>
            </rect>
          )
        })}

        {/* the hours of the night */}
        {ticks.map((hour) => (
          <text
            key={hour}
            x={x((hour * 3600) / EPOCH_SECONDS)}
            y={height - padding.bottom + 14}
            fontSize="9.5"
            fill="var(--text-faint)"
            textAnchor={hour === 0 ? 'start' : 'middle'}
          >
            {hour} h
          </text>
        ))}
      </svg>
      {unplaced.length > 0 && (
        <p className="text-[10.5px] text-[var(--text-faint)]">
          The model named a stage the picture has no row for —{' '}
          <span className="mono">{unplaced.join(', ')}</span> — so that time is left blank in
          every row instead of being drawn as another stage.
        </p>
      )}
    </div>
  )
}
