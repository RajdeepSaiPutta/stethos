import {
  BALLOON_FULL_L,
  balloonScale,
  balloonState,
} from '../lib/spirometry/balloon.ts'

/**
 * The balloon of the live spirometry session.
 *
 * It fills with the air the patient has expired while the effort is
 * running and holds the volume of the effort that was just made.  The
 * litres are printed under it, because a picture of a volume is not a
 * measurement - and the panel says what it is, so nobody reads a
 * balloon for a value.
 */
export function SpirometryBalloon({
  volumeL,
  fullAtL = BALLOON_FULL_L,
  caption,
}: {
  /** The volume that has been expired in the current effort, litres. */
  volumeL: number
  /** The volume at which the balloon is full. */
  fullAtL?: number
  /** What the effort is doing, in words. */
  caption?: string
}) {
  const state = balloonState(volumeL, fullAtL)
  const scale = balloonScale(state.fill)

  return (
    <div className="flex items-center gap-3">
      <svg
        viewBox="0 0 150 190"
        className="w-[92px] shrink-0"
        role="img"
        aria-label={`The balloon holds ${state.label} of expired air`}
      >
        {/* The neck and the string: the balloon hangs from them. */}
        <path
          d="M75 150 L75 172"
          stroke="var(--border-bright)"
          strokeWidth="1.5"
          fill="none"
        />
        <g
          style={{
            transform: `scale(${scale.toFixed(3)})`,
            transformBox: 'view-box',
            transformOrigin: '75px 158px',
            transition: 'transform 140ms linear',
          }}
        >
          <ellipse
            cx="75"
            cy="92"
            rx="52"
            ry="60"
            fill="var(--accent)"
            fillOpacity="0.42"
            stroke="var(--accent-hover)"
            strokeWidth="2"
          />
          <path
            d="M68 148 L82 148 L75 158 Z"
            fill="var(--accent)"
            fillOpacity="0.55"
            stroke="var(--accent-hover)"
            strokeWidth="1.5"
          />
          {/* A little light on the left, so it reads as a balloon. */}
          <ellipse
            cx="58"
            cy="68"
            rx="10"
            ry="16"
            fill="#ffffff"
            fillOpacity="0.16"
          />
        </g>
      </svg>

      <div className="min-w-0">
        <p className="text-[20px] font-mono text-white leading-none">
          {state.label}
        </p>
        <p className="text-[11px] text-[var(--text-faint)] mt-1">
          expired in this effort
        </p>
        <p className="text-[11px] text-[var(--text-faint)] mt-1">
          the balloon is full at {state.fullAtL.toFixed(0)} L
        </p>
        {caption && (
          <p className="text-[11.5px] text-[var(--text-muted)] mt-1.5">{caption}</p>
        )}
      </div>
    </div>
  )
}
