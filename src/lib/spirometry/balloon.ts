/**
 * The balloon of the live spirometry session.
 *
 * A patient who blows into a spirometer sees a machine, and a number
 * that appears much later.  The balloon is the picture between the two:
 * it fills with the air the patient has expired while the effort is
 * running, and it holds the volume of the effort that was just made.
 *
 * Two rules keep it honest:
 *
 *   * it is filled from the **measured** volume and from nothing else -
 *     there is no animation that runs on its own, and a balloon that
 *     fills when nobody is blowing would teach the patient the wrong
 *     thing;
 *   * the litres are printed next to it, because a picture of a volume
 *     is not a measurement.
 *
 * The helper is a pure function so that the rule can be tested without
 * a browser.
 */

/** The volume at which the balloon is full. */
export const BALLOON_FULL_L = 6

export interface BalloonState {
  /** The volume that has been expired, litres. */
  volumeL: number
  /** How full the balloon is, from 0 to 1. */
  fill: number
  /** The volume at which the balloon is full, litres. */
  fullAtL: number
  /** The litres, as they are printed. */
  label: string
}

/**
 * The state of the balloon for a measured volume.
 *
 * A negative volume - the patient is inhaling - leaves the balloon
 * empty, and a volume beyond the scale fills it without growing
 * further: the litres are what is measured, the balloon is only a
 * picture of them.
 */
export function balloonState(
  volumeL: number,
  fullAtL: number = BALLOON_FULL_L,
): BalloonState {
  const scale = fullAtL > 0 ? fullAtL : BALLOON_FULL_L
  const volume = Number.isFinite(volumeL) ? Math.max(0, volumeL) : 0
  const fill = Math.min(1, volume / scale)
  return {
    volumeL: volume,
    fill,
    fullAtL: scale,
    label: `${volume.toFixed(2)} L`,
  }
}

/**
 * How big the balloon is drawn.
 *
 * The volume of a balloon grows with the cube of its radius, so a
 * balloon that grew linearly would look far too full for a small
 * effort.  The scale is therefore the cube root of the fraction, and
 * the balloon is never smaller than a quarter of its size - a deflated
 * balloon is still a balloon.
 */
export function balloonScale(fill: number): number {
  const fraction = Math.min(1, Math.max(0, fill))
  return 0.25 + 0.75 * Math.cbrt(fraction)
}
