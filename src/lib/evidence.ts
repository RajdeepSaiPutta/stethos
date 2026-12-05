/**
 * What each panel is, and which panels need the research switch.
 *
 * The workstation holds two different kinds of thing. A **published
 * rule** is arithmetic a clinician can check line by line. A **model**
 * reads an image, a waveform or a recording and produces a finding, and
 * the medical device rules of every jurisdiction we can think of treat
 * software that does that as a medical device whether or not the
 * disclaimer says so.
 *
 * The app therefore keeps the two apart on screen. The panels whose
 * weights have no clinical validation, and the head that was never
 * trained, live behind an explicit switch that is off by default and
 * that states what the panel is when it is on.
 *
 * The evidence itself comes from the sidecar (`/evidence`), which reads
 * the same registry the API and the exporters read, so the screen and
 * the export cannot drift apart.
 */

/** The kinds of evidence a feature can have. */
export type EvidenceLevel =
  | 'published_rule'
  | 'validated_model'
  | 'experimental_model'
  | 'untrained'
  | 'deterministic_algorithm'

export interface PanelEvidence {
  level: EvidenceLevel
  level_meaning: string
  summary: string
  validation: string
  licence: string
  commercial_use: 'permitted' | 'research_only' | 'not_applicable'
  limitations: string[]
  model_card: string
  citation: string
}

export interface InstrumentRights {
  rights_holder: string
  note: string
}

export interface EvidenceResponse {
  distribution: string
  distribution_meaning: string
  blocked_panels: string[]
  panels: Record<string, PanelEvidence>
  instruments: {
    level: string
    rights: Record<string, InstrumentRights>
  }
}

/**
 * The panels the research switch controls.
 *
 * The chest X-ray panel and the fusion head are the two that may not
 * stand next to a clinical rule without saying what they are: the
 * first was trained on synthetic radiographs, the second was never
 * trained at all. The breath panel stays in the clinical area because
 * it is the one a respiratory clinician reaches for, and it refuses an
 * adult record on its own.
 */
export const RESEARCH_ONLY_PANELS: readonly string[] = ['cxr', 'fusion']

const STORAGE_KEY = 'stethos.research-mode'

/** Is the research switch on? It is off until the user turns it on. */
export function researchMode(): boolean {
  try {
    return window.localStorage.getItem(STORAGE_KEY) === 'on'
  } catch {
    return false
  }
}

/** Turn the research switch on or off. */
export function setResearchMode(on: boolean): void {
  try {
    if (on) window.localStorage.setItem(STORAGE_KEY, 'on')
    else window.localStorage.removeItem(STORAGE_KEY)
  } catch {
    // A browser that refuses local storage still gets the current
    // session's setting: the state lives in the app, not only in the
    // storage.
  }
}

/** May this panel be opened without the research switch? */
export function isResearchOnly(panel: string): boolean {
  return RESEARCH_ONLY_PANELS.includes(panel)
}

/** The level of a panel, or the neutral one when it is unknown. */
export function levelOf(
  evidence: Record<string, PanelEvidence> | undefined,
  panel: string,
): EvidenceLevel {
  return evidence?.[panel]?.level ?? 'published_rule'
}

/** The tone of the badge of a level. */
export function evidenceTone(level: EvidenceLevel): 'good' | 'warn' | 'bad' | 'neutral' {
  switch (level) {
    case 'published_rule':
      return 'good'
    case 'validated_model':
      return 'good'
    case 'deterministic_algorithm':
      return 'good'
    case 'experimental_model':
      return 'warn'
    case 'untrained':
      return 'bad'
    default:
      return 'neutral'
  }
}

/** The short label of a level, for a badge. */
export function evidenceLabel(level: EvidenceLevel): string {
  switch (level) {
    case 'published_rule':
      return 'Published rule'
    case 'validated_model':
      return 'Validated model'
    case 'experimental_model':
      return 'Experimental'
    case 'untrained':
      return 'Not trained'
    case 'deterministic_algorithm':
      return 'Deterministic'
    default:
      return level
  }
}
