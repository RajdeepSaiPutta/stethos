// What the frontend is allowed to say about the inhaler session.
//
//     npm run test:frontend
//
// The adherence model recognises the **sounds** of an inhaler session:
// an actuation, an inhalation and an exhalation.  It cannot tell
// whether the patient inhaled the drug.
//
// So the app never says that a dose was "taken".  What it says is what
// the recording carries: an actuation was heard, and an inhalation was
// heard after it within the dose window.  A count labelled "doses
// taken" in a panel is a claim about the patient that the recording
// cannot support, and a panel is where a clinician reads the number
// before it goes into a note.
//
// The sidecar writes the sentence (it knows the counts and the window),
// so the PDF, the DICOM SR, the FHIR bundle and the panel all say the
// same thing.  The helpers below are the fallback for an answer that
// does not carry the sentence, and the compact form for the rows that
// have no room for a sentence.

/** The rule that turns the sounds into a count. */
export const ADHERENCE_RULE =
  'A dose counts as taken when the model detected an actuation followed by ' +
  'an inhalation within 5 s. The count is what the recording carries, not a ' +
  'proof that the drug was inhaled.'

/** What the model cannot do. */
export const ADHERENCE_CAVEAT =
  'The model hears the sounds of the session; it cannot tell whether the ' +
  'drug was inhaled.'

export interface AdherenceCounts {
  doses_taken?: number | null
  doses_detected?: number | null
  adherence_status?: string | null
  adherence_status_code?: string | null
}

/** The machine token of the session, when the answer carries one. */
export function adherenceCode(results: AdherenceCounts | undefined): string | null {
  const code = results?.adherence_status_code
  if (typeof code === 'string' && code.trim()) return code.trim()
  // An answer from an older sidecar carries the token in the status
  // field.  Those tokens name a dose the recording cannot prove.
  const status = (results?.adherence_status ?? '').trim()
  if (status === 'no_dose_detected') return 'no_actuation_detected'
  if (status === 'dose_not_inhaled') return 'no_inhalation_after_actuation'
  if (status === 'dose_taken') return 'inhalation_after_actuation'
  return null
}

/**
 * The session in one sentence.
 *
 * The sentence of the sidecar wins: it is where the rule lives.  The
 * fallback is built from the counts, so an answer without the sentence
 * still says what was heard and not what the patient did.
 */
export function adherenceStatus(results: AdherenceCounts | undefined): string {
  const status = (results?.adherence_status ?? '').trim()
  if (status && !['no_dose_detected', 'dose_not_inhaled', 'dose_taken'].includes(status)) {
    return status
  }
  const taken = results?.doses_taken
  const detected = results?.doses_detected
  if (typeof detected !== 'number' && typeof taken !== 'number') {
    return 'The session was not measured.'
  }
  const nDetected = typeof detected === 'number' ? detected : 0
  const nTaken = typeof taken === 'number' ? taken : 0
  if (nDetected === 0) {
    return 'No actuation was heard in the recording. The patient may have taken ' +
      'the dose without the recording carrying the sound of it. ' + ADHERENCE_CAVEAT
  }
  if (nTaken === 0) {
    return 'An actuation was heard and no inhalation was heard after it within ' +
      '5 s. The recording does not carry the sound of an inhalation; it does ' +
      'not carry the fact that the drug was not inhaled either. ' + ADHERENCE_CAVEAT
  }
  return `An inhalation was heard after ${nTaken} of the ${nDetected} actuations, ` +
    'within 5 s of the actuation. ' + ADHERENCE_CAVEAT
}

/**
 * The compact form, for the rows that have no room for a sentence: the
 * timeline, the report summary and the row of the modality list.
 */
export function adherenceSummary(results: AdherenceCounts | undefined): string {
  const taken = results?.doses_taken
  const detected = results?.doses_detected
  if (typeof taken !== 'number' && typeof detected !== 'number') {
    return 'session not measured'
  }
  const nTaken = typeof taken === 'number' ? taken : 0
  const nDetected = typeof detected === 'number' ? detected : 0
  return `${nTaken}/${nDetected} actuations with an inhalation after them`
}
