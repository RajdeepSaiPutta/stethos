// What the frontend is allowed to say about each modality, and the
// condition under which its number exists.
//
//     npm run test:frontend
//
// Every model of this workstation has a condition: a corpus it was
// trained on, a population it was validated on, a rule it applies.  A
// sentence that names the condition is what turns a number into a
// finding; a sentence that omits it turns the number into a claim about
// the patient.
//
// The sentences live here, in one place, because the panel, the report
// summary and the row of the modality list are three different files: a
// caveat that is in one of them and not in the others is a caveat that
// a reader only gets a third of the time.
//
// The wording follows the model cards in `MODEL_CARDS.md`.  When a card
// changes, these sentences change with it.

/** The condition under which the number of each modality exists. */
export const MODALITY_CONDITION: Record<string, string> = {
  breath:
    'The class is the one the network chose. It was trained on the SPRSound ' +
    'corpus of paediatric respiratory recordings, so its performance on adults ' +
    'is unknown and its finding is not clinically validated.',
  cxr:
    'The findings and the measurements are what the networks make of the image, ' +
    'not a reading of it: both chest X-ray models were trained on synthetic ' +
    'radiographs.',
  spirometry:
    'The pattern comes from a network trained on synthetic traces. The GOLD ' +
    'stage is not the model\'s: it is the measured FEV₁ against the GLI-2012 ' +
    'reference value, and without the age, the sex and the height there is no stage.',
  ct_emphysema:
    'The dominant emphysema pattern of the slice, not of the whole lung: ' +
    'confirm on the full thin-section series.',
  ct_quant:
    'The lung volume is reported only when the scan holds the whole lung. ' +
    'LAV % is the volume below −950 HU, ground glass the volume between −700 ' +
    'and −250 HU.',
  sleep_staging:
    'AASM staging of a 30 s epoch. The corpus carries no respiratory events, ' +
    'so there is no AHI.',
  adherence:
    'The sounds of an inhaler session: actuations, inhalations and exhalations. ' +
    'The model cannot tell whether the drug was inhaled, and the absolute peak ' +
    'flow needs a calibrated device.',
  prognostication:
    'The place of the patient in the survival cohort of the model — radiotherapy ' +
    'patients with non-small-cell lung cancer — or a refusal when the gross ' +
    'tumour volume is missing. The band is a ranking aid, not a calibrated ' +
    'probability of death.',
  classical_cv:
    'Rule-based measurements of the CT — no model behind them.',
  fusion:
    'The head was never trained, so it reports no finding.',
}

/** The condition of a modality, or a sentence that says nothing is known. */
export function modalityCondition(modality: string): string {
  return (
    MODALITY_CONDITION[modality] ??
    'The condition under which this number exists is not recorded.'
  )
}

/**
 * The short marker for the rows that have no room for a sentence.
 *
 * The row of the modality list is one line: it says what the answer was
 * and, in four words, the condition the answer exists under.  A row
 * without the marker reads like a clinical result.
 *
 * The marker is short on purpose: it sits in a fixed column, and a
 * caveat that is cut off is a caveat that was not given.  The full
 * sentence is in the tooltip and under the title of the panel.
 */
export const MODALITY_MARKER: Record<string, string> = {
  breath: 'paediatric corpus',
  cxr: 'synthetic model',
  spirometry: 'synthetic pattern',
  ct_emphysema: 'slice-level',
  ct_quant: 'whole lung only',
  sleep_staging: 'no AHI',
  adherence: 'sounds only',
  prognostication: 'cohort ranking',
  classical_cv: 'rule-based',
  fusion: 'never trained',
}

/** The short marker of a modality, or an empty string. */
export function modalityMarker(modality: string): string {
  return MODALITY_MARKER[modality] ?? ''
}

/**
 * The validation of each model, in the words of its card.
 *
 * "Loaded" is not "validated": the view of the installed models lists
 * the plugins of the machine, and a plugin that loads is a plugin that
 * runs.  Six of the models behind them were trained on public corpora
 * (one of them paediatric), two on synthetic data, one was never trained
 * and one is a rule with no model behind it.  The list of the installed
 * models says which is which.
 */
export const MODALITY_VALIDATION: Record<string, string> = {
  breath: 'not clinically validated — a paediatric corpus',
  cxr: 'no clinical validation — synthetic radiographs',
  spirometry: 'no clinical validation — synthetic traces',
  fusion: 'never trained — reports no finding',
  ct_emphysema: 'validated on a public cohort',
  ct_quant: 'validated on a public cohort',
  sleep_staging: 'validated on a public cohort',
  adherence: 'validated on a public cohort',
  prognostication: 'cross-validated on a public cohort',
  classical_cv: 'rule-based — no model behind it',
}

/** The validation of a modality, or a sentence that says nothing is known. */
export function modalityValidation(modality: string): string {
  return (
    MODALITY_VALIDATION[modality] ??
    'The validation of this model is not recorded in the app.'
  )
}
