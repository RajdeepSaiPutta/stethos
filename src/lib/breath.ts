// What the frontend is allowed to say about the breath model.
//
//     npm run test:frontend
//
// The breath classifier was trained on **SPRSound**, a corpus of
// **paediatric** respiratory recordings, with a split by patient. Its
// performance on adults — the people this workstation is used on — is
// unknown, and it is not clinically validated.
//
// The sentence that says this lives here, because the live panel and
// the file panel are two different files and a caveat that is in one
// of them and not in the other is a caveat that a reader only gets
// half the time.

/** The caveat that travels with every breath finding. */
export const BREATH_CAVEAT =
  'The model was trained on the SPRSound corpus of paediatric respiratory ' +
  'recordings, with a split by patient: its performance on adults is unknown, ' +
  'and its finding is not clinically validated.'

/**
 * The interpretation of the model with the caveat behind it.
 *
 * The caveat comes from the **sidecar** when the answer carries one —
 * the sidecar is where the sentence lives, so the PDF, the DICOM SR and
 * the FHIR bundle say the same thing. The constant above is the
 * fallback for an answer that does not carry one.
 */
export function breathInterpretation(interpretation?: string, note?: string): string {
  const text = (interpretation ?? '').trim()
  const caveat = (note ?? '').trim() || BREATH_CAVEAT
  if (!text) return caveat
  return `${text} ${caveat}`
}
