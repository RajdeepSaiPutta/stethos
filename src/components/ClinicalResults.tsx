// Result renderers for the clinical workstations (CT emphysema, CT
// quantification, sleep staging, inhaler adherence, survival prognosis and
// the rule-based CT measurements).
//
// They are deliberately separate from the three original modalities: their
// result shapes have nothing in common with a class probability vector, and
// cramming them into one switch would only hide the differences.
//
// Every renderer states what the number means and what it does not mean. A
// model card in the app is not decoration: the concordance index of the
// survival model and the validation Dice of the CT model are the difference
// between a measurement and a guess.

import React from 'react'
import type { ModalityResult } from '../lib/types'
import { ConfidenceBadge } from './ConfidenceBadge'
import { fmt, survivalPercent } from '../lib/format'
import {
  prognosticationAvailable,
  prognosticationBand,
  prognosticationHeadline,
  prognosticationReason,
  prognosticationValueHint,
} from '../lib/prognostication'
import { stageColor } from '../lib/sleep/hypnogram'
import { SleepHypnogram } from './SleepHypnogram'
import {
  ADHERENCE_CAVEAT,
  ADHERENCE_RULE,
  adherenceStatus,
} from '../lib/adherence'

/** The measurement grid.
 *
 * A `<dl>` with `<dt>`/`<dd>` pairs, not a grid of divs: a screen reader
 * announces "lung volume, 4 210 millilitres" instead of reading the
 * label and the number as two unrelated strings.
 */
function StatGrid({ items }: { items: Array<{ label: string; value: string; hint?: string }> }) {
  if (items.length === 0) return null
  return (
    <dl
      className="stat-grid"
      style={{ '--stat-cols': Math.min(items.length, 4) } as React.CSSProperties}
    >
      {items.map((item) => (
        <div key={item.label} className="bg-[var(--panel)] p-2.5">
          <dt className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)]">{item.label}</dt>
          <dd className="mono text-[13px] text-white mt-0.5 m-0">{item.value}</dd>
          {item.hint && <p className="text-[9.5px] text-[var(--text-faint)] mt-0.5">{item.hint}</p>}
        </div>
      ))}
    </dl>
  )
}

/** The class probabilities.
 *
 * The bar is decorative - the percentage next to it carries the number -
 * so it is hidden from the reader and the row is a description list.
 */
function ProbabilityBars({
  probabilities,
  highlight,
}: {
  probabilities?: Record<string, number>
  highlight?: string
}) {
  const entries = Object.entries(probabilities || {})
  if (entries.length === 0) return null
  return (
    <dl className="space-y-2.5 m-0">
      {entries.map(([cls, prob]) => (
        <div key={cls} className="flex items-center gap-3">
          <dt className="w-28 text-[11px] text-[var(--text-muted)] capitalize truncate">{cls.replace(/_/g, ' ')}</dt>
          <dd className="flex-1 flex items-center gap-3 m-0 min-w-0">
            <span
              className="flex-1 h-1 bg-[var(--inset)] overflow-hidden"
              style={{ borderRadius: 1 }}
              aria-hidden="true"
            >
              <span
                className="block h-full"
                style={{
                  width: `${Math.max(0, Math.min(1, prob as number)) * 100}%`,
                  background: cls === highlight ? 'var(--accent)' : 'var(--border-bright)',
                }}
              />
            </span>
            <span className="mono text-right text-[11px] text-[var(--text)]">{((prob as number) * 100).toFixed(1)}%</span>
          </dd>
        </div>
      ))}
    </dl>
  )
}

function Note({ text }: { text?: string }) {
  if (!text) return null
  return (
    <div className="p-3 inset-well">
      <p className="text-[12px] text-[var(--text-muted)] leading-relaxed">{text}</p>
    </div>
  )
}

/** The result headline.
 *
 * It is a heading: the number the clinician came for is the first thing
 * they want to find when they navigate the document by heading.
 */
function Header({
  headline,
  badges,
  result,
  modality,
}: {
  headline: React.ReactNode
  badges?: React.ReactNode
  result: ModalityResult
  modality: string
}) {
  return (
    <div className="flex items-baseline gap-3 flex-wrap">
      <h3 className="mono text-sm text-white font-normal m-0">{headline}</h3>
      {badges}
      <span className="badge">{fmt(result.inference_time_ms, 0, ' ms')}</span>
      <ConfidenceBadge modality={modality} result={result} />
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* CT emphysema — slice-level pattern classification                    */
/* ------------------------------------------------------------------ */

export function CtEmphysemaResult({ result }: { result: ModalityResult }) {
  const r = result.results || {}
  const severity = typeof r.severity === 'number' ? r.severity : null
  return (
    <div className="space-y-4 animate-fade-in">
      <Header
        headline={r.pattern ?? 'pattern not measured'}
        badges={
          <>
            {r.severity_label && (
              <span className="badge badge-warning">severity {r.severity_label}</span>
            )}
            {typeof r.confidence === 'number' && (
              // The model's own probability for the class it chose.
              // Nothing on this machine calibrated it, so it is not a
              // confidence about the patient.
              <span
                className="badge"
                title="The model's own probability for the class it chose. It is not a clinical confidence."
              >
                {(r.confidence * 100).toFixed(1)}% probability
              </span>
            )}
          </>
        }
        result={result}
        modality="ct_emphysema"
      />
      <ProbabilityBars probabilities={r.probabilities} highlight={r.pattern} />
      <StatGrid
        items={[
          { label: 'pattern', value: String(r.pattern ?? 'not measured') },
          { label: 'severity', value: severity != null ? severity.toFixed(2) : 'not measured', hint: '0 – 5 scale' },
        ]}
      />
      <Note text={r.clinical_note} />
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* CT quantification — lung volume, LAV %, GG %, mean HU                 */
/* ------------------------------------------------------------------ */

export function CtQuantResult({ result }: { result: ModalityResult }) {
  const r = result.results || {}
  const severity = r.severity || {}
  const tissues = r.tissue_volumes || {}
  const tissueRows = Object.entries(tissues).map(([name, info]: [string, any]) => ({
    label: name.replace(/_/g, ' '),
    value: fmt(info?.percent_of_lung, 1, ' %'),
    hint: fmt(info?.volume_ml, 0, ' ml'),
  }))
  // The lung volume is absent when the scan cuts the lung: the number
  // would be the volume of whatever the scan happened to cover, not the
  // lung of the patient. The fractions over the lung that is there are
  // still reported.
  const cutOff = r.lung_volume_complete === false

  return (
    <div className="space-y-4 animate-fade-in">
      <Header
        headline={cutOff ? 'partial scan' : `${fmt(r.lung_volume_ml, 0, ' ml')} lung`}
        badges={
          <>
            {severity.emphysema && <span className="badge badge-warning">emphysema {severity.emphysema}</span>}
            {severity.ground_glass && <span className="badge badge-info">GG {severity.ground_glass}</span>}
          </>
        }
        result={result}
        modality="ct_quant"
      />
      <StatGrid
        items={[
          {
            label: 'lung volume',
            value: fmt(r.lung_volume_ml, 0, ' ml'),
            hint: cutOff ? 'cut off by the edge of the scan' : undefined,
          },
          { label: 'LAV %', value: fmt(r.lav_percent, 1, ' %'), hint: 'below −950 HU' },
          { label: 'GG %', value: fmt(r.gg_percent, 1, ' %'), hint: '−700 to −250 HU' },
          { label: 'mean HU', value: fmt(r.mean_hu, 0), hint: 'inside the lung' },
        ]}
      />
      {tissueRows.length > 0 && (
        <div className="space-y-2">
          <p className="section-title">tissue distribution</p>
          <StatGrid items={tissueRows} />
        </div>
      )}
      <Note text={r.clinical_note} />
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Sleep staging — AASM stages over the night                           */
/* ------------------------------------------------------------------ */

const STAGE_LABEL: Record<string, string> = {
  W: 'Wake',
  N1: 'N1 · light sleep',
  N2: 'N2 · deep sleep',
  N3: 'N3 · slow-wave sleep',
  REM: 'REM',
}

export function SleepStagingResult({ result }: { result: ModalityResult }) {
  const r = result.results || {}
  const summary = r.summary || {}
  const percent = summary.stage_percent || {}
  const minutes = summary.stage_minutes || {}
  const stages = Object.keys(percent)

  return (
    <div className="space-y-4 animate-fade-in">
      <Header
        headline={
          r.stage
            ? `${r.stage_label || STAGE_LABEL[r.stage] || r.stage}`
            : summary.sleep_efficiency_percent != null
              ? `${fmt(summary.sleep_efficiency_percent, 1, ' %')} sleep efficiency`
              : // A share of a recording that was never made is absent:
                // "— sleep efficiency" reads like a number that failed to
                // render rather than a recording with nothing in it.
                'no sleep summary'
        }
        badges={
          r.stage && typeof r.confidence === 'number' ? (
            // The model's own probability for the stage it chose; it is
            // not a clinical confidence.
            <span
              className="badge"
              title="The model's own probability for the stage it chose. It is not a clinical confidence."
            >
              {(r.confidence * 100).toFixed(1)}% probability
            </span>
          ) : null
        }
        result={result}
        modality="sleep_staging"
      />
      <StatGrid
        items={[
          { label: 'epochs', value: fmt(summary.epochs, 0), hint: '30 s each' },
          { label: 'sleep time', value: fmt(summary.total_sleep_time_minutes, 0, ' min') },
          { label: 'efficiency', value: fmt(summary.sleep_efficiency_percent, 1, ' %') },
          { label: 'recording', value: fmt(summary.total_recording_minutes, 0, ' min') },
        ]}
      />
      {stages.length > 0 && (
        <div className="space-y-2">
          <p className="section-title">stage distribution</p>
          <dl className="space-y-2.5 m-0">
            {stages.map((stage) => (
              <div key={stage} className="flex items-center gap-3">
                <dt className="w-28 text-[11px] text-[var(--text-muted)] truncate">
                  {STAGE_LABEL[stage] || stage}
                </dt>
                <dd className="flex-1 flex items-center gap-3 m-0 min-w-0">
                  <span
                    className="flex-1 h-1 bg-[var(--inset)] overflow-hidden"
                    style={{ borderRadius: 1 }}
                    aria-hidden="true"
                  >
                    <span
                      className="block h-full"
                      style={{
                        width: `${Math.max(0, Math.min(100, percent[stage] as number))}%`,
                        background: stageColor(stage),
                      }}
                    />
                  </span>
                  <span className="mono text-right text-[11px] text-[var(--text)] w-16">
                    {fmt(percent[stage], 1, ' %')}
                  </span>
                  <span className="mono text-right text-[10px] text-[var(--text-faint)] w-14">
                    {fmt(minutes[stage], 0, ' m')}
                  </span>
                </dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      {/* The night itself. The stages the model predicted, epoch by
          epoch - the picture a sleep physician reads first. */}
      {Array.isArray(r.stages) && r.stages.length > 1 && (
        <SleepHypnogram stages={r.stages as string[]} />
      )}

      {/* The AHI. It is not there, and the panel says why instead of
          showing a number nobody measured: the model stages the
          epochs, and the respiratory events are not part of the input. */}
      {r.ahi === null || r.ahi === undefined ? (
        <div className="inset-well p-3">
          <p className="text-[9.5px] uppercase tracking-widest text-[var(--text-faint)] mb-1">
            AHI
          </p>
          <p className="text-[11px] text-[var(--text-muted)]">
            {r.ahi_reason ??
              'not available: the model stages the epochs of the recording, and the respiratory events are not part of the input.'}
          </p>
        </div>
      ) : (
        <StatGrid
          items={[{ label: 'AHI', value: fmt(r.ahi as number, 1, ' /h') }]}
        />
      )}

      {r.probabilities && Object.keys(r.probabilities).length > 0 && (
        <div className="space-y-2">
          <p className="section-title">epoch probability</p>
          <ProbabilityBars probabilities={r.probabilities} highlight={r.stage} />
        </div>
      )}
      <Note text={r.clinical_note} />
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Inhaler adherence — sounds, technique, peak flow                    */
/* ------------------------------------------------------------------ */

export function AdherenceResult({ result }: { result: ModalityResult }) {
  const r = result.results || {}
  const counts = r.event_counts || {}
  const warnings = Array.isArray(r.warnings) ? r.warnings : []
  const techniques = Array.isArray(r.techniques) ? r.techniques : []
  // The absolute peak flow depends on the microphone gain of the device,
  // so the sidecar only reports it for a calibrated recording. An
  // uncalibrated recording has no peak flow to show.
  const calibrated = r.calibrated === true
  const hasFlow = typeof r.mean_peak_flow_lpm === 'number'

  return (
    <div className="space-y-4 animate-fade-in">
      <Header
        headline={adherenceStatus(r)}
        badges={
          typeof r.technique_score === 'number' ? (
            <span className="badge badge-info">technique {r.technique_score.toFixed(0)}/100</span>
          ) : null
        }
        result={result}
        modality="adherence"
      />
      <StatGrid
        items={[
          { label: 'actuations detected', value: fmt(r.doses_detected, 0) },
          {
            label: 'inhalations heard',
            value: fmt(r.doses_taken, 0),
            // The count is of sounds: an actuation followed by an
            // inhalation.  The model cannot tell whether the drug was
            // inhaled, and the label must not say that it can.
            hint: 'an actuation followed by an inhalation sound',
          },
          {
            label: 'peak flow',
            value: hasFlow ? fmt(r.mean_peak_flow_lpm, 1, ' L/min') : '—',
            hint: hasFlow ? 'calibrated estimate' : 'needs a device calibration',
          },
          {
            label: 'technique score',
            value: typeof r.technique_score === 'number' ? fmt(r.technique_score, 0, ' /100') : '—',
            hint: typeof r.technique_score === 'number' ? 'from the calibrated estimate' : 'needs a device calibration',
          },
        ]}
      />
      <p className="text-[10.5px] text-[var(--text-faint)] leading-relaxed">
        {r.doses_taken_rule || ADHERENCE_RULE} {ADHERENCE_CAVEAT}
      </p>
      {!calibrated && (
        <p className="text-[11px] text-[var(--text-faint)] leading-relaxed">
          The recording is not calibrated, so the absolute peak flow and the
          technique band are not reported: they depend on the microphone gain of
          the device. The relative strength of each inhalation is free of the
          gain and is shown below.
        </p>
      )}
      {techniques.length > 0 && (
        <div className="space-y-2">
          <p className="section-title">inhalations</p>
          <div className="flex flex-wrap gap-1.5">
            {techniques.map((technique: any, index: number) => (
              <span key={index} className="badge">
                {technique.band
                  ? `${technique.band} · ${technique.peak_flow_lpm} L/min`
                  : technique.envelope_peak_relative != null
                    ? `relative ${Math.round(technique.envelope_peak_relative * 100)} %`
                    : 'strength not measured'}
              </span>
            ))}
          </div>
        </div>
      )}
      <div className="space-y-2">
        <p className="section-title">detected events</p>
        <div className="flex flex-wrap gap-1.5">
          {Object.entries(counts).map(([name, count]) => (
            <span key={name} className="badge">
              {name} {fmt(count as number, 0)}
            </span>
          ))}
          {Object.keys(counts).length === 0 && (
            <span className="text-[11px] text-[var(--text-faint)]">no events detected</span>
          )}
        </div>
      </div>
      {warnings.length > 0 && (
        <div className="space-y-1.5" role="alert">
          <p className="section-title">warnings</p>
          {warnings.map((warning: string, index: number) => (
            <p key={index} className="text-[11.5px]" style={{ color: 'var(--warn)' }}>
              {warning}
            </p>
          ))}
        </div>
      )}
      <Note text={r.clinical_note} />
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Survival prognosis — risk score, survival probability                */
/* ------------------------------------------------------------------ */

/** The survival probability as a percentage.
 *
 * The plugin returns a fraction (0.41), not a percentage. Formatting it
 * without the factor printed "0 %" for every horizon — a panel that
 * silently says the patient has a zero chance of surviving the year.
 *
 * The helper lives in `src/lib/format.ts` with its unit test.
 */
export function PrognosticationResult({ result }: { result: ModalityResult }) {
  const r = result.results || {}
  const survival = r.survival_probability || {}

  // The model could not answer: the panel says why and prints no number.
  // Five of the seven features of the model are tumour features, so
  // without the structure set there is nothing to score — and a risk of
  // zero would be a statement about a tumour that was never measured.
  if (!prognosticationAvailable(result)) {
    return (
      <div className="space-y-4 animate-fade-in">
        <Header
          headline="not available"
          badges={<span className="badge badge-warning">no risk reported</span>}
          result={result}
          modality="prognostication"
        />
        <div className="p-3 inset-well" role="status">
          <p className="text-[12px] text-[var(--text-muted)]">{prognosticationReason(result)}</p>
        </div>
        <Note text={r.clinical_note} />
      </div>
    )
  }

  const band = prognosticationBand(result)
  const bandBadge =
    band === 'high' ? 'badge-danger' : band === 'intermediate' ? 'badge-warning' : 'badge-success'
  const percentile = typeof r.risk_percentile === 'number' ? r.risk_percentile : null

  return (
    <div className="space-y-4 animate-fade-in">
      <Header
        headline={prognosticationHeadline(result)}
        badges={
          <>
            {band && <span className={bandBadge}>{band} risk</span>}
            {r.has_tumour === false && <span className="badge badge-warning">no tumour in the scan</span>}
          </>
        }
        result={result}
        modality="prognostication"
      />
      <StatGrid
        items={[
          { label: '1-year survival', value: survivalPercent(survival['1_year']), hint: 'model estimate' },
          { label: '2-year survival', value: survivalPercent(survival['2_year']), hint: 'model estimate' },
          { label: '5-year survival', value: survivalPercent(survival['5_year']), hint: 'model estimate' },
          { label: 'age used', value: fmt(r.age, 0, ' yr'), hint: prognosticationValueHint(result, 'age') },
        ]}
      />
      <StatGrid
        items={[
          {
            label: 'stage group',
            value: fmt(r.stage_group, 0),
            hint: prognosticationValueHint(result, 'stage_group'),
          },
          { label: 'tumour volume', value: fmt(r.gtv_volume_ml, 0, ' ml'), hint: 'from the structure set' },
          { label: 'cox risk', value: fmt(r.cox_ph_log_risk, 3) },
          { label: 'deepsurv risk', value: fmt(r.deep_surv_log_risk, 3) },
        ]}
      />
      <p className="text-[10.5px] text-[var(--text-faint)]">
        {percentile != null && r.risk_percentile_of
          ? `The percentile is the share of the ${r.risk_percentile_of} patients of the training cohort that this patient ranks above. The cohort is scored out of fold — every patient was scored by a model that did not see them — so this is the patient's place in the cohort, not a number on a scale of its own.`
          : 'The risk score is measured against the training cohort.'}
      </p>
      <Note text={r.clinical_note} />
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Classical CV — rule-based CT measurements                            */
/* ------------------------------------------------------------------ */

export function ClassicalCvResult({ result }: { result: ModalityResult }) {
  const r = result.results || {}
  const analysis =
    typeof r.analysis === 'string' && r.analysis ? r.analysis : null

  const headline =
    analysis === null
      ? 'analysis not reported'
      : analysis === 'nodule'
        ? r.nodule_count != null
          ? `${r.nodule_count} nodule${r.nodule_count === 1 ? '' : 's'}`
          : 'nodule count not measured'
        : analysis === 'airway'
          ? `Pi10 ${fmt(r.pi10, 2, ' mm')}`
          : `RV/LV ${fmt(r.rv_lv_ratio, 2)}`

  return (
    <div className="space-y-4 animate-fade-in">
      <Header
        headline={headline}
        badges={
          <>
            {analysis && <span className="badge badge-info">{analysis}</span>}
            {analysis === 'embolism' && r.rv_overloaded === true && (
              <span className="badge badge-danger">RV overloaded</span>
            )}
            {analysis === 'airway' && r.bronchiectasis_criterion_met && (
              <span className="badge badge-warning">bronchiectasis criterion</span>
            )}
          </>
        }
        result={result}
        modality="classical_cv"
      />

      {analysis === 'nodule' && (
        <>
          <StatGrid
            items={[
              { label: 'nodules', value: fmt(r.nodule_count, 0) },
              {
                label: 'largest',
                value: fmt(r.nodules?.[0]?.diameter_mm, 1, ' mm'),
                hint: 'equivalent sphere',
              },
              { label: 'attenuation', value: fmt(r.nodules?.[0]?.mean_hu, 0, ' HU') },
              { label: 'volume', value: fmt(r.nodules?.[0]?.volume_ml, 1, ' ml') },
            ]}
          />
          {Array.isArray(r.nodules) && r.nodules.length > 0 && (
            <div className="space-y-2">
              <p className="section-title">measurements</p>
              {/* Tabular data belongs in a table: a screen reader then
                  reads the column headers with every row. */}
              <div className="inset-well p-2.5 overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr>
                      <th scope="col" className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)] font-normal pb-1">diameter</th>
                      <th scope="col" className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)] font-normal pb-1">attenuation</th>
                      <th scope="col" className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)] font-normal pb-1">volume</th>
                      <th scope="col" className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)] font-normal pb-1">type</th>
                      <th scope="col" className="text-[9.5px] uppercase tracking-wider text-[var(--text-faint)] font-normal pb-1">border contact</th>
                    </tr>
                  </thead>
                  <tbody>
                    {r.nodules.map((nodule: any, index: number) => (
                      <tr key={index} className="mono text-[11px] text-[var(--text-muted)]">
                        <td className="py-0.5 pr-3">{fmt(nodule.diameter_mm, 1, ' mm')}</td>
                        <td className="py-0.5 pr-3">{fmt(nodule.mean_hu, 0, ' HU')}</td>
                        <td className="py-0.5 pr-3">{fmt(nodule.volume_ml, 1, ' ml')}</td>
                        <td className="py-0.5 pr-3">{nodule.classification ?? '—'}</td>
                        <td className="py-0.5">
                          {typeof nodule.border_contact === 'number'
                            ? `${(nodule.border_contact * 100).toFixed(0)} %`
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}

      {analysis === 'airway' && (
        <StatGrid
          items={[
            { label: 'Pi10', value: fmt(r.pi10, 2, ' mm'), hint: 'airways of 3–10 mm' },
            { label: 'wall thickness', value: fmt(r.wall_thickness_mm, 2, ' mm') },
            { label: 'largest lumen', value: fmt(r.largest_lumen_mm, 1, ' mm') },
            { label: 'trachea', value: fmt(r.trachea_diameter_mm, 1, ' mm') },
          ]}
        />
      )}

      {analysis === 'embolism' && (
        <>
          <StatGrid
            items={[
              { label: 'RV/LV ratio', value: fmt(r.rv_lv_ratio, 3), hint: r.threshold != null ? `threshold ${r.threshold}` : 'no threshold reported' },
              { label: 'RV area', value: fmt(r.rv_area_cm2, 1, ' cm²') },
              { label: 'LV area', value: fmt(r.lv_area_cm2, 1, ' cm²') },
              { label: 'RV diameter', value: fmt(r.rv_diameter_mm, 1, ' mm') },
            ]}
          />
          {r.reason && (
            <div className="p-3 inset-well">
              <p className="text-[12px] text-[var(--text-muted)]">{r.reason}</p>
            </div>
          )}
        </>
      )}

      <Note text={r.clinical_note} />
    </div>
  )
}

/* ------------------------------------------------------------------ */
/* Dispatch                                                             */
/* ------------------------------------------------------------------ */

export function ClinicalResult({ modality, result }: { modality: string; result: ModalityResult }) {
  switch (modality) {
    case 'ct_emphysema':
      return <CtEmphysemaResult result={result} />
    case 'ct_quant':
      return <CtQuantResult result={result} />
    case 'sleep_staging':
      return <SleepStagingResult result={result} />
    case 'adherence':
      return <AdherenceResult result={result} />
    case 'prognostication':
      return <PrognosticationResult result={result} />
    case 'classical_cv':
      return <ClassicalCvResult result={result} />
    default:
      return null
  }
}

export const CLINICAL_MODALITIES = [
  'ct_emphysema',
  'ct_quant',
  'sleep_staging',
  'adherence',
  'prognostication',
  'classical_cv',
] as const
