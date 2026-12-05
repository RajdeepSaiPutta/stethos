# Test data

Every file in this folder is **synthetic**. Nothing here is the
measurement of a patient, and nothing here is a clinical finding. The
folder exists so that every panel and every published instrument can be
exercised, demonstrated and tested on a machine that has no corpus and
no patient.

The placeholders are generated, not hand-written:

```bash
python scripts/make_placeholder_test_data.py
```

The script asks `python/clinical` for the form of every instrument and
**refuses to write a file when one of the inputs has no placeholder**, so
a new input cannot be forgotten and no file can carry a value the app
does not draw. It also refuses a value the form does not accept: a
number outside its range, a boolean that is not a boolean, a choice that
is not one of the options.

## The modalities

| folder | what it holds |
| --- | --- |
| `breath/` | generated lung-sound recordings with `labels.json` |
| `breath_realistic/` | the same recordings with a realistic spectrum |
| `cxr/` | synthetic chest radiographs with `labels.json` |
| `cxr_realistic/` | the same radiographs with realistic texture |
| `spirometry/` | flow-volume traces of named patterns, as JSON and CSV |
| `spirometry_realistic/` | the same traces in `json/` and `csv/` folders |
| `sleep/` | two hours of one PSG recording of the Sleep-EDF cohort |
| `ct/emphysema/` | one labelled slice of the Copenhagen CT Emphysema Database |
| `ct/nsclc/` | the planning CT of one patient of the TCIA NSCLC-Radiomics cohort |
| `adherence/` | the synthetic inhaler recording of the placeholder set |

Three files sit at the top of the folder for the demos that need a
single input: `breath-high-risk.wav`, `cxr-high-risk.png` and
`spirometry-high-risk.json`.

## The clinical instruments

`clinical-scores/` holds one placeholder file per published instrument:

```json
{
  "score_id": "curb65",
  "name": "CURB-65",
  "category": "Pneumonia",
  "citation": "Lim WS, van der Eerden MM, Laing R, et al. ...",
  "synthetic": true,
  "note": "Synthetic placeholder values for a demo or a test. ...",
  "inputs": { "confusion": false, "urea_gt_7": true, "...": true }
}
```

- `clinical-scores/index.json` lists every instrument with its citation
  and the file that holds its placeholder.
- `clinical-scores/expected-results.json` holds what the local rule
  computes from those placeholders, so a test can compare the app
  against it.
- `clinical-scores/missing-data/` holds the cases where a value was
  **not measured**: the PSI without an oxygen value, Light's criteria
  without the serum LDH upper limit, the GAP index without the DLCO and
  the six-minute walk without the saturation after the walk. Each file
  says what the app has to report.

## The demo set

- `demo/patient.json` — the placeholder patient (68 years, male,
  172 cm, 78 kg).
- `demo/panels.json` — the placeholder input of every panel of the app,
  with the options the panel needs.

## Loading the placeholders into a record

The instruments can be computed and kept in the record of the demo
patient with the sidecar:

```bash
# one instrument
curl -s -X POST http://127.0.0.1:8765/clinical/scores/curb65 \
  -H 'content-type: application/json' \
  -d '{"inputs": {"confusion": false, "urea_gt_7": true, "rr_ge_30": false,
                   "hypotension": false, "age_ge_65": true}}'
```

The endpoint recomputes the score from the inputs it was given, so a
number that no published rule produced cannot enter the record.
