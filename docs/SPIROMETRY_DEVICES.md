# Spirometry devices

Stethos can take its spirometry input from a spirometer that is plugged
into the machine, and it can conduct the test inside the app. This
document describes how a device has to behave, what the app does with
the signal, and what the resulting numbers mean.

Nothing in this workflow leaves the machine. The device is read by the
local sidecar, the signal is analysed in the app, and the record is
written next to the other studies.

---

## 1. What the app does

1. **The technician picks a source.** A device that is plugged in, the
   synthetic test signal, or a flow file that was recorded earlier.
2. **The patient blows into the mouthpiece.** The flow is measured
   live and drawn as a flow-volume loop on the screen.
3. **The app finds the maneuvers and grades them.** The zero point, the
   forced vital capacity, the FEV₁ and the quality grade follow the
   ATS/ERS 2019 spirometry standard.
4. **The technician accepts or rejects each effort.** The best accepted
   effort is the one that is reported.
5. **The session is saved** and handed to the spirometry plugin, which
   interprets it.

The screen also gives the technician something to say to the patient
("blow out as hard and you can", "keep going", "breathe in again").

---

## 2. The device protocol

Spirometers are not a standardised thing: they are a dozen different
USB boxes with a dozen different text formats. Stethos therefore asks
for the smallest thing that works — **one line per sample, with the
flow in it** — and gives the technician a way to say where in the line
the flow is.

### 2.1 The line format

The device writes one sample per line. Two shapes are understood
without any configuration:

| line | read as |
| --- | --- |
| `-4.83` | the flow, −4.83 L/s |
| `0.012,-4.83` | the timestamp 0.012 s and the flow −4.83 L/s |

The flow is **positive while the patient expires** and negative while
they inhale.

### 2.2 The settings

| setting | meaning |
| --- | --- |
| **port** | the serial port, e.g. `/dev/ttyUSB0`, `COM3`, `/dev/tty.usbmodem1234` |
| **baud** | the speed of the port; most USB spirometers use 9600 or 115200 |
| **flow column** | the index of the flow in the line, counted from zero. When it is not set, the shapes of §2.1 are used |
| **sample pattern** | a regular expression with a named group `flow` (and optionally `time`). When it is set, it wins over the column |
| **unit factor** | the factor that brings the value of the device into L/s — `0.001` for a box that reports mL/s |
| **sample rate** | the rate the app assumes when the device sends no timestamps |

### 2.3 Examples

**A device that reports the flow in mL/s, with a timestamp in ms:**

```
settings: unit factor 0.001, sample rate 100
line:     12,-4830        ->  t = 0.012 s, flow = -4.83 L/s
```

**A device with a header and a named field:**

```
settings: sample pattern  t=(?P<time>[\d.]+) f=(?P<flow>[-+0-9.]+)
line:     t=1.250 f=-3.50  ->  t = 1.25 s, flow = -3.5 L/s
```

**A device that writes a status line now and then:**

```
line:     READY           ->  skipped, no flow in it
```

Lines that carry no flow are counted and skipped; they never stop the
capture.

### 2.4 The sampling rate

The ATS/ERS 2019 standard asks for a sampling rate of at least 30 Hz
and recommends 100 Hz or more. The app assumes 100 Hz when the device
sends no timestamps, and the setting can be changed.

### 2.5 On Linux

The user has to be in the `dialout` group to open a serial port:

```sh
sudo usermod -aG dialout "$USER"
```

After that the new group membership takes effect at the next login. An
empty list of ports almost always means this group membership is
missing.

---

## 3. What the app computes

### 3.1 The maneuvers

An effort is a run of samples above the noise floor. The **zero point**
is the last moment before the peak at which the flow was not positive.
The forced vital capacity is the volume expired from there, and the
FEV₁ is the volume expired in the first second.

The **back-extrapolated volume** is the volume between the zero point
and the volume axis, measured on a straight line drawn back from the
point of maximal flow, parallel to the rising part of the curve. It is
the criterion that catches an onset that was detected too early.

### 3.2 The grade (ATS/ERS 2019)

| grade | when |
| --- | --- |
| **A** | FVC ≥ 0.300 L, back-extrapolated volume ≤ 0.150 L and back-extrapolated flow ≤ 0.5 L/s |
| **B** | FVC ≥ 0.300 L and (back-extrapolated volume ≤ 0.300 L or back-extrapolated flow ≤ 0.5 L/s) |
| **C** | FVC ≥ 1.000 L, and both back-extrapolated criteria are worse than B |
| **D** | FVC < 1.000 L, and both back-extrapolated criteria are worse than B |
| **E** | FVC < 1.000 L, back-extrapolated volume ≤ 0.150 L |
| **F** | everything else |

The app also reports the artefacts it can see in the signal: a cough in
the first second, a glottis that closed before the volume was exhaled, a
hesitation at the start, and an expiration that ended while the flow was
still strong.

### 3.3 The repeatability

A session is repeatable when

* at least three maneuvers have the grade A or B,
* the two best FVCs are within 0.150 L of each other,
* the two best FEV₁ values are within 0.150 L, and
* the two best FEV₁/FVC ratios are within 0.05.

The best maneuver is the accepted one with the largest FVC.

### 3.4 What is measured and what is modelled

The **numbers are measured**: FVC, FEV₁, FEV₁/FVC, PEF, FEF₂₅, FEF₅₀,
FEF₇₅, FEF₂₅₋₇₅, PIF and FIVC come out of the flow signal.

Every one of them is shown **with its unit** — FVC in litres, the flows in
litres per second, and FEV₁/FVC as the **percentage** the ATS/ERS standard
reports it as (a measured 0.67 is shown as *67 %*).

The **obstruction pattern, the GOLD stage and the predicted values** come
from the spirometry model — and that model was trained on *synthetic*
pulmonary function traces. It is **not clinically validated**. The app
says so on the screen and in the exported record, and the result carries
a `clinical_note` that says the same thing. Read the measured values and
the loop, and interpret them yourself.

The model's estimate is only shown for the parameters that were actually
**measured**. The regression head estimates every parameter it knows —
eleven of them — and the ones nobody measured are not estimates of
anything the patient has: a maximum voluntary ventilation of 92 L/s is a
number the model made up. The panel says how many of them it left out.

The exported report follows the same rule. The PDF, the DICOM SR and the
FHIR bundle carry the **measured** values with their units; the estimate
of the model is either absent or labelled *"the model's estimate (not
measured)"*; and the FHIR Observations carry the measured values only,
because an Observation with a LOINC code for FVC states the value as a
measurement of that patient.

---

## 4. The API

The sidecar exposes the device. The desktop shell talks to these
endpoints; anything else that wants to may as well.

| endpoint | what it does |
| --- | --- |
| `GET /spirometry/ports` | the serial ports of the machine, plus `demo` |
| `POST /spirometry/start` | starts a capture; the body is the settings of §2.2 |
| `GET /spirometry/stream` | the samples, as server-sent events (`data: {...}`) |
| `POST /spirometry/stop` | stops the capture |

A sample event looks like this:

```json
{"event": "sample", "t": 1.234, "flow": -4.83}
```

The capture also ends with `{"event": "stopped"}`.

The synthetic test signal is the port `demo`. It plays **three** real forced
expirations — an inspiration, a pause and an expiration with the shape of a
normal loop, three times over — so the whole workflow can be tried out, and
tested, without a device on the desk.

Three, and not one, because the repeatability rule of the ATS/ERS standard
needs at least three maneuvers of grade A or B before it can say anything at
all. The three efforts differ a little (their peak flows are 7.4, 7.2 and
7.6 L/s) and they come out at **grade A**: FVC 6.61 / 6.64 / 6.64 L, FEV₁
4.51 / 4.45 / 4.59 L, the two best FVCs **1 mL** apart, the two best FEV₁
78 mL apart and the two best ratios 0.008 apart — the rule passes.

The front end has its own copy of this signal (the device port is only one
of the three sources of a session), and the two copies are asserted to be
sample for sample identical, so the numbers in the test and in the real run
are the same numbers.

---

## 5. Troubleshooting

| symptom | what to check |
| --- | --- |
| no ports are listed | the `dialout` group on Linux; the device is plugged in and powered |
| the capture runs but every line is skipped | the flow column or the sample pattern; try "guess" first |
| the flow is a thousand times too large | the unit factor — a device in mL/s needs `0.001` |
| the FVC is far too small | the sample rate is wrong; a device that sends no timestamps is read at the rate in the settings |
| the FEV₁/FVC ratio is above 1 | the zero point was found in the wrong place; check that the flow is positive while the patient expires |
