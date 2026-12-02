# Reliability-Aware Uncertainty Quantification for Earth Observation Segmentation

An exploratory reproduction of the SHRUG-FM framework (Gonzalez-Calabuig et al.,
*SHRUG-FM: Reliability-Aware Foundation Models for Earth Observation*,
arXiv:2511.10370), first on burn-scar segmentation (§2–9), then on flood
mapping with two very different models as a model-agnosticism check (§10),
followed by extensions beyond the original method: localized guarantees,
area-total uncertainty, guarantees under geographic shift, robustness to
sensor noise, and a per-experiment "Uncertainty Card" summary (§11). §12
then tests how robust these results are — to training randomness,
test-set sampling, the choice of calibration split, spatial correlation —
and examines further sources of uncertainty: the calibration of the
models' probabilities, the uncertainty of the reference labels
themselves, and the original method's input-level signal from
geophysical covariates (terrain and hydrology) — followed by two practical
remedies: labelled calibration data from a new region, and recalibration
of the probabilities.

## 1. Objective

Geospatial foundation models (GFMs) often fail silently in conditions
underrepresented during pretraining. SHRUG-FM's approach is to combine
several independent uncertainty signals — how unfamiliar the embedding
looks to the model, and how uncertain the model's own ensemble is — into a
single, interpretable risk score that predicts when a model's output is
likely to fail, so that low-confidence predictions can be flagged or
deferred rather than trusted blindly.

This experiment reproduces that approach end-to-end on burn scar
segmentation as a first validation step, using a frozen Earth observation
foundation model, then tests whether the same unchanged pipeline works on
a second task (flood mapping) with two models of very different kinds — a
large, already fine-tuned foundation model and a small network trained
from scratch.

## 2. Data

### 2.1 Dataset

**HLS Burn Scars** (`ibm-nasa-geospatial/hls_burn_scars`): 804 chips of
Harmonized Landsat-Sentinel (HLS) imagery over the contiguous United
States (2018–2021), 512x512 pixels, 6 spectral bands (Blue, Green, Red,
NIR-narrow, SWIR1, SWIR2), with a binary ground-truth mask (burned /
unburned / no-data) per chip.

### 2.2 Train / Validation / Test Split

The publicly released dataset ships only a 2-way split (train/validation);
it does not preserve the original paper's train/validation/test division.
We therefore drew our own fixed-seed random split of all 804 chips:

| Split | Chips | Role |
|---|---|---|
| Train | 485 | Ensemble training + fusion-model fitting |
| Validation | 54 | Fusion-model fitting |
| Test | 263 | Held out — all reported results below |
| (unused) | 2 | Excluded to match the target split sizes exactly |

## 3. Model and Ensemble

- **Backbone**: SSL4EO-S12 ViT-S/16, self-supervised (MoCo) pretrained on
  Sentinel-1/2 imagery, used **frozen** (no fine-tuning).
- **Decoder**: a lightweight convolutional upsampling head trained from
  scratch on top of the frozen backbone's patch embeddings, producing a
  per-pixel burned/unburned probability map.
- **Ensemble**: 5 decoder members, each trained independently on a
  bootstrap resample of the 485 training chips (a *bootstrap ensemble*,
  following SHRUG-FM's choice for the burn-scar task specifically), 20
  epochs each. Training loss decreased consistently across all 5 members
  (e.g. member 3: 0.32 → 0.077), indicating stable convergence.
- **Per-chip quality**: mean segmentation F1 across the ensemble was 0.625
  (train), 0.611 (validation), 0.650 (test).

## 4. Uncertainty Signals

Two of the three signal families from the original framework were
computed:

### 4.1 Representation-level familiarity (embedding OOD)

For each chip, the frozen backbone's embedding is compared against a
reference set of embeddings via k-means clustering (24 clusters):

- **Normalized centroid distance** — how far the chip's embedding sits
  from its nearest cluster centre, relative to the typical spread of that
  cluster.
- **NCDD (nearest-centroid distance deficit)** — how much closer the
  embedding is to its own assigned cluster than to all the others; a low
  or negative value flags an embedding that doesn't clearly belong to any
  familiar cluster.

Reference set used: the 485 training chips' own embeddings (see §13 for
why this matters).

### 4.2 Predictive uncertainty (ensemble disagreement)

For each chip, averaged over the region the ensemble predicts as burned:

- **Predictive entropy** — how uncertain the ensemble's *averaged*
  prediction is.
- **Mutual information** — how much the 5 ensemble members *disagree*
  with each other (the "epistemic" component of uncertainty).

### 4.3 Not yet included: input-level covariate OOD

The original framework's third signal family — percentile rank of
geophysical covariates (elevation, land cover, hydrological attributes)
against the pretraining distribution — requires auxiliary geospatial
datasets (Copernicus DEM, HydroATLAS) that have not yet been sourced.
Results below reflect the two signal families above only.
*Update: this signal was added later and is evaluated in §12.5; §5–11
are unchanged and still use the two families above.*

## 5. Signal Fusion

The four signals above are combined via a shallow, interpretable decision
tree (max depth 3), after a correlation filter and recursive feature
elimination narrow the signal set down. The tree is trained to predict
**failure** — defined as a chip's segmentation F1 falling below 0.6 — using
only the training and validation chips; the test chips are held out
entirely for evaluation.

## 6. Evaluation

Standard selective-prediction metrics, computed on the 263 held-out test
chips:

- **AURC** (Area Under the Risk-Coverage curve) — overall risk across all
  coverage levels; lower is better.
- **Risk@0.5 / Risk@0.75** — expected failure rate if only the 50% / 75%
  most-confident chips are accepted; lower is better.
- **AUDP** (Area Under the Discard-Performance curve) — segmentation
  quality (F1) as increasingly uncertain chips are discarded; higher is
  better.

Each metric is reported for the **fused** risk score, for each
**individual signal used alone**, and for a **random** (no-information)
baseline, to test whether combining signals adds value over any single
one.

## 7. Results

| Risk signal | AURC ↓ | Risk@0.5 ↓ | Risk@0.75 ↓ | AUDP ↑ |
|---|---|---|---|---|
| **Fused (all 4 signals)** | **0.096** | **0.057** | **0.110** | **0.765** |
| Predictive entropy (alone) | 0.214 | 0.099 | 0.137 | 0.673 |
| Mutual information (alone) | 0.286 | 0.224 | 0.233 | 0.628 |
| Normalized centroid distance (alone) | 0.264 | 0.270 | 0.289 | 0.664 |
| NCDD (alone) | 0.387 | 0.384 | 0.314 | 0.584 |
| Random discard (no information) | 0.302 | 0.281 | 0.290 | 0.636 |

↓ lower is better, ↑ higher is better. Bold = best-performing row per column.

## 8. Interpretation

- **Fusing signals clearly outperforms any single signal.** The fused
  score roughly halves AURC relative to the best individual signal
  (predictive entropy) and achieves the best score on every metric. This
  reproduces the central claim of the framework: a simple, interpretable
  combination of independent uncertainty signals identifies likely
  failures better than any one signal alone.
- **Predictive uncertainty (entropy) is the strongest individual signal**,
  clearly better than random and better than either embedding-OOD signal.
  This suggests that, for this task, *how confident the ensemble is*
  carries more failure-relevant information than *how unfamiliar the
  input embedding looks*.
- **The two embedding-OOD signals (NCDD, normalized centroid distance),
  used alone, perform at or below the random baseline.** This is the one
  result that should be read with caution rather than taken as a finding
  about the method itself — see §13.

## 9. Formal Guarantees: Conformal Prediction

As a further validation step beyond selective risk/AURC, we checked
whether formal statistical coverage guarantees (conformal prediction)
hold on top of the same model, and whether they hold *uniformly* across
the geography covered by the test set — a spatial-fairness check, since
average performance can look good while performance in some areas is
quietly much worse.

### 9.1 Method

A fresh 50/50 split of the previously held-out test set (263 chips) was
used: one half for conformal calibration, the other for final evaluation,
keeping this check fully independent of both the ensemble training and
the fusion-model fitting above. Three variants were compared:

- **Split conformal**: a single global threshold calibrated to target 90%
  coverage.
- **Mondrian conformal**: a separate threshold per geographic quadrant
  (chips grouped by whether they fall north/south and east/west of the
  median chip location), testing whether region-specific calibration
  improves spatial fairness.
- **Conformal fusion**: the same global approach as split conformal, but
  with the nonconformity score rescaled by each chip's predictive-entropy
  difficulty, testing whether accounting for a chip's inherent prediction
  difficulty improves coverage.

A fourth method, **conformal risk control**, separately calibrated a
probability threshold for classifying pixels as "burned" to guarantee the
pixel-level false-negative rate (missed burned pixels) stays below a
20% target.

### 9.2 Results

Target coverage: 90%.

| Method | Overall coverage | Best region | Worst region | Coverage disparity ↓ |
|---|---|---|---|---|
| Split conformal | 88.7% | 94.4% (SE) | 76.8% (SW) | 0.177 |
| Mondrian conformal | 88.8% | 91.1% (SE) | 79.8% (SW) | **0.113** |
| Conformal fusion | 88.7% | 94.7% (SE) | 77.2% (SW) | 0.175 |

Conformal risk control: target false-negative rate ≤ 20%; achieved 15.5%
on the evaluation half.

### 9.3 Interpretation

*These figures come from one random calibration/evaluation split. Repeated
over 50 splits (§12.2), the disparities are smaller — 0.105 global, 0.080
Mondrian — and the missed-pixel rate is 0.160 ± 0.010; the qualitative
conclusions below hold.*

- **A single global coverage threshold is not spatially fair.** Split
  conformal hits its overall 90% target on average, but coverage ranges
  from 76.8% in the worst-covered region to 94.4% in the best — one
  region is substantially under-served relative to the rest, something
  the overall-coverage number alone completely hides.
- **Region-specific calibration (Mondrian conformal) measurably improves
  this.** Coverage disparity drops by about a third (0.177 → 0.113) when
  the threshold is calibrated separately per region instead of globally —
  direct evidence that *where* a chip is matters for how well-calibrated
  its guarantee is, and that accounting for this explicitly helps,
  echoing the same spatial-fairness concern that motivates the broader
  framework.
- **Difficulty-normalization alone does not fix geographic unfairness.**
  The conformal-fusion variant — rescaling by how uncertain the model's
  own prediction is — performs almost identically to the plain global
  approach. This is an informative negative result: a signal capturing
  *how hard a prediction is* is not a substitute for a signal capturing
  *where it comes from*; the under-coverage in the worst region looks like
  a systematic geographic effect, not just a byproduct of generically
  harder chips happening to be there.
- **The risk-control guarantee held with room to spare**, a useful
  complementary result showing the same cached outputs can support a
  different kind of formal guarantee (bounding one specific error type)
  rather than only general coverage.

## 10. Model-Agnostic Check: Flood Mapping with Two Different Models

A central claim of the framework is that it works with *any* model: the
uncertainty pipeline consumes only a model's output probabilities (and,
where available, its internal representations), never its internals. To
test this, the identical pipeline from §4–6 — same signals, same fusion,
same metrics — was run on a second task with two models that differ in
almost every respect. Only the thin model-specific "adapter" layer changed.

### 10.1 Data

**Sen1Floods11** (Cloud to Street): 446 hand-labeled Sentinel-2 chips
(512x512, 10 m resolution) from 11 flood events across 5 continents, with
water / not-water / no-data masks. The same 6 spectral bands as the burn
scar data were used — here a true subset of the full 13-band product, not
a zero-filled approximation.

To test robustness to geographic distribution shift, a whole region was
held out: **all West African chips (Ghana, Nigeria) form the test set**
(71 chips); the rest — including the third African event, Somalia — are
split 338 train / 37 validation. (The original intent was to hold out all
of Africa; an error in the approximate continent assignment placed
Somalia's chips with Asia. West Africa remains genuinely unseen, so the
experiment is valid as a regional hold-out, but it is not a whole-continent
one — see §13.8.)

### 10.2 The two models

| | Prithvi-EO-2.0 | U-Net |
|---|---|---|
| Type | Large foundation model (~300M parameters) | Small CNN trained from scratch |
| Training | Already fine-tuned for flood mapping by its authors; used frozen | Trained here on the 338 training chips |
| Source of "ensemble" uncertainty | Test-time augmentation: the same model run on 5 rotated/flipped views of each chip | A true ensemble: 5 independently trained networks |
| Representation (embedding) signal | Available | Not applicable — no pretraining to be familiar or unfamiliar with |

Both achieved essentially the same segmentation quality on the West
African test set:

| | Pooled F1 (all pixels) | Pooled IoU | Mean per-chip F1 |
|---|---|---|---|
| Prithvi-EO-2.0 | 0.908 | 0.831 | 0.593 |
| U-Net | 0.901 | 0.820 | 0.610 |

Pooled scores, computed over all pixels as is conventional for this
dataset, are in the expected range. The much lower per-chip average comes
from chips with very little water: 40 of the 71 test chips contain less
than 1% water, and on those a handful of wrong pixels collapses the F1
(Prithvi's mean per-chip F1 is 0.30 on chips with <1% water, 0.89 on chips
with >10%). The test region is unusually dominated by such near-empty
chips (56%, vs. 31% in training).

### 10.3 Results

Both models were scored on the same 46 test chips (chips where neither a
flood was present nor predicted have no defined F1 and are excluded).

| Risk signal | Prithvi AURC ↓ | U-Net AURC ↓ |
|---|---|---|
| **Fused** | **0.246** | **0.120** |
| Predictive entropy (alone) | 0.401 | 0.155 |
| Mutual information (alone) | 0.255 | 0.216 |
| Normalized centroid distance (alone) | 0.255 | — |
| NCDD (alone) | 0.450 | — |
| Random discard (≈ base failure rate) | 0.389 | 0.345 |

AUDP (↑): fused Prithvi 0.683 (mutual information alone: 0.690); fused
U-Net **0.770** (best single: 0.752).

### 10.4 Interpretation

- **The pipeline is model-agnostic in practice.** It ran unchanged on a
  frozen 300M-parameter foundation model and on a small network trained
  from scratch, degrading gracefully where a signal didn't apply (no
  embedding signal for the U-Net) rather than breaking.
- **The benefit of fusion depends on the quality of the underlying
  signals.** For the U-Net, fusion again clearly beats every individual
  signal (AURC ~22% below the best single signal), reproducing the burn
  scar result. For Prithvi, fusion is only marginally better than its best
  single signal on AURC and slightly worse on AUDP.
- **Test-time augmentation appears to be a weak substitute for a real
  ensemble.** The two models segment equally well (pooled F1 0.908 vs.
  0.901, §10.2) and have similar base failure rates, yet Prithvi's best
  fused risk score is about twice as poor as the U-Net's — so the gap lies
  in the quality of the uncertainty, not of the predictions. A plausible explanation —
  not yet tested — is that five rotated or flipped views of a single model
  disagree far less, and less informatively, than five independently
  trained models. Notably, Prithvi's predictive entropy is no better than
  random, while its mutual information (disagreement between views) is
  informative.

  *Revised in §12.3: across five retrained U-Net ensembles the fused AURC
  ranges from 0.094 to 0.243, and Prithvi's 0.220 falls inside that range.
  The U-Net run reported here was one of its better ones, so the gap
  between the two models is not established, and neither is the
  explanation above. Fusion beating the best single signal for the U-Net
  does hold in all five seeds.*
- **The embedding-familiarity signal behaves differently here.** On burn
  scars it was no better than random (§8); with Prithvi's own fine-tuned
  representations it is among the best individual signals. This is
  consistent with the explanation in §13.2 that the burn scar result
  reflected a poor reference set rather than a flaw in the signal itself.
- **"Failure" here is partly "little water".** Failure is defined per chip
  (F1 < 0.6), and on this test set many failures are near-empty chips
  (§10.2). Part of what the risk signals detect is therefore that a chip
  contains little water, rather than that the model got a substantial
  flood wrong. This is the same failure definition as the original study,
  but its meaning depends on how much water the test chips contain.

## 11. Extensions Beyond the Original Method

Five additions that go beyond SHRUG-FM. Nothing was retrained: §11.1–11.3
and §11.5 reuse the model outputs of §7–10, and §11.4 re-runs the same
trained models on deliberately perturbed inputs.

### 11.1 Localized guarantees (burn scars)

§9 showed that one global coverage threshold under-serves some regions,
and that a separate threshold per fixed quadrant (Mondrian) helps. A
softer alternative is **localized conformal prediction**: each chip gets
its own threshold, computed from calibration chips weighted by how close
they are geographically *and* how similar their embedding is. This needs
no predefined regions.

| Method | Overall coverage | Worst region | Coverage disparity ↓ |
|---|---|---|---|
| Split (one global threshold) | 88.7% | 76.8% | 0.177 |
| Localized (geography + embedding) | 89.1% | 78.2% | 0.153 |
| Mondrian (one threshold per quadrant) | 88.8% | 79.8% | **0.113** |

Localized calibration reduces the disparity, but less than explicit
regions. The likely reason is the neighbourhood size: the automatic
choice (the median distance between calibration chips) came out at about
14° of latitude/longitude, roughly a third of the continental US, so the
"local" weighting is barely local. Smaller neighbourhoods trade
localization against having enough calibration data per chip; this was
not tuned.

*Repeated over 50 splits (§12.2), localized calibration matches Mondrian
(disparity 0.077 vs. 0.080); the single-split ranking above, and the
neighbourhood-size explanation, do not survive.*

### 11.2 Uncertainty on area totals (burn scars)

Decision-makers often need a total — how much area burned in a district —
rather than a per-pixel or per-chip prediction. Chips were grouped into
2°x2° grid-cell "districts" (a stand-in for administrative units), and
two kinds of interval were computed on burned-area totals:

- **A conformal interval per district**, calibrated against the true
  totals of other districts: 91% of the 79 evaluation districts had their
  true burned area inside their interval (target 90%). The guarantee
  holds — but the intervals are wide, about ±67% of a typical district's
  total, so they are valid without being operationally precise.
- **A block-bootstrap interval on the grand total**, resampling whole
  districts: predicted 586k burned pixels, true 886k, interval
  [428k, 755k] — **the true total falls outside it**. The model
  under-predicts total burned area by about a third, and a bootstrap over
  the model's own predictions can only describe how those predictions
  vary, not how far they are from the truth.

The contrast is the point: an uncertainty estimate built only from the
model's outputs (the bootstrap) is blind to systematic bias, while one
calibrated against observed outcomes (conformal) is not.
*§12.7: recalibrating the probabilities on validation data, or lowering
the decision threshold to 0.27, removes most of this under-prediction.*

### 11.3 Do guarantees survive an unseen region? (flood mapping)

The West African hold-out (§10.1) offers a natural test: are guarantees
calibrated on *other* continents still valid on an unseen region? For each
model, conformal coverage and a guarantee on missed flood pixels (false
negative rate ≤ 20%) were calibrated either on chips from other
continents, or — as an in-region reference — on half of the West African
chips, and both were evaluated on the same remaining West African chips.

| | Coverage, calibrated elsewhere | Coverage, calibrated in-region | Missed-flood rate, calibrated elsewhere (target ≤ 0.20) | Missed-flood rate, calibrated in-region |
|---|---|---|---|---|
| Prithvi | 94.6% | 94.5% | **0.33** | 0.26 |
| U-Net | 95.3% | 93.9% | **0.36** | 0.31 |

- **The general coverage guarantee transferred**: calibrating on other
  continents still gave at least the promised 90% coverage on West Africa,
  with negligible differences between flood events. This is less
  demanding than it sounds — most pixels are easy "not water" background,
  which dominates pixel-level coverage.
- **The missed-flood guarantee did not transfer.** Calibrated elsewhere,
  both models miss a third or more of West African flood pixels against a
  20% target. The decision threshold learned on other continents is too
  strict for this region, where the models are less confident about flood
  pixels (calibrating in-region selects a looser threshold). For flood
  response, missed flood pixels are the error that matters most — and it
  is precisely the guarantee that broke under geographic shift.
- Even in-region calibration overshot the target, with only 35
  calibration chips. Conformal risk control holds on average over random
  calibration sets rather than for every individual one, so with this
  little data the overshoot may be sampling noise; repeated splits are
  needed to tell.

*Repeated over 50 splits (§12.2): calibrated elsewhere, the missed-flood
rate averages 0.29 for both models (target met in ≤ 4% of splits); in-region,
0.17 (Prithvi) and 0.21 (U-Net). §12.6 shows that in-region calibration with
this few chips mostly cannot certify any threshold.*

### 11.4 Robustness to sensor noise (both tasks)

Every satellite measurement carries sensor noise, so the input itself is a
source of uncertainty that none of the signals above measures directly. To
test it, random noise was added independently to every pixel and spectral
band of the test images, at five levels: from a standard deviation of
0.002 in reflectance (roughly the noise of the Sentinel-2 sensor itself)
up to 0.05 (a deliberate stress test, comparable to the reflectance of
water in the infrared bands). All three trained models were re-run on the
noisy images, each receiving exactly the same noise. The failure detector
is the one fitted on clean data in §7 and §10 — it never sees noisy
examples — mirroring a deployment in which data quality degrades without
warning. Three questions were asked: does accuracy fall, does the failure
detector still work, and is a chip's *sensitivity* to noise itself a useful
warning signal?

**Accuracy under noise** (pooled F1; burn scars on 263 test chips, floods
on 45):

| Noise level | Burn scars (SSL4EO) | Floods (Prithvi) | Floods (U-Net) |
|---|---|---|---|
| none | 0.761 | 0.908 | 0.903 |
| 0.002 (sensor level) | 0.761 | 0.909 | 0.903 |
| 0.01 | 0.763 | 0.906 | 0.903 |
| 0.02 | 0.768 | 0.896 | 0.902 |
| 0.05 (stress test) | 0.783 | 0.845 | 0.899 |
| *pixels changing label at 0.002 / 0.05* | *0.05% / 1.7%* | *0.07% / 4.0%* | *0.04% / 0.9%* |

- **Noise at the sensor's own level is negligible** for all three models:
  fewer than one pixel in a thousand changes its predicted label. For these
  products, random sensor noise is not a material source of uncertainty.
- **Under stress, robustness depends on the model.** Prithvi starts missing
  water: recall falls from 0.90 to 0.75, the mapped water area shrinks from
  99% to 78% of the true area, and the share of failed chips rises from 36%
  to 58%. The U-Net, trained on this dataset at full resolution, is
  essentially unaffected.
- **The burn-scar model's rising F1 is not a benefit of noise.** Noise makes
  the model mark more pixels as burned (mapped area rises from 69% to 78%
  of the true area; recall 0.64 → 0.70, precision 0.93 → 0.89), which
  partly offsets its systematic under-prediction of burned area (§11.2).
  It is an existing bias interacting with the perturbation, not robustness.
  Two other factors damp the effect for this model: the images are
  downsampled before prediction (§13.5), which averages part of the noise
  away, and dark pixels whose noisy value would be negative are set to
  zero, which slightly brightens the darkest bands.

**The failure detector under noise (Prithvi)** — the only model whose
failures actually change:

| Noise level | Share of chips failing | Mean predicted risk | Fused AURC | Random AURC |
|---|---|---|---|---|
| none | 0.36 | 0.29 | 0.220 | 0.360 |
| 0.01 | 0.36 | 0.29 | 0.225 | 0.360 |
| 0.02 | 0.36 | 0.34 | 0.237 | 0.360 |
| 0.05 | 0.58 | 0.58 | 0.416 | 0.553 |

- **The detector degrades gracefully.** Though fitted only on clean data, it
  beats random at every noise level, and its *average* predicted risk rises
  in step with the actual failure rate (from 0.29 to 0.58 while failures
  rise from 0.36 to 0.58).
- **The embedding-familiarity signal reacts as intended here.** Noisy
  inputs are judged less familiar — the distance to the nearest training
  cluster grows by 38% at the highest noise level — the one setting in this
  report where this signal clearly flags a genuine shift in the input.
  Predictive entropy also rises (0.31 → 0.46).
- **Ranking within the degraded set weakens.** Relative to random, the
  fused AURC goes from 61% of the random value to 75%, and which chips lose
  the most accuracy is only weakly related to which chips gain the most
  predicted risk (rank correlation 0.30).
- For the burn-scar model and the U-Net, whose predictions barely change,
  the detector's performance is unchanged (fused AURC 0.096 → 0.092 and
  0.114 → 0.113).

**Noise sensitivity as a warning signal.** For every chip, the average
change in predicted probability under five independent noise draws (level
0.01) was used as a candidate input-level uncertainty signal, on clean test
data:

| AURC (lower is better) | Burn scars | Floods (Prithvi) | Floods (U-Net) |
|---|---|---|---|
| Noise sensitivity alone | 0.295 | 0.546 | 0.409 |
| Random | 0.302 | 0.360 | 0.359 |
| Fused, without noise sensitivity | 0.096 | 0.220 | 0.114 |
| Fused, with noise sensitivity | 0.096 | 0.189 | 0.135 |

- **On its own the signal does not identify failures**: it is no better
  than random for burn scars and *worse* than random for floods. For floods
  the relationship is inverted for a simple reason: predictions change most
  where there is a lot of water edge to perturb, whereas the failure-prone
  chips are the near-empty ones (§10.4), where there is nothing to change.
- **Adding it to the fused detector is inconsistent**: no effect for burn
  scars, an improvement for Prithvi, a deterioration for the U-Net. With 45
  flood chips (16 failures) these differences are within sampling noise
  (§13.8), and the Prithvi gain more plausibly reflects the signal acting
  as a proxy for how much water a chip contains than for how reliable the
  prediction is.
- The measurement itself is stable (varying by 1–12% between noise draws),
  so the negative result is not a matter of noisy estimation.

Taken together: random sensor noise at realistic levels does not threaten
these maps, and sensitivity to it is not a useful per-chip warning signal,
so it is not added to the default fused detector. The perturbation test is
valuable instead as a **stress test**: it exposed a model-specific weakness
(Prithvi loses water under heavy noise; the U-Net does not) that clean test
data could not reveal, and showed that the failure detector degrades
gracefully rather than abruptly when input quality drops.

### 11.5 Uncertainty Cards

To make these results usable outside a technical report, each experiment
is summarised in a one-page **Uncertainty Card**
(`uncertainty_card_burn_scars.md`, `uncertainty_card_sen1floods11_prithvi.md`,
`uncertainty_card_sen1floods11_unet.md`): an accept/defer recommendation
(e.g. for the flood U-Net, accepting every prediction implies a ~35%
failure rate, while accepting only the 50% most confident and deferring
the rest to review implies ~7%), which uncertainty signals carry the
information, per-region coverage, behaviour under geographic shift, area
totals, and risk-control status.

## 12. Robustness and Further Sources of Uncertainty

§7–11 each rest on a single training run and a single random division of
the test chips into calibration and evaluation halves, and they treat the
model's probabilities and the reference labels at face value. This section
tests those assumptions. Nothing here retrains the original models; the
training-seed replicates in §12.3 are additional runs.

### 12.1 Are the pixel probabilities themselves calibrated?

Everything downstream — entropy, conformal scores, area estimates — reads
the model's per-pixel probabilities. A model is *calibrated* if, among
pixels it gives a 70% chance of being burned or flooded, about 70% are.
The table gives the expected calibration error (ECE: the average gap
between predicted probability and observed frequency) over all test pixels
and over the "uncertain" pixels only (predicted probability between 0.1
and 0.9), where calibration matters for decisions; easy background pixels
dominate the first number.

| | ECE, all pixels | ECE, uncertain pixels | Uncertain pixels, after temperature scaling |
|---|---|---|---|
| Burn scars (SSL4EO) | 0.025 | **0.108** | 0.133 |
| Floods (Prithvi) | 0.009 | 0.014 | 0.045 |
| Floods (U-Net) | 0.004 | 0.051 | 0.068 |

- **Prithvi's probabilities are well calibrated**, even in the uncertain
  range; the U-Net is moderately so.
- **The burn-scar model systematically understates the chance of a burn.**
  Pixels it rates at 35% are burned 53% of the time, and those at 45%, 69%
  of the time. This is the pixel-level face of the area under-prediction in
  §11.2: with these probabilities a decision threshold of 0.5 is too high,
  and a lower one would map burned area more faithfully.
- **Temperature scaling — the standard post-hoc fix, one scaling factor
  fitted on validation data — made the uncertain pixels worse for every
  model.** For the burn-scar model the error is a shift, not over- or
  under-confidence, which a single scaling factor cannot correct. For the
  flood models the validation chips come from other continents, and a
  correction learned there does not carry over to West Africa — the same
  pattern as the missed-flood guarantee in §11.3.
  *§12.7 shows that a correction able to shift the probabilities removes
  the burn-scar bias.*

### 12.2 How stable are the guarantees, and do they survive spatial blocking?

Each conformal analysis in §9 and §11 was repeated over **50 random
calibration/evaluation splits**. To test the second assumption — that
calibration and evaluation chips are interchangeable, which nearby,
correlated chips violate — each was also repeated over 50 **spatially
blocked** splits, in which whole grid cells (2° for burn scars, 118 cells;
0.5° for floods, 23 cells) go to one side or the other, so calibration and
evaluation never share a neighbourhood.

**Burn scars** (mean ± standard deviation over 50 splits):

| | Random split | Spatially blocked |
|---|---|---|
| Coverage (target 90%) | 90.1% ± 1.8 | 90.1% ± 1.8 |
| Coverage disparity: one global threshold | 0.105 ± 0.035 | 0.113 ± 0.039 |
| Coverage disparity: one threshold per region (Mondrian) | 0.080 ± 0.032 | 0.091 ± 0.043 |
| Coverage disparity: localized | **0.077 ± 0.035** | **0.083 ± 0.042** |
| Missed burned pixels (target ≤ 0.20) | 0.160 ± 0.010 | 0.169 ± 0.029 |
| … splits meeting the target | 100% | 86% |
| Bootstrap interval contains the true burned area | 12% | 30% |

- **The single split of §9 and §11.1 overstated every disparity** (0.177,
  0.113 and 0.153). The ordering of the region-aware methods also changes:
  averaged over splits, localized calibration is as fair as explicit
  regions, not worse, so the neighbourhood-size explanation offered in
  §11.1 is not needed. Both reduce the disparity of a single global
  threshold by about a quarter; the split-to-split spread (± 0.035) is as
  large as that improvement, so a single split cannot rank them.
- **Coverage holds under spatial blocking.** Calibrating on one set of
  areas and evaluating on entirely different ones leaves the 90% coverage
  untouched — reassuring evidence that correlation between neighbouring
  chips does not inflate it here.
- **The missed-pixel guarantee becomes less dependable under blocking.**
  It still meets its target on average (all that conformal risk control
  promises), but fails in 14% of blocked splits and varies three times as
  much — the guarantee is an average over calibration sets, and spatially
  coherent calibration sets are more variable.
- **The area-total finding of §11.2 is systematic.** The model predicts
  70% ± 3% of the true burned area in every split, and the bootstrap
  interval, which cannot see that bias, misses the truth in most of them.

**Floods: the missed-flood guarantee under geographic shift.** The §11.3
comparison was repeated in the same way, adding a third, new calibration
strategy: **weighted conformal risk control**. A classifier learns to tell
calibration chips (other continents) from the target region's chips using
only label-free descriptors of each chip (predicted water fraction, mean
probability and entropy, share of uncertain pixels); calibration chips
that look like the target region then count more when the threshold is
set. This needs target-region imagery, but no target-region labels.

| Mean missed-flood rate (share of splits meeting the ≤ 0.20 target) | Prithvi | U-Net |
|---|---|---|
| Calibrated on other continents | 0.286 (4%) | 0.290 (0%) |
| Calibrated on other continents, re-weighted | 0.298 (2%) | 0.246 (16%) |
| Calibrated in-region | **0.172 (74%)** | 0.215 (34%) |

Coverage stayed above target throughout (93–94% calibrated elsewhere,
90% in-region), and spatial blocking changed none of these numbers
materially.

- **The breakdown of the missed-flood guarantee under geographic shift is
  robust**, not an artefact of one split: calibrated elsewhere, both
  models miss about 29% of West African flood pixels and almost never meet
  the 20% target. (The single split of §11.3, at 0.33 and 0.36, was on the
  pessimistic side.)
- **In-region calibration restores it for Prithvi but only partly for the
  U-Net**, whose average stays slightly above target.
  *Correction (§12.6): in most of these splits no threshold could be
  certified with the ~14 water-containing calibration chips available, and
  the most permissive threshold was used; the in-region figures describe
  that threshold, not a certified guarantee.*
- **Re-weighting closes part of the gap for the U-Net (0.29 → 0.25) and
  none for Prithvi.** The weights stay close to uniform — the ~30
  calibration chips retain an effective size of 27–30 — because the
  label-free descriptors barely distinguish West Africa from the other
  continents. Whatever makes flood pixels harder to detect there is not
  visible in them. Shift correction is only as good as the descriptors
  that detect the shift; richer ones (embeddings, the input covariates of
  §4.3) are the natural next attempt.
  *Correction (§12.5): in 22% of the U-Net splits no threshold could be
  certified and the most permissive one was used, so part of this U-Net
  improvement comes from that fallback rather than from re-weighting.
  Covariate descriptors, tried in §12.5, separate the regions too well for
  re-weighting to work at all.*

### 12.3 How much do the failure-prediction results depend on chance?

Two kinds of chance affect the headline results of §7 and §10. **Training
randomness**: each ensemble was retrained four more times with different
random seeds (initialisation, data order and, for burn scars, the
bootstrap resample), on the same data split, and the full evaluation
repeated (five seeds in total; Prithvi is a fixed published model and has
none). **Test-set sampling**: for the original run, the test chips were
resampled with replacement 2,000 times, giving 95% confidence intervals.
All runs of a task are scored on the same test chips.

| AURC (lower is better) | Burn scars | Floods: U-Net | Floods: Prithvi |
|---|---|---|---|
| Fused, mean ± sd over 5 seeds (range) | **0.094 ± 0.024** (0.069–0.122) | **0.143 ± 0.059** (0.094–0.243) | — |
| Best single signal, mean ± sd over seeds | 0.219 ± 0.090 (entropy) | 0.189 ± 0.089 (entropy) | — |
| Random, mean ± sd over seeds | 0.259 ± 0.072 | 0.362 ± 0.064 | — |
| Seeds in which fused beats the best single signal | 5 of 5 | 5 of 5 | — |
| Original run: fused, 95% CI | 0.096 [0.062, 0.136] | 0.114 [0.036, 0.225] | 0.220 [0.097, 0.358] |
| Original run: fused − best single, 95% CI | **−0.118 [−0.184, −0.042]** | −0.037 [−0.187, 0.078] | −0.021 [−0.144, 0.083] |
| Original run: fused − random, 95% CI | **−0.197 [−0.232, −0.161]** | **−0.219 [−0.296, −0.134]** | **−0.136 [−0.212, −0.060]** |

Burn-scar Risk@0.5 over the five seeds is 0.055 ± 0.026, against
0.090 ± 0.038 over 30 seeds in the original study.

- **The central claim holds up.** In every model, every seed and the
  bootstrap, the fused uncertainty score identifies failing chips far
  better than chance; the confidence intervals for "fused minus random"
  exclude zero everywhere.
- **For burn scars, fusion is reliably better than any single signal**: in
  all five seeds, and with a confidence interval that excludes zero. This
  is now the best-supported result in the report.
  *Qualified in §12.7: after recalibrating the model's probabilities,
  predictive entropy alone nearly matches the fused score, and the
  interval of the difference includes zero.*
- **For floods, fusion is better on average but not demonstrably so.** It
  beat the best single signal in all five U-Net seeds, but on 45 test
  chips the confidence intervals of the difference include zero for both
  models.
- **Training randomness is as large as the differences previously
  interpreted.** The U-Net's fused AURC ranges from 0.094 to 0.243 across
  seeds, and the original run (0.114) was one of its better ones. Prithvi's
  0.220 lies inside that range, so the §10 conclusion that the U-Net's
  uncertainty identifies failures much better than Prithvi's does **not**
  survive: it rested on comparing one fortunate U-Net run with Prithvi.
  Segmentation quality varies too (mean per-chip F1 0.57–0.64 across U-Net
  seeds, 0.61–0.73 across burn-scar seeds).

### 12.4 How uncertain is the reference itself? (flood mapping)

Every result in this report scores the models against the Sen1Floods11
hand labels as if they were the truth. Sen1Floods11 also provides an
independent labelling of the same chips, derived automatically from
Sentinel-1 radar (Otsu thresholding of backscatter). Neither is the
truth: annotators make judgement calls at flood edges, radar misses
flooded vegetation and urban flooding, and the radar and optical images
can be a few days apart. Their disagreement is therefore a lower bound on
how uncertain the reference is. Comparisons below use the West African
test chips and only pixels valid in both labellings.

**The two labellings disagree substantially.** They agree on 94.5% of
pixels, but most of those are dry background: agreement beyond chance
(Cohen's κ) is 0.68, the radar labels reach an F1 of only 0.71 against
the hand labels, they mark less water (7.4% vs. 11.5% of pixels), and a
fifth of the chips differ on more than 5% of their pixels.

| | Prithvi | U-Net |
|---|---|---|
| Pooled F1 against hand labels | 0.91 | 0.90 |
| Pooled F1 against radar labels | 0.73 | 0.72 |
| Share of failed chips, hand / radar reference | 38% / 60% | 32% / 64% |
| Chips whose failure status flips | 10 of 47 | 14 of 44 |
| Fused failure predictor AURC, hand reference (random) | 0.23 (0.45) | 0.11 (0.29) |
| Fused failure predictor AURC, radar reference (random) | 0.48 (0.63) | **0.50 (0.46)** |
| Entropy AURC, radar reference | 0.45 | 0.32 |
| Conformal coverage, hand / radar reference (target 90%) | 90.8% / 89.5% | 90.5% / 89.6% |
| Predictive entropy, pixels where labels agree / disagree | 0.08 / 0.32 | 0.04 / 0.29 |
| Entropy detects label disagreement (AUROC) | 0.79 | **0.92** |

- **The choice of reference moves the headline numbers more than anything
  else in this report.** Swapping one plausible reference for another
  lowers F1 from about 0.90 to about 0.72 and changes which chips count as
  failures for a quarter to a third of them — a larger effect than the
  choice of model (§10), the sensor-noise stress test (§11.4) or the
  training seed (§12.3).
- **The failure predictors are tied to the reference they were trained
  on.** Fitted on hand-label failures, the fused predictor degrades badly
  when failures are defined by the radar labels, and for the U-Net it
  becomes no better than random. Predictive entropy, which involves no
  fitting to labels, transfers better (0.32 vs. 0.46 random for the
  U-Net). A learned failure predictor inherits the biases of the labels
  that define "failure".
- **Pixel-level coverage is barely affected** (about one percentage point),
  because most sampled pixels are background on which both labellings
  agree.
- **The models' uncertainty concentrates where the reference is
  ambiguous.** Predictive entropy is four to seven times higher on pixels
  where the two labellings disagree, and it identifies those pixels well
  (AUROC 0.79 for Prithvi, 0.92 for the U-Net). Much of what the models
  report as uncertainty is genuine ambiguity in the scene — irreducible,
  aleatoric uncertainty — rather than model error. This also means some of
  the "errors" counted against the models in §10 are pixels where the
  reference itself is unreliable.

**A consensus reference, and training on one reference while testing on
another.** A third reference keeps only the pixels on which both
labellings agree; the remaining 5.5% of valid test pixels are marked
ambiguous and excluded. The label-free uncertainty signals are the same
throughout. Only the failure labels change (chip F1 < 0.6 against the given
reference). The fused failure predictor is fitted on failures defined by
one reference (training and validation chips) and evaluated against
each reference on the same test chips (46 for Prithvi, 43 for the U-Net).
Values are the fused AURC divided by the AURC of a random ranking for the
same test reference (lower is better; 1 = random). For the U-Net, the mean
over five training seeds is given in brackets.

| Trained on → tested on | Prithvi | U-Net (5-seed mean) |
|---|---|---|
| hand → hand | 0.43 | 0.38 (0.48) |
| radar → hand | 0.31 | 0.29 (0.42) |
| consensus → hand | 0.32 | 0.25 (0.47) |
| hand → radar | 0.73 | 1.05 (0.99) |
| radar → radar | 0.56 | 0.69 (0.68) |
| consensus → radar | 0.63 | 0.84 (0.87) |
| hand → consensus | 0.50 | 0.72 (0.84) |
| radar → consensus | 0.33 | 0.39 (0.51) |
| consensus → consensus | 0.35 | 0.43 (0.71) |

| | Prithvi | U-Net |
|---|---|---|
| Pooled F1, hand / radar / consensus reference | 0.91 / 0.73 / 0.94 | 0.90 / 0.72 / 0.93 |
| Share of failed test chips, hand / radar / consensus | 37% / 59% / 41% | 30% / 63% / 37% |
| Change in fused AURC from training on radar instead of hand labels, tested on hand (95% CI) | −0.057 [−0.142, +0.034] | −0.024 [−0.082, +0.025] |
| … tested on radar | −0.109 [−0.198, +0.003] | **−0.170 [−0.238, −0.084]** |
| … tested on consensus | −0.092 [−0.175, +0.006] | **−0.103 [−0.166, −0.018]** |
| Change from training on the consensus instead of hand labels, tested on hand | −0.054 [−0.133, +0.024] | −0.034 [−0.090, +0.010] |
| … tested on radar | −0.066 [−0.146, +0.019] | **−0.099 [−0.163, −0.032]** |
| … tested on consensus | **−0.082 [−0.166, −0.002]** | **−0.090 [−0.157, −0.012]** |
| U-Net seeds in which training on radar / consensus beats hand, tested on hand | | 4 / 3 of 5 |
| … tested on radar | | 5 / 3 of 5 |
| … tested on consensus | | 5 / 3 of 5 |

- **Training on the hand labels was the weakest choice in every column.**
  This holds even when the predictor is scored against hand labels. Against
  the hand labels, however, the advantage of the alternatives is small and
  every bootstrap interval includes zero. Against the radar or consensus
  reference, training on hand labels is clearly worse for the U-Net. This
  is the transfer failure of the table above. Fitting the predictor to
  either other reference recovers part of the lost skill.
- **Training on the radar labels was the most consistent choice.** It
  beat hand-label training in 14 of the 15 U-Net seed × test-reference
  comparisons. The consensus reference was less stable. For the U-Net,
  consensus training beat hand-label training in 3 of 5 seeds for each test
  reference, and its consensus → consensus ratio varies widely across seeds
  (0.71 ± 0.35).
  One possible explanation, which was not tested, is that the radar
  reference labels more chips as failures (about 60%). The logistic fusion
  then has more, and more balanced, failure examples to fit. A label set
  with more failures could matter more than a label set with fewer errors.
- **The fused predictor still rarely beats the best single signal.**
  For the U-Net, predictive entropy alone is better than every fused
  predictor in every cell. For example, against the hand labels entropy has
  an AURC of 0.062, while the best fused predictor has 0.071. Entropy also
  needs no failure labels, so it is unaffected by the reference choice. For
  Prithvi, the fused predictors trained on radar or consensus labels edge
  out the best single signal (mutual information) when scored on hand or
  consensus failures: 0.151–0.182 versus 0.166–0.189. Hand-trained fusion
  does not.
- **The consensus reference raises F1 partly by construction.** It
  excludes exactly the pixels on which the labellings disagree, and these
  are also the pixels on which the models are most uncertain (AUROC
  0.79–0.92 above). So its higher F1 (0.93–0.94) measures accuracy on
  unambiguous pixels. It does not mean the models are better than the hand
  labels suggest.

### 12.5 Does a chip's geophysical setting add information? (input-level covariates)

The original framework has a third family of uncertainty signals, absent
from §5–11 (§4.3): is the sample from an unusual *geophysical setting*,
judged from auxiliary data rather than from the image or the model? Each
chip was described by 20 covariates:

- **6 terrain descriptors** from the Copernicus 30 m digital elevation
  model (GLO-30) over the chip's footprint: mean elevation, elevation
  standard deviation, relief (5th–95th percentile range), mean slope,
  90th-percentile slope, and the share of nearly flat terrain (< 2°).
- **14 hydro-environmental attributes** of the HydroATLAS level-12 river
  basin containing the chip centre: land-surface runoff, long-term maximum
  inundation extent, lake share, groundwater-table depth, precipitation,
  air temperature, aridity, snow-cover extent, forest, cropland, pasture
  and wetland extent, and soil clay and sand content.

Each covariate is converted to a percentile rank against the training
chips — the same stand-in for the pretraining data used for the
embedding signal (§4.1, §13.2) — and the signal is how far that rank lies
from the median (0 = typical setting, 1 = beyond every training chip). The
mean over covariates summarises it. A separate **spatial-rarity** signal
measures how far a chip lies from the training locations (a density of
training-chip locations with a ~100 km smoothing scale). The fusion was
refitted with four signal sets and evaluated as in §7 and §10, for the
five training seeds of §12.3 (burn scars, flood U-Net) and the single
Prithvi model.

| Fused AURC (lower is better) | Burn scars, mean of 5 seeds | Floods: U-Net, mean of 5 seeds | Floods: Prithvi |
|---|---|---|---|
| Model-derived signals only (as §7, §10) | 0.094 | 0.148 | 0.246 |
| + covariate summary (mean rarity, spatial rarity) | **0.090** | 0.159 | 0.261 |
| + all 22 covariate signals | 0.103 | 0.167 | 0.261 |
| Covariate signals only | 0.160 | 0.338 | 0.255 |
| Random (original run) | 0.302 | 0.345 | 0.389 |
| Seeds in which adding the summary helps | 5 of 5 | 2 of 5 | — |

Flood rows use the 46 test chips valid for both models' original runs,
one more than §12.3, which also required validity in every U-Net seed;
hence 0.148 here vs. 0.143 there.

- **For burn scars, the setting predicts failure, but adds little to the
  model's own uncertainty.** The covariates alone identify failing chips
  far better than chance (0.16 vs. 0.30), led by land-surface runoff
  (0.15 by itself) and aridity: failures cluster in particular
  hydro-climatic settings. Most of that information is already carried by
  the model's own uncertainty. Adding the two-number summary lowers the
  AURC in every seed, consistently but only slightly (by 0.004 on average;
  original run 95% interval [−0.006, 0.000]).
- **Feeding all covariates individually makes the fusion worse**
  (0.103 for burn scars, 0.167 for floods). With a few hundred training
  chips, two dozen extra candidate signals let the tree fit chance
  patterns; the compact summary is the safer form.
- **For floods the covariates do not help.** Adding them leaves the U-Net
  worse in three of five seeds and Prithvi slightly worse. With 46 test
  chips, the apparent parity of covariates-only and model-derived signals
  for Prithvi (0.255 vs. 0.246) is well inside the uncertainty (95%
  interval of the difference −0.08 to +0.11).
- **Rarity on individual covariates misses a regional shift.** The
  held-out West African chips are *not* unusual on any single covariate:
  their mean rarity (0.46) is slightly below that of the training chips
  (0.49), since warm, flat lowland floodplains also occur on the training
  continents. Yet a classifier using all covariates jointly tells them
  apart from the calibration chips almost perfectly (cross-validated
  AUROC 0.99, against 0.51 and 0.66 for the model-output descriptors of
  §12.2). Spatial rarity, conversely, is maximal and identical for every
  African chip: it flags the whole region as unfamiliar but cannot rank
  chips within it. A per-covariate percentile score is designed to catch
  individual outlying samples, not a coherent new region whose every
  attribute lies within the familiar range.

**A joint-rarity score.** To test that explanation, a multivariate
signal was added: the mean distance from a chip to its 10 nearest training
chips in the joint covariate space, each covariate robustly standardised.
It needs no labels and no target-region data.

| | Burn scars | Floods (both models) |
|---|---|---|
| Ranks test chips above validation chips (AUROC; 0.5 = no separation) | 0.53 (no shift expected) | **0.68** |
| Same for the mean per-covariate rarity | 0.55 | 0.48 |
| Fused AURC with joint rarity added (without); 5-seed mean, Prithvi single model | 0.090 (0.094) | U-Net 0.148 (0.148); Prithvi 0.246 (0.246) |
| Joint rarity alone (random, original run); 5-seed mean, Prithvi single model | 0.215 (0.302) | U-Net 0.355 (0.345); Prithvi 0.351 (0.389) |

- **Joint rarity does register the regional shift**, where per-covariate
  rarity does not (0.68 vs. 0.48), and it stays near chance for burn
  scars, where test and validation chips come from the same distribution.
  It is still a weak detector compared with a classifier trained to tell
  the two regions apart (0.99). That classifier needs the target region's
  covariates, but no labels, which are usually available before any model
  is deployed there.
- **It does not predict which chips fail.** The fusion tree rarely uses it
  (it lowered the burn-scar AURC in 2 of 5 seeds, the U-Net's in none),
  and on its own it is close to random for floods. Being far from the
  training data in covariate space is a region-level warning, not a
  chip-level failure predictor.

**The covariates as shift descriptors for the missed-flood guarantee.**
§12.2 ended with the suggestion that richer descriptors might make the
re-weighted guarantee work. The re-weighting was repeated with the
covariates (rank-transformed) in place of, and in addition to, the
model-output descriptors, over the same 50 splits. A **placebo** was added
that keeps the same set of weights but assigns them to calibration chips at
random: it has the same effective sample size but no link between a chip's
weight and its resemblance to West Africa. Two costs are reported
alongside the missed-flood rate: the false-alarm rate on non-flood pixels,
and the predicted flood area relative to the true area.

| Missed-flood rate (share of splits meeting ≤ 0.20); false-alarm rate; predicted / true area | Prithvi | U-Net |
|---|---|---|
| Calibrated elsewhere, unweighted | 0.286 (4%); 2.2%; 1.12 | 0.290 (0%); 1.6%; 1.05 |
| Re-weighted on model-output descriptors (§12.2) | 0.298 (2%); 2.0%; 1.11 | 0.246 (16%); 2.1%; 1.11 |
| Re-weighted on covariates (alone or with output descriptors) | 0.147 (94%); 3.5%; 1.27 | 0.213 (34%); 2.8%; 1.19 |
| Placebo: same weights, randomly reassigned | identical to the row above | identical to the row above |
| Splits with no certifiable threshold (covariates / output descriptors) | 100% / 0% | 100% / 22% |

- **The apparent success is not re-weighting.** Because the covariates
  separate the two regions almost perfectly, the African chips receive the
  largest weight allowed and almost no calibration chip resembles them.
  The method's finite-sample correction, which reserves room for the worst
  possible outcome at the target, then exceeds the 20% budget on its own,
  so no threshold can be certified in any split. The calculation falls back
  to the most permissive threshold available (0.10). The placebo produces
  exactly the same numbers, confirming that the lower missed-flood rate
  comes from this fallback and not from emphasising the right calibration
  chips. The same fallback occurred in 22% of the U-Net splits with
  output descriptors, so part of the U-Net improvement reported in §12.2
  has the same origin.
- **Read correctly, the method behaves as it should.** It detects that
  the calibration data say nothing about the target region and declines to
  certify; the honest output is "no guarantee available here", not a
  threshold. The fallback threshold happens to meet the 20% target for
  Prithvi, but as an empirical observation, not a guarantee, and at a
  price: about 65% more false alarms (3.5% vs. 2.2%) and a flood area
  overestimated by 27%.
- **Under a genuine regional shift there is no free correction.** Either
  enough chips in the new region are labelled for calibration — §12.6
  shows that the ~23 available here are not enough — or the guarantee is
  withheld. The covariates' value here is as a **shift detector**: an
  AUROC of 0.99 is a clear warning that guarantees calibrated elsewhere
  should not be trusted in this region.

### 12.6 How many labelled chips from the new region does the guarantee need? (flood mapping)

If re-weighting cannot carry a guarantee into a new region, the remaining
option is to label some of that region's chips. Over 50 random splits, the
West African test chips were divided into a fixed evaluation half and a
pool from which n chips were treated as labelled. Two strategies were
compared: calibrating on those n chips alone (**in-region**), and on the
other continents' chips plus the n chips (**pooled**). Only chips containing
flood water inform the missed-flood guarantee — about 60% of the African
chips — so their number is given in brackets.

| Missed-flood rate (share of splits meeting ≤ 0.20; share with no certifiable threshold) | n = 0 | n = 4 (~2 with water) | n = 10 (~6) | n = 15 (~9) | n = 23 (~14) |
|---|---|---|---|---|---|
| Prithvi, pooled | 0.286 (4%; 0%) | 0.291 (6%; 0%) | 0.283 (6%; 0%) | 0.281 (6%; 0%) | 0.275 (14%; 0%) |
| Prithvi, in-region | — | 0.147 (94%; 100%) | 0.152 (92%; 96%) | 0.163 (84%; 88%) | 0.166 (82%; 80%) |
| U-Net, pooled | 0.290 (0%; 0%) | 0.275 (10%; 0%) | 0.270 (10%; 0%) | 0.272 (10%; 0%) | 0.268 (10%; 0%) |
| U-Net, in-region | — | 0.213 (34%; 100%) | 0.214 (34%; 98%) | 0.217 (32%; 90%) | 0.216 (32%; 90%) |

- **Adding a few local chips to a large foreign calibration set does
  almost nothing.** Pooled with ~36 chips from other continents, even 23
  African chips lower the missed-flood rate only from 0.29 to 0.27–0.28;
  the foreign chips dominate the threshold.
- **Calibrating on local chips alone looks successful but, for the most
  part, is not certified.** In 80–100% of splits no threshold satisfied the
  method's finite-sample condition and the calculation fell back to the most
  permissive threshold (0.10), exactly as with covariate re-weighting
  (§12.5). The low missed-flood rates are those of that fallback threshold.
- **Why: the target is at the edge of what these models can achieve in
  this region.** With n calibration chips containing water and an average
  missed-flood rate f on them, a threshold can only be certified if
  (n·f + 1)/(n + 1) ≤ 0.20, i.e. n ≥ 0.8 / (0.20 − f). Even at the most
  permissive threshold, Prithvi misses ~15% of West African flood pixels
  per chip, which requires **at least ~16 water-containing calibration
  chips** — more in practice, since f varies from chip to chip — whereas
  this test region offers about 14. The U-Net misses ~21% even at that
  threshold, so **no number of labelled chips** can certify a 20% target
  for it here; only a looser target (or a better model) can.
- **This revises the in-region results of §11.3 and §12.2**, which were
  obtained the same way: the in-region "restoration" of the guarantee for
  Prithvi (0.17, target met in 74% of splits) was largely the fallback
  threshold, not a certified one.

The practical reading: a pixel-level 20% missed-flood guarantee for a new
region needs a few dozen labelled flood-affected chips from it, or a
model that misses clearly fewer than 20% of flood pixels there. With
less, the honest output is no guarantee.

**A coarser guarantee: each chip's flooded area.** Instead of bounding the
share of missed flood pixels, a conformal interval can be placed on each
chip's total flooded area (predicted area ± a margin learned from
calibration chips' errors, at a 90% target). This needs only 9 calibration
chips of any kind, with or without water. The same 50 splits were used,
with calibration on the other continents' 37 chips, on n labelled African
chips, or on both.

| Flooded-area interval, absolute error margin: coverage on African chips (share of splits ≥ 90%); width relative to mean true area | Prithvi | U-Net |
|---|---|---|
| Calibrated on other continents | **0.95 (98%); 0.49** | **0.93 (86%); 0.57** |
| In-region, 9 labelled chips | 0.91 (74%); 1.05 | 0.91 (68%); 1.17 |
| In-region, 23 labelled chips | 0.97 (96%); 1.76 | 0.97 (94%); 1.88 |
| Pooled, other continents + 23 African chips | 0.92 (70%); 0.45 | 0.91 (62%); 0.49 |
| In-region, 5 labelled chips | not certifiable | not certifiable |

- **The area guarantee transfers where the pixel guarantee did not.**
  Calibrated entirely on other continents, the intervals contain the true
  flooded area of 93–95% of West African chips, above the 90% target.
  They are about half as wide as the average flooded area. In absolute
  terms, the models' per-chip area errors in West Africa are evidently no
  larger than on the calibration continents, even though a larger share
  of the flood pixels is missed there.
- **Local labels buy certainty, not precision.** Calibrating on 9–23
  African chips also achieves the target but gives intervals two to four
  times wider, because the margin is set by the largest errors among very
  few chips.
- **An interval proportional to the predicted area fails.** A variant
  whose margin scales with the predicted area (a log-ratio error) covered
  only 81–85% calibrated elsewhere, and became uninformative in-region:
  about a third of the chips contain no water, and their relative errors are
  unbounded.
- **Guarantees should be set at the scale at which they are needed.** For a
  regional flood estimate, the per-chip area interval is available,
  narrow and transferable. The pixel-level guarantee, which would matter
  for, e.g., deciding which streets are flooded, is not available in the
  new region from the data at hand.

### 12.7 Correcting the burn-scar probability bias

§12.1 found the burn-scar model's probabilities biased low and showed that
temperature scaling, which can only stretch or compress the probabilities,
cannot correct this. Three alternatives were fitted on the validation
split only and evaluated on the test split:

- **Platt scaling**: a straight-line correction of the log-odds — it can
  both shift and stretch the probabilities.
- **Isotonic regression**: any monotone remapping of the probabilities.
- **Area-matching threshold**: the probabilities are left unchanged, but
  the decision threshold is set where the predicted burned area on the
  validation chips equals the true area (0.27 instead of 0.5).

Two area estimates are compared: counting pixels above the threshold, and
summing the probabilities (the *expected* burned area, which is unbiased
when the probabilities are calibrated). For area totals, the 50 random
halves of §12.2 were reused, with a 90% district block-bootstrap interval
on each half's total.

| Burn scars, test split | Uncalibrated | Platt | Isotonic | Area-matching threshold |
|---|---|---|---|---|
| Calibration error, uncertain pixels (all pixels) | 0.108 (0.025) | 0.029 (0.006) | **0.012 (0.005)** | — |
| Pooled F1 | 0.761 | 0.814 | 0.814 | **0.820** |
| Mean per-chip F1 | 0.650 | 0.732 | 0.732 | **0.744** |
| Mapped area / true area (pixels above threshold) | 0.69 | 0.88 | 0.88 | **1.01** |
| Expected area / true area (sum of probabilities) | 0.88 | **1.02** | **1.02** | — |
| Area-total interval contains the truth (thresholded) | 12% | 100% | 100% | 100% |

- **The bias is a shift, and a shift-capable correction removes it.** The
  fitted Platt correction raises the log-odds by 0.90 and stretches them
  by a factor of 1.35; temperature scaling has no shift term, which is why
  it failed in §12.1. Isotonic regression goes further, cutting the
  calibration error on uncertain pixels by a factor of nine.
- **Better probabilities make better maps.** F1 rises from 0.76 to 0.81
  and the mapped area from 69% to 88% of the true area, with no
  retraining. Summing the recalibrated probabilities estimates the total
  burned area to within 2–3%.
- **The simplest fix is best for mapping.** Lowering the decision
  threshold to 0.27 (chosen on validation data) gives the highest F1
  (0.82) and maps 101% of the true area. For the area totals of §11.2,
  either this threshold or the recalibrated expected area removes the
  under-prediction. (The block-bootstrap interval is wide enough to
  contain totals biased by ~11%, so its containment rate is a weak test;
  the area ratios are the informative comparison.)
- **The failure labels shift too.** With mean per-chip F1 rising from
  0.65 to 0.73, fewer chips fall below the failure threshold of 0.6; the
  failure-prediction results of §7 and §12.3 describe the uncorrected
  model and are recomputed for the corrected one below.
- **For the flood models, the same corrections do not transfer.** Fitted
  on chips from other continents, they leave Prithvi's already good
  calibration unchanged or worse (uncertain-pixel error 0.014 → 0.044 with
  Platt, 0.013 with isotonic) and worsen the U-Net's (0.051 → 0.087–0.098),
  with F1 unchanged; the area-matching thresholds come out at 0.48–0.50.
  As with temperature scaling (§12.1), post-hoc recalibration needs
  calibration data from the same distribution as the target.

**Failure prediction for the corrected burn-scar model.** The evaluation of
§7 and §12.3 was repeated for each corrected version, for all five training
seeds: each run's correction is fitted on its own validation pixels and
applied to every ensemble member's probabilities. Per-chip F1 and failure
labels, the uncertainty signals and the fusion are then all recomputed. For
the threshold version, the uncertainty signals use the same threshold to
define the region of interest. Because the share of failing chips differs
between versions, each is compared with its own random baseline.

| Burn scars, mean over 5 seeds | Uncalibrated | Platt | Isotonic | Area-matching threshold |
|---|---|---|---|---|
| Mean per-chip F1 (test) | 0.67 | 0.71 | 0.71 | **0.73** |
| Share of failing chips | 26% | 20% | 20% | **18%** |
| Fused AURC (random) | 0.094 (0.259) | 0.076 (0.197) | **0.059** (0.197) | 0.071 (0.182) |
| Fused AURC as a share of random | 0.37 | 0.37 | **0.30** | 0.39 |
| Risk@0.5 | 0.055 | 0.056 | **0.029** | 0.047 |
| Seeds in which fused beats the best single signal | 5 of 5 | 5 of 5 | 5 of 5 | 3 of 5 |
| Original run: fused − best single, 95% CI | **−0.118 [−0.184, −0.042]** | −0.007 [−0.062, 0.041] | −0.030 [−0.092, 0.025] | 0.000 [−0.010, 0.009] |
| Original run: fused − random, 95% CI | **−0.197 [−0.232, −0.161]** | **−0.120 [−0.156, −0.088]** | **−0.128 [−0.165, −0.094]** | **−0.100 [−0.128, −0.072]** |

- **The corrected model fails less, and its failures are predicted at
  least as well.** With isotonic recalibration a fifth fewer chips fail,
  and the fused score's AURC falls to 30% of the random value (from 37%).
  Among the half of chips it judges most reliable, about 3% fail (Risk@0.5
  0.029, against 0.055 before). Fused-versus-random remains clearly
  significant in every version.
- **But fusion's advantage over the best single signal largely
  disappears.** Recalibration makes predictive entropy itself a far better
  failure signal: on the original run its AURC drops from 0.21 to 0.08–0.09.
  Fusion still edges it out in every seed for Platt and isotonic, but by
  little, and the bootstrap intervals include zero; with the threshold
  correction the two are tied. Part of what fusion contributed for the
  uncorrected model was compensating for poorly calibrated probabilities.
- **This qualifies the strongest claim of §12.3** ("for burn scars, fusion
  is reliably better than any single signal"). It holds for the model as
  trained; for a well-calibrated model, a single, label-free signal —
  predictive entropy in the predicted burned area — does nearly as well.
- **Calibration alone does not make entropy sufficient, though.** Prithvi
  is already well calibrated (§12.1), yet its predictive entropy is no
  better than random at identifying failing flood chips (AURC 0.40 against
  0.39 random on the 46 common test chips), while the disagreement between
  its test-time-augmented predictions and
  embedding distance do much better (0.25–0.26, fused 0.25). Which single
  signal suffices depends on the model and task; fusion's value is in not
  having to know in advance.

## 13. Deviations from the Original Study

This reproduction differs from the original SHRUG-FM study in several
ways, grouped below by what they affect. None of these were accidental —
each is a deliberate scoping choice made to get a working first
reproduction with accessible data and compute — but together they mean
**absolute numbers here should not be compared directly to the paper's
published results.**

### 13.1 Completeness of the uncertainty signal

- **Only two of the three signal families are included.** The
  input-level covariate signal (geophysical percentile ranks against the
  pretraining distribution) is entirely absent (§4.3). The fused result
  here likely understates what the full three-signal method would
  achieve. *Update (§12.5): added afterwards with 20 of the paper's 21
  covariates; it improved the burn-scar fusion only slightly and the flood
  fusion not at all, so this omission does not explain the gap to the
  paper's numbers.*
- **No threshold sweep.** The original method evaluates the
  predictive-uncertainty signal at several region-of-interest thresholds
  (from 0.5 down to 0.05) and can use several as separate features. Only
  a single fixed threshold (0.5) was used here, reducing the amount of
  information available to the fusion step.
- **Fewer candidate signals overall.** With only 4 total candidate
  features (vs. potentially dozens once the covariate signal's multiple
  sub-components are included), the correlation-filtering and
  feature-selection step preceding fusion had much less material to work
  with than in the original study.

### 13.2 Reference data for the embedding-familiarity signal

- **Reference set scale.** The original method judges how "familiar" an
  embedding is by comparing it to the model's full pretraining
  distribution (on the order of a million images). Here, for practical
  reasons, the reference set is just this task's own 485 training chips —
  three to four orders of magnitude smaller and far less diverse. This is
  the most likely explanation for the embedding-familiarity signals
  underperforming random guessing in §8: with so few reference points,
  "distance to the reference set" mostly reflects within-task variation
  rather than genuine unfamiliarity relative to pretraining.
- **Reduced cluster granularity**, as a direct consequence: 24 clusters
  were used instead of the original study's 64, since 64 clusters would
  leave an average of only ~8 reference points per cluster (too few for
  the statistic to be meaningful).

### 13.3 Model and training protocol

- **Simplified decoder.** A smaller, custom segmentation head was used in
  place of the original study's purpose-built decoder architecture.
- **Ensemble size not matched to the paper** (the paper does not disclose
  an exact member count); a conventional default of 5 members was used.
- **Training regime not matched to the paper** — epochs, learning rate,
  and any data augmentation were chosen independently, since the original
  study's full training configuration isn't published.
- **Five training seeds instead of thirty.** The original study repeats the
  entire training-and-evaluation pipeline across 30 independent random
  seeds (e.g. its headline Risk@0.5 = 0.090 ± 0.038). §7–11 report the
  first run; §12.3 repeats training with four more seeds per ensemble and
  adds bootstrap confidence intervals. Five seeds give a usable but rough
  estimate of the spread, and the seed replicates hold the data split
  fixed, so variation from re-drawing the split is not included.

### 13.4 Dataset and evaluation scope

- **Independently drawn data split.** The public release of this dataset
  does not preserve the original paper's exact train/validation/test
  assignment, so a new one was drawn (§2.2). Even signals computed
  identically to the paper would not be evaluated on the same held-out
  chips.
- **Two of three tasks.** The original study evaluates burn scars, flood
  mapping, and landslide detection. Burn scars (§2–9) and flood mapping
  (§10) are covered; landslides are not. The flood mapping dataset also
  differs from the original study's (Sen1Floods11 rather than
  WorldFloods), so §10 is not a reproduction of the paper's flood result.
- **Model-agnosticism tested on two flood-mapping models** (§10), but the
  burn scar results (§7–9) rest on a single backbone (SSL4EO-S12 ViT-S/16).

### 13.5 Input preprocessing

- **Partial spectral coverage.** This dataset provides 6 of the 13
  spectral bands the pretrained backbone expects; the missing 7 were
  filled with zeros rather than any informed estimate.
- **Reduced spatial resolution.** Chips were downsampled from their
  native 512x512 to the backbone's required 224x224 input size.

### 13.6 Implementation provenance

The uncertainty-signal, fusion, and evaluation-metric computations in
this reproduction were implemented directly from the equations given in
the paper, because the authors' own code for these specific components
(as opposed to data loading and model training scaffolding) is not
publicly released. The implementation has therefore not been
cross-checked against an official reference implementation.

### 13.7 Conformal prediction design choices (§9)

- **Region definition is a coarse geographic quadrant split** (north/south
  x east/west of the median chip location), not a meaningful
  administrative or climatic boundary. It's a self-contained
  simplification for testing the *concept* of region-aware calibration,
  not an attempt to identify which real-world regions are under-served.
- **Coverage was checked on a random subsample of pixels per chip** (50
  per chip), not every pixel, to keep this check's computational cost
  modest. Reported coverage figures are therefore estimates, not an exact
  enumeration over every pixel.
- **Single calibration/evaluation split.** The §9 results reflect one
  random 50/50 split of the test set, not an average over repeated
  splits. Whether the 0.177-vs-0.113 disparity gap between split and
  Mondrian conformal is a stable effect or partly an artifact of this
  particular split has not been established.
- **The 90% coverage and 20% false-negative-rate targets are illustrative
  choices**, not figures drawn from a published SHRUG-FM conformal
  experiment — unlike the AURC/Risk@k comparison in §7, there is no
  equivalent published number to sanity-check §9's results against.

### 13.8 Model-agnostic check design choices (§10)

- **Test-time augmentation instead of an ensemble for Prithvi.** The
  Prithvi checkpoint is a single, already fine-tuned model, so the
  ensemble-disagreement signals come from five geometric views of one
  model rather than five independently trained models. This is a
  different — and, per §10.4, apparently weaker — source of uncertainty
  than the deep ensembles the original method uses. The Prithvi-vs-U-Net
  comparison therefore partly compares *uncertainty sources*, not only
  *models*.
- **Possible train/test overlap for Prithvi.** The Prithvi checkpoint was
  fine-tuned by its authors on Sen1Floods11, using their own data split.
  Some of the West African chips used here as the held-out test set may
  have been part of its training data. Its test results are therefore not
  a clean out-of-distribution measurement, unlike the U-Net's, whose
  training never saw any West African chip. (That Prithvi nonetheless
  fails slightly *more* often than the U-Net on these chips makes this
  less likely to flatter it, but the concern stands.)
- **Per-chip F1 understates segmentation quality.** A mean per-chip F1
  of ~0.6 looked low for a model fine-tuned on this dataset; a dedicated
  check showed it is a property of the metric, not the models. Pooled
  over all pixels, both models score F1 ≈ 0.90 (§10.2), and the per-chip
  average is dragged down by near-empty chips. The same check confirmed
  that Prithvi performs as expected on chips it was likely trained on
  (pooled F1 0.85 on our validation set), ruling out a mismatch between
  our input preparation and its training setup, and that supplying chip
  locations to it makes no difference.
- **The failure definition depends on water content.** Because failure is
  per chip (F1 < 0.6, as in the original study), and the test region is
  56% near-empty chips, many "failures" are chips with little water
  (§10.4). Risk scores partly learn to recognise such chips.
- **Small test set.** 46 chips, from a single held-out region. AURC
  differences of a few hundredths between signals (e.g. Prithvi's fused
  0.246 vs. 0.255 for its best single signal) are within what sampling
  noise alone could produce. The large differences — U-Net vs. Prithvi
  fused (0.120 vs. 0.246), and signals vs. random — looked robust, but
  §12.3 shows the U-Net vs. Prithvi gap is within the U-Net's
  seed-to-seed variation; only signals vs. random survives.
- **The held-out region is West Africa, not all of Africa.** Regions were
  assigned with simple latitude/longitude bounding boxes rather than
  country boundaries, and an overlap between the "Asia" and "Africa" boxes
  placed Somalia (East Africa) with Asia, so its chips were used for
  training. The test set is therefore Ghana and Nigeria only. West Africa
  was still genuinely unseen, so this remains a valid regional hold-out,
  but it is a smaller and more homogeneous one than intended. The
  assignment has since been corrected for future runs.
- **Single held-out region.** Results reflect one choice of held-out region
  (West Africa); other regions were not tried. Training-seed variation for
  the U-Net is quantified in §12.3.

### 13.9 Extension design choices (§11)

- **Localized conformal neighbourhood size was not tuned** (§11.1). The
  automatic choice produced very broad neighbourhoods; a different choice
  could narrow or widen the gap to Mondrian conformal.
- **"Districts" are grid cells, not administrative units** (§11.2), and
  they contain different numbers of chips. The per-district conformal
  guarantee assumes districts are interchangeable, which this only
  approximately satisfies.
- **The geographic-shift test has very little calibration data** (§11.3):
  37 chips from other continents and 35 West African chips, evaluated on
  36. Coverage was checked on a sample of pixels per chip, dominated by
  easy background pixels; coverage on flood pixels alone — the harder and
  more relevant case — was not checked separately.
- **Single calibration/evaluation split** for every conformal result in
  §11, as in §9; repeated over 50 random and 50 spatially blocked splits in
  §12.2.
- **Only one kind of sensor degradation was simulated** (§11.4): random
  noise, independent between pixels and bands, of the same size in every
  band. Real degradations that are more likely to matter in practice —
  band-wise calibration error, spatially correlated noise, haze or thin
  cloud — were not modelled. Each noise level in the accuracy sweep uses a
  single noise draw; the sensitivity signal averages five.
- **The flood noise analysis uses 45 chips, not the 46 of §10.** Chips are
  scored only if their F1 is defined for both models at every noise level;
  one chip contains neither true nor predicted water at some level and
  drops out.

### 13.10 Robustness analysis design choices (§12)

- **Calibration was assessed for the event probability only**, in ten
  equal-width bins over all valid test pixels; temperature scaling used a
  single factor fitted on (a 2-million-pixel sample of) the validation
  split, by grid search.
- **Spatial blocks are grid cells** (2° for burn scars, 0.5° for floods),
  not physically meaningful units. Blocks are assigned whole, in random
  order, until calibration holds about half of the chips.
- **The re-weighting classifier sees only four label-free descriptors** of
  each chip, computed from the model's own outputs; richer descriptors
  were not tried. Weights were clipped to [1/20, 20], and a single
  threshold per target region uses the average target weight, so the
  guarantee holds on average over target chips rather than for each.
- **Seed replicates change only training randomness**; the data split,
  hyper-parameters and (for floods) the held-out region are those of the
  original run. Bootstrap intervals are computed for the original run only.
- **The alternative reference labels are themselves imperfect** (§12.4)
  and come from a different sensor, possibly days apart; their
  disagreement with the hand labels bounds reference uncertainty from
  below rather than measuring hand-label error.
- **Covariates (§12.5).** 20 of the paper's 21 covariates: the original
  study's exact list was not available, so a comparable set was chosen;
  population density was not found under the expected name in the
  HydroATLAS release used and was dropped. Terrain is summarised over the
  chip footprint from the 1-arcsecond DEM; basin attributes are those of the
  level-12 basin containing the chip centre (the nearest basin for a few
  coastal chips whose centre lies offshore). Covariate ranks are taken
  against this task's training chips, not the pretraining data (§13.2),
  and turned into a two-sided rarity score; the spatial-rarity smoothing
  scale (1°) was not tuned. For re-weighting, covariates were
  rank-transformed over calibration and target chips together. When no
  threshold can be certified, the most permissive threshold on the grid is
  used and the event is counted (§12.5).
- **The threshold grid for conformal risk control stops at 0.10** (17
  values from 0.9 down to 0.1). The textbook fallback when no threshold
  can be certified is to flag every pixel as flooded, which trivially
  guarantees no missed floods but is useless; stopping at 0.10 instead
  makes the fallback an uncertified but usable threshold. §12.5–12.6 report
  how often it was reached; results in §11.3 and §12.2 were computed the
  same way.
- **Labelled-target experiment (§12.6)**: the labelled chips are drawn at
  random from the region, not chosen by an annotator; a deliberate choice
  (e.g. of chips certain to contain water) would need fewer labels.
- **Recalibration (§12.7)** was fitted on up to 2 million randomly sampled
  validation pixels; the area-matching threshold was searched in steps of
  0.01. All three corrections are global (one mapping for all chips).
- **Flooded-area intervals (§12.6)** use the ensemble-mean prediction at
  threshold 0.5 and the hand labels. The margin is the conformal quantile
  of the absolute per-chip area error. Below 9 calibration chips the
  textbook 90% interval is unbounded, and such cases are reported as not
  certifiable rather than clamped to the largest observed error. The
  intervals are per chip; regional totals were not tested.
- **Consensus reference (§12.4)**: pixels on which the hand and radar
  labels disagree are excluded, not given an intermediate value. A chip's
  failure status is therefore judged on its unambiguous pixels only. Each
  cell of the transfer table is scored on the test chips whose F1 is
  defined under all three references. The bootstrap resamples these chips
  (2,000 resamples), with both predictors scored on the same resample.

### Net effect

Taken together, these deviations mean the **internal comparisons in this
experiment — fused score vs. each individual signal vs. random (§8, §10),
split vs. Mondrian vs. localized vs. conformal-fusion calibration (§9,
§11.1), and calibrated-elsewhere vs. calibrated-in-region (§11.3) — are
methodologically sound and directly meaningful**, since every row in a
given comparison was computed under the exact same conditions. §12 tests
how far they hold up: fused-versus-random holds everywhere, fused-versus-best-single
holds for burn scars as trained (but not clearly once its probabilities are
recalibrated, §12.7), the cross-model gap in §10 does not survive
training-seed variation, several single-split conformal figures were
revised (including the in-region flood guarantee, which with the few
labelled chips available could mostly not be certified, §12.6), and adding
the missing covariate signal (§12.5) changed the fused results only
marginally. **Comparing
the absolute numbers to the original paper's published results is not
meaningful** — the two experiments differ in signal completeness,
reference-set scale, training protocol, data split, and evaluation scope.

## 14. Suggested Next Steps

In rough order of priority, given what §12 established:

- **Missed-flood guarantees in a new region.** Re-weighting cannot carry
  them across the shift (§12.2, §12.5), and the ~14 flood-containing
  labelled chips available here are too few to certify a 20% target
  (§12.6). A coarser guarantee does work: per-chip flooded-area intervals
  calibrated on other continents hold in West Africa (§12.6). Next: test
  area intervals for aggregated units (districts, river basins). Label more
  flood chips in the target region, chosen deliberately rather than at
  random, if pixel-level guarantees are needed. In deployment, report "no
  pixel-level guarantee" explicitly when the region-level shift detector
  (§12.5) fires.
- **Adopt the burn-scar recalibration** (§12.7): isotonic recalibration
  gives the best-calibrated probabilities and the best failure prediction,
  the 0.27 threshold the best map. Whether fusion earns its complexity over
  predictive entropy has no single answer. Once the burn model is
  recalibrated, entropy alone is nearly as good (§12.7). For the U-Net,
  entropy beats every fused predictor (§12.4). For the well-calibrated
  Prithvi, entropy is useless and other signals are needed (§12.7). A
  practical rule: keep fusion, but always report the best single
  label-free signal next to it.
- **Use the covariates where they helped**: the two-number summary in the
  burn-scar fusion, and covariate-based region-level shift detection
  (§12.5). Per-covariate and joint rarity are not chip-level failure
  predictors here.
- **Treat the reference labels as uncertain** (§12.4). Done for floods: a
  consensus reference was added, and predictors were trained and tested
  across all three references. Hand-label training was never the best
  choice. Still open: why radar-label training transfers best (failure
  count versus label quality could be separated by subsampling failures),
  and whether a soft reference that weights ambiguous pixels does better
  than excluding them.
- **More seeds and more held-out regions.** Five seeds settle the burn-scar
  conclusions but not the flood ones (§12.3); more seeds, and holding out
  other regions in turn (including all of Africa, now that the region
  assignment is corrected), would show which flood findings generalise.
- **Separate the uncertainty source from the model in §10**: train a small
  ensemble on the frozen Prithvi encoder and compare TTA with ensembling
  on the U-Net, now that the apparent gap between the two models has
  turned out to be within seed variation.
- **Broaden the embedding-familiarity reference set** (§13.2).
- **Region definitions with meaning**: administrative or climatic regions
  instead of quadrants and grid cells (§9, §12.2).
- **A failure definition less sensitive to near-empty chips** (§10.4),
  alongside the original per-chip one.
- **Realistic input degradations** — band-wise calibration error,
  spatially correlated noise, haze and thin cloud — and why Prithvi loses
  water under noise while the U-Net does not (§11.4).
- **Landslide detection**, the one task from the original study not yet
  covered.
