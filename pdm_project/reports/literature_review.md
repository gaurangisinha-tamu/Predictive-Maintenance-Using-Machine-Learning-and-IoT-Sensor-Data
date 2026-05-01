# Literature Review: Predictive Maintenance with Machine Learning and IoT Sensor Data

**Author:** Gaurangi Sinha  
**Course:** Directed Studies — Texas A&M University  
**Advisor:** Prof. Duncan M. Walker  
**Phase:** I (Weeks 1–4)

## 1. Maintenance regimes: from reactive to predictive

Maintenance strategies for industrial assets fall on a spectrum:

1. **Reactive (run-to-failure):** parts are replaced only after they break.  
   Simple to operate, but production losses, secondary damage, and safety
   risk are typically large.
2. **Preventive (time-based):** servicing is scheduled at fixed intervals.
   Reduces unplanned downtime but wastes useful life and incurs unnecessary
   labor when components are still healthy.
3. **Condition-based maintenance (CBM):** sensors trigger maintenance once a
   threshold (vibration RMS, temperature, lubricant viscosity, etc.) is
   crossed. CBM is reactive at the level of *condition* rather than
   *failure*.
4. **Predictive maintenance (PdM):** statistical and machine-learning models
   forecast the *remaining useful life* (RUL) or the *probability of
   failure within a horizon* and schedule maintenance accordingly.

Industry studies consistently report 25–45% downtime reduction and 20–30%
maintenance-cost reduction when moving from preventive to predictive
strategies, especially in heavy industry, energy, and aerospace
[McKinsey 2017; Deloitte 2017; PwC 2020]. The economic value of PdM grows
with the cost asymmetry between false alarms (FA) and missed failures (MF):
an unplanned aircraft engine shutdown is orders of magnitude more expensive
than an unnecessary inspection.

## 2. Why IoT sensor data unlocked PdM

Three trends converged in the last decade:

* **Cheap multi-modal sensing** — MEMS accelerometers, thermocouples,
  current-clamp meters, ultrasonic transducers, and acoustic emission
  sensors now retail for a few dollars per channel.
* **Edge connectivity** — protocols such as MQTT, OPC-UA over TSN, LoRaWAN,
  and 5G mMTC enable mass data egress from previously isolated equipment.
* **Cloud and on-prem analytics platforms** — time-series databases
  (InfluxDB, TimescaleDB), feature stores, and ML platforms make it
  economical to retain and process petabyte-scale telemetry.

Modern PdM pipelines therefore typically contain six layers: (1) sensing,
(2) edge pre-processing, (3) ingestion, (4) storage, (5) modelling, and
(6) decisioning/alerting. The work in this directed study targets layers
5 and 6.

## 3. Problem formulations

The PdM literature uses two dominant formulations:

### 3.1 Remaining Useful Life (RUL) regression

Given a multivariate time series \(\{x_t\}_{t \le T}\) of sensor readings,
predict the number of cycles (or wall-clock time) the asset will continue
to operate before failure.  The standard benchmark is NASA's C-MAPSS
dataset [Saxena et al., 2008], which contains turbofan engines run to
failure under various operating conditions and fault modes. Heimes (2008)
introduced the *piece-wise linear RUL target* — capping RUL at a constant
\(R_{\max}\) (typically 125–130 cycles) — which matches the empirical
observation that early-life RUL is essentially uninformative.

### 3.2 Failure-within-horizon classification

Predict whether the asset will fail within the next \(N\) cycles. Useful
when only a maintenance window decision is needed (e.g. "schedule the
asset for service this week or next?"). Equivalent to thresholding RUL.

### 3.3 Anomaly detection

Unsupervised baseline: model the distribution of healthy operation and
flag deviations. Suitable when labelled failures are scarce
(autoencoders, one-class SVMs, isolation forests, GAN-based detectors).

## 4. Datasets

| Dataset | Domain | Modalities | Notes |
|---|---|---|---|
| NASA **C-MAPSS** (Turbofan Engine) | Aero engines (simulated) | 21 sensors, 3 op-settings, 4 sub-datasets (FD001–FD004) | De-facto RUL benchmark |
| **N-CMAPSS** (Saxena et al., 2021) | Turbofan, real-flight envelopes | Higher fidelity, 9 sub-datasets | Newer extension |
| **PRONOSTIA / FEMTO** | Bearings | Vibration + temperature | Run-to-failure, popular for bearing-PdM |
| **CWRU bearing** | Bearings | Vibration | Mostly diagnosis, not RUL |
| **PHM 2010 milling** | CNC milling | Force, vibration, AE | Tool wear |
| **PHM 2008 challenge** | Turbofan | Same as C-MAPSS | Asymmetric scoring |
| **UCI SECOM / steel** | Wafer fab / metallurgy | Process tags | Imbalanced, classification |
| **Microsoft Azure PdM** | Synthetic factory floor | Telemetry + errors + maintenance | Tutorials |

The C-MAPSS dataset was selected for this study because it is widely used,
small enough to iterate quickly, contains both single- and multi-condition
sub-datasets, and supplies ground-truth RUL — enabling fair regression and
classification benchmarking.

## 5. Modelling families

### 5.1 Classical ML

* **Logistic regression** — strong baseline for failure-within-horizon
  classification once features are scaled.  Interpretable, deployable
  on edge devices.
* **Random forests / gradient-boosted trees (XGBoost, LightGBM)** — handle
  non-linear interactions in tabular sensor summaries; widely deployed in
  production PdM systems for their robustness and explainability.
* **Support vector regression** — competitive on small datasets but
  scales poorly past \(\sim10^5\) examples.
* **Hidden Markov models, Kalman filters, particle filters** — classical
  prognostics with explicit state.

### 5.2 Deep learning

* **1D Convolutional Neural Networks (1D-CNNs)** — slide convolutional
  kernels along time. Effective at extracting local degradation patterns;
  computationally light. Babu et al. (2016) reported strong results on
  C-MAPSS using stacked 1D-CNNs.
* **Recurrent networks (LSTM, GRU)** — explicitly model temporal state.
  Zheng et al. (2017) showed LSTMs outperform CNNs on multi-condition
  C-MAPSS subsets (FD002, FD004). Bidirectionality helps when offline
  inference is permitted.
* **Hybrid CNN+LSTM / TCN** — Li et al. (2018), Zhang et al. (2019).
* **Attention and Transformers** — recent works (Mo et al., 2021;
  Falcon et al., 2022) apply self-attention to capture long-range
  dependencies in sensor traces, frequently surpassing LSTM on harder
  subsets at the cost of higher compute.
* **Graph Neural Networks** — when sensor topology is known (e.g.
  manifolds of sensors per stage), GNNs can model inter-sensor dependence.
* **Physics-informed and hybrid models** — incorporate degradation
  physics (Paris–Erdogan crack growth, Arrhenius thermal degradation) to
  improve generalisation under distribution shift.

### 5.3 Uncertainty quantification

Production PdM increasingly demands not just a point RUL estimate but a
*confidence interval*. Approaches include MC-Dropout, deep ensembles,
quantile regression, and conformal prediction (Vovk et al.). UQ is critical
for setting alert thresholds in a cost-sensitive way.

## 6. Evaluation

Common metrics:

* **Regression:** MAE, RMSE, mean-absolute-percentage-error (MAPE), R².
* **NASA scoring function** (Saxena et al., 2008): asymmetric
  exponential penalty that punishes late predictions more than early
  ones. Encodes the operational reality that an over-optimistic forecast
  causes a missed failure, whereas an over-cautious one only triggers a
  premature inspection.
* **Classification:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC.
* **Operational metrics:** *mean lead time* of true alerts, *false alarm
  rate*, *cost-weighted regret*. These align with maintenance KPIs and
  are increasingly recommended over pure model-fit metrics.

This study reports MAE, RMSE, R², NASA score for regression, full
precision/recall/F1/ROC-AUC for classification, and a
threshold-vs-lead-time trade-off curve to make the alerting behaviour
explicit.

## 7. State-of-the-art on C-MAPSS

Representative published RMSE on the test set (Heimes-style RUL cap = 125):

| Author | Year | Method | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---:|---:|---:|---:|
| Heimes | 2008 | RNN | 16.1 | — | — | — |
| Babu et al. | 2016 | 1D-CNN | 18.4 | 30.3 | 19.8 | 29.2 |
| Zheng et al. | 2017 | LSTM | 16.1 | 24.5 | 16.2 | 28.2 |
| Li et al. | 2018 | Deep CNN | 12.6 | 22.4 | 12.1 | 23.3 |
| Mo et al. | 2021 | Transformer | 11.3 | 17.4 | 11.5 | 20.0 |
| Falcon et al. | 2022 | Attention TCN | 10.4 | 16.5 | 10.7 | 18.7 |

These are *test-set* RMSEs; results vary with windowing, RUL cap, and
random seed. They serve as a reference target for the models trained
in this directed study.

## 8. Production deployment patterns

Beyond accuracy, the literature highlights several deployment challenges:

* **Concept drift.** Wear-rates, ambient conditions and operator
  behaviour shift over time; PdM models must support periodic retraining
  and have monitoring for drift (Saxena & Goebel, 2008).
* **Edge–cloud split.** Lightweight feature extractors and
  classification heads run at the edge for low-latency alerts; heavier
  RUL regressors run centrally, feeding maintenance-management systems
  (CMMS).
* **Maintenance-management integration.** The model's output must be
  translated into a work order with priority, parts list, and crew
  assignment. This is where maintenance economics (CMRO, EAM) enters.
* **Explainability.** Maintenance crews require rationale for an alert.
  SHAP, attention visualisation, and prototype explanations are all in
  active research and practitioner use.

## 9. Gaps and motivation for this study

Despite a rich academic literature, three pragmatic gaps remain:

1. Many published PdM results are reported only on *single-condition*
   subsets (FD001), which understates the difficulty of fleet-wide
   deployment with multiple operating regimes.
2. Comparisons frequently change preprocessing between papers,
   confounding model attribution.
3. The lead-time/precision trade-off — central to operational use — is
   under-reported.

The directed study therefore (a) implements baselines and deep models
under a *common preprocessing* pipeline, (b) reports them on all four
C-MAPSS subsets, and (c) accompanies accuracy metrics with an explicit
alert lead-time analysis and a streaming inference prototype.

## 10. References (selected)

* Saxena, A., Goebel, K., Simon, D., Eklund, N. (2008). *Damage
  Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.*
  PHM 2008.
* Heimes, F. O. (2008). *Recurrent Neural Networks for Remaining Useful
  Life Estimation.* PHM 2008.
* Babu, G. S., Zhao, P., Li, X.-L. (2016). *Deep Convolutional Neural
  Network Based Regression Approach for Estimation of Remaining Useful
  Life.* DASFAA.
* Zheng, S., Ristovski, K., Farahat, A., Gupta, C. (2017). *Long
  Short-Term Memory Network for Remaining Useful Life Estimation.* ICPHM.
* Li, X., Ding, Q., Sun, J.-Q. (2018). *Remaining Useful Life Estimation
  in Prognostics Using Deep Convolution Neural Networks.* Reliability
  Engineering & System Safety.
* Mo, Y. et al. (2021). *Remaining Useful Life Estimation via
  Transformer Encoder Enhanced by a Gated Convolutional Unit.* Journal of
  Intelligent Manufacturing.
* Falcon, A., Lanz, O., Serra, G. (2022). *Attention-Based Temporal
  Convolutional Networks for Remaining Useful Life Prediction.*
* McKinsey & Company (2017). *Smartening up with Artificial
  Intelligence.*
* Deloitte (2017). *Predictive Maintenance: Taking Pro-active Measures
  Based on Advanced Data Analytics to Predict and Avoid Machine Failure.*
* Vovk, V., Gammerman, A., Shafer, G. (2005). *Algorithmic Learning in a
  Random World.* (Conformal Prediction.)
