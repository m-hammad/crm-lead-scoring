# Decisions

Each entry gives the date, the decision, why, and the alternatives considered. Settings (thresholds,
margins) are quoted directly; results are never quoted here without the report file they come from.
Entries marked **(deviation)** differ from the plan; the reason is given in the entry.

## Phase 1: data, model, API and CRM

### 2026-12-16 · Leakage audit: nine columns are never used

- **Decision:** `Tags`, `Lead Quality`, `Lead Profile`, the four `Asymmetrique` columns, `Last
  Activity` and `Last Notable Activity` are excluded from the features.
- **Why:** they are filled in by the sales team or the company while a lead is worked, or recorded
  when the data was exported, so they don't exist when a new lead is scored:

  | Column | Why it is excluded |
  |---|---|
  | Tags | Status written by the sales team ("Will revert after reading the email", "Closed by…"). Only exists after contact. |
  | Lead Quality | The assigned employee's judgement, made while working the lead. |
  | Lead Profile | Profile level assigned by the company; when is unknown, likely after qualification. |
  | Asymmetrique Activity/Profile Index and Score | Indexes and scores assigned by the company; when is unknown. |
  | Last Activity | Latest activity at export time, including sales actions such as "Had a Phone Conversation". |
  | Last Notable Activity | Same problem as Last Activity. |

  Two checks back up the reading of the column descriptions: each column's ROC-AUC on its own
  (training data only; a value of 0.85 or more is flagged for review even for columns not on the
  list), and the same model trained with and without the excluded columns. Both are in
  `reports/phase1/leakage_audit.md`; the "with the leaky columns" AUC is also in
  `reports/phase1/metrics.json` (`leakage_impact`).
- **Alternatives:** keep them (much better offline numbers, useless at scoring time); drop only
  `Tags`, the most obvious one (the activity columns still contain sales actions).
- **Kept on purpose:** the website columns (visits, time, page views) come from web analytics and
  exist before contact. In this dataset they were measured at export time, so they may be a little
  higher than at a lead's first scoring; rescoring keeps them current. Noted as a limitation in the
  README.

### 2026-12-16 · Split by a hash of the lead ID, not a stratified random split (deviation)

- **Decision:** each lead goes to train, validation or test (60/20/20) based on a hash of its ID
  (`leadscore/data/split.py`), instead of `train_test_split(..., stratify=y, random_state=42)`.
- **Why:** a lead's split never changes, even when new leads arrive or a tenant is retrained. That
  matters from Phase 2 on: tenant models, the global model and every challenger in the promotion
  gate are compared on the same held-out leads, and a test lead can never become a training lead
  in a later retrain. With about 9,000 leads, the conversion rates of the three splits end up close
  to each other, as stratification would make them.
- **Alternatives:** a stratified random split with a fixed seed (reproducible for one fixed file,
  but every lead's split changes as soon as rows are added); a time-based split (better for real
  deployments, but the dataset has no dates).

### 2026-12-16 · The model is chosen by capture@20%

- **Decision:** logistic regression and LightGBM are both trained; the one with the higher
  capture@20% on the validation set wins (the share of all conversions among the 20% of leads with
  the highest scores). PR-AUC breaks ties. Both are reported on the test set; the written reason is
  in `reports/phase1/model_selection.md`.
- **Why:** it is what a sales team experiences: "if we can only call a fifth of our leads, how
  many of the eventual buyers do we reach?" ROC-AUC also scores the order of leads nobody calls.
- **Alternatives:** ROC-AUC (standard, but not tied to calling capacity); log-loss (rewards
  calibration rather than the order at the top).

### 2026-12-16 · A missing value is information, unless the column is never empty

- **Decision:** in columns that are sometimes empty in the training data, "missing" is kept as
  information (a missing-indicator column for numbers, a "missing" category for text). In columns
  that are never empty in training (for example Do Not Email), an omitted field is filled with the
  training median or most frequent value, and the explanation says so: "Email opt-out wasn't
  provided, so the model assumed “No”".
- **Why:** in this data an empty field often means the lead skipped the form, and that predicts
  conversion. But a model has never seen "missing" in a never-empty column, so an omitted API field
  gave an arbitrary score and a wrong explanation.
- **Alternatives:** impute everything (throws away a real signal); require every field (a CRM
  rarely has all of them).

### 2026-12-16 · One saved bundle for training and serving

- **Decision:** the scikit-learn pipeline (cleaning, column transforms, model), the calibrator, the
  band thresholds and the data the explanations need are saved together as one object. The API,
  the batch worker and the monitoring job all load that object.
- **Why:** training/serving skew is a classic failure. One object means one code path.
- **Alternative:** re-implementing the preprocessing in the API, which can drift apart from training.

### 2026-12-16 · Bands are shares of leads, not fixed probabilities

- **Decision:** hot is the top 20% of scores, warm the next 30%, cold the rest
  (`BAND_HOT_SHARE`, `BAND_WARM_SHARE`). The probability cut-offs are computed from each model's
  validation scores and stored with the model.
- **Why:** a sales team plans by capacity ("we can call a fifth of today's leads promptly"). With
  fixed cut-offs such as 0.7, every model and tenant would put a different share of leads in hot.
- **Alternatives:** fixed probability cut-offs (meaningful only with perfect, stable calibration);
  thresholds set by hand per tenant.

### 2026-12-16 · Calibrate only when it helps

- **Decision:** Platt scaling (a logistic regression on the model's score), fitted on the
  validation set with 2-fold cross-fitting, is kept only if it lowers the Brier score by at least
  0.001. Reliability curve: `reports/phase1/calibration.png`; Brier score:
  `reports/phase1/metrics.json`.
- **Why:** the API returns a probability that people read literally, so it should be calibrated,
  but not out of habit. Cross-fitting avoids judging the calibrator on the same leads it was
  fitted on.
- **Alternatives:** isotonic regression (more flexible, overfits on a few thousand leads);
  always calibrating.

### 2026-12-16 · SHAP values from LightGBM's own TreeSHAP, not the `shap` package (deviation)

- **Decision:** explanations use LightGBM's `pred_contrib=True` (TreeSHAP) and, for logistic
  regression, coefficient × (value − training mean), which is the exact SHAP value of a linear
  model with independent features.
- **Why:** the same numbers as `shap.TreeExplainer`, without the package's heavy dependencies
  (numba, llvmlite) in the API image. The three website columns are explained as one reason,
  because separately they produced contradictory sentences.
- **Alternative:** the `shap` package (plots and more explainers, not needed for three sentences).

### 2026-12-16 · Leads live in the scoring service; the CRM is a thin client (deviation)

- **Decision:** the `leads` and `predictions` tables belong to the scoring service (PostgreSQL,
  Alembic). The Laravel CRM has no database of its own and shows leads through the API. The demo
  leads are seeded by `leadscore bootstrap`, not by a Laravel seeder.
- **Why:** one copy of every lead and one place that enforces tenant isolation (the API). In a real
  product the leads would live in the CRM and be pushed to the API; `PUT /v1/leads/{id}` exists
  for that.
- **Alternative:** Laravel tables plus a sync to the API. Closer to a real product, but every lead
  would exist twice in the demo, and so would the isolation logic.

### 2026-12-16 · Exact dependency pins; pandas stays on 2.x

- **Decision:** `==` pins in `pyproject.toml`, the full tree in `uv.lock`, `composer.lock` for the
  CRM, and `pandas==2.3.3`.
- **Why:** the plan asks for pinned versions. Evidently 0.7.x imports a pandas internal that
  pandas 3 removed. The MLflow (3.18.1) and Evidently (0.7.23) code was written against the
  installed versions, after reading their source and help output.
- **Alternative:** version ranges (fine for a library, risky for a deployed service).

## Phase 2: multi-tenancy

### 2026-12-16 · Simulated companies: a weighted random split

- **Decision:** three companies receive leads at random, weighted by each company's affinity for the
  lead's origin and source; a fourth, "new" company gets 150 random leads
  (`leadscore/data/tenants.py`). The resulting mixes: `reports/phase2/tenants.md`.
- **Why:** the plan asks for different lead mixes plus randomness. Every company still sees some
  of everything, as real clients in the same market would.
- **Alternative:** one origin per company (unrealistic, and a company's model could never score
  the other origins).

### 2026-12-16 · API keys are random tokens, stored as SHA-256 hashes

- **Decision:** each company's key is a random 256-bit token (created by `leadscore init-env`).
  Only its SHA-256 hash is stored, and the API finds the company by that hash. The admin key is
  compared with `hmac.compare_digest`.
- **Why:** with full-entropy keys, a fast hash can't be brute-forced, and the lookup is one indexed
  query. Slow password hashes (bcrypt, Argon2) exist for low-entropy human passwords.
- **Alternatives:** bcrypt (right for passwords, unnecessary here); plain-text keys (a database
  leak would leak every key).

### 2026-12-16 · The company comes only from the key

- **Decision:** no endpoint accepts a tenant ID; request bodies reject unknown fields; another
  company's lead gets the same 404 as a lead that doesn't exist. Tests:
  `tests/test_tenant_isolation.py`.
- **Why:** a client can't reach another company's data by changing a field, and can't even learn
  that a lead ID exists elsewhere.

### 2026-12-16 · A company's own model needs 1,000 labeled leads and a margin

- **Decision:** with fewer than 1,000 labeled leads (`MIN_TENANT_LABELED_LEADS`) a company uses the
  global model. With enough, its own model must beat the global model's capture@20% on the
  company's held-out leads by more than 0.005 (`TENANT_MODEL_MIN_GAIN`, the gate's margin). The
  report also shows a 90% bootstrap interval for the difference.
- **Why:** at a ~38% conversion rate, 1,000 labeled leads leave a test split of about 200 leads
  with about 75 conversions, roughly the smallest set where the comparison isn't mostly noise. The
  margin keeps a noise-level difference from switching models.
- **Alternatives:** require the bootstrap interval to exclude zero (stricter; at this data size
  almost no company model would ever be chosen); fine-tune the global model per company (more
  complex).
- **Result:** on the simulated companies the global model wins or ties
  (`reports/phase2/tenant_models.md`). That is expected: the simulation changes the lead mix, not
  what makes a lead convert, so the model trained on all leads sees the same patterns with more
  examples.
- **Changed on 2026-12-19:** the comparison now uses the company's validation leads, and the
  bootstrap interval must lie above zero as well (see "After the code review" below).

### 2026-12-16 · A company switcher instead of a login

- **Decision:** the CRM holds every demo company's key and lets you switch; each API call carries
  only the selected company's key.
- **Why:** a login system is out of scope. A real CRM installation would hold one key.

## Phase 3: batch scoring

### 2026-12-16 · Job state in PostgreSQL; RQ only hands the job over

- **Decision:** `POST /v1/batch-jobs` creates a `batch_jobs` row and queues its ID with RQ. The
  worker updates the row as it goes; progress is read from the database. Laravel calls the API,
  never Redis.
- **Why:** job progress and history survive a Redis restart, and the API stays the CRM's only way
  in.
- **Alternatives:** Celery (more features and configuration than needed); Laravel's queue (would
  move scoring logic into PHP).

### 2026-12-16 · Predictions are idempotent

- **Decision:** a unique constraint on (lead, model scope, model version, hash of the inputs), and
  inserts with `ON CONFLICT DO NOTHING`. Test: `tests/test_batch.py`.
- **Why:** running the same job twice (a retry, a double click, a crashed worker) can't create
  duplicate predictions, and no locking is needed. A changed lead or a new model does create a new
  prediction, as it should. Side effect: scoring a lead again with the same model and inputs
  stores no new row (the result would be identical), but the lead's "scored at" time is updated.
- **Alternatives:** delete-then-insert per job (unsafe when runs overlap); a "processed" flag per
  lead (needs resetting, and races).
- **Changed on 2026-12-19:** the unique key now covers batch rows only, so every score made
  through the API is recorded (see "After the code review" below).

### 2026-12-16 · A failed chunk is retried and doesn't fail the job

- **Decision:** leads are processed in chunks of 500 (`BATCH_CHUNK_SIZE`). A failed chunk is
  retried up to 3 times with a growing pause; if it still fails, its leads are counted as failed
  and the job ends as `completed_with_errors`. Only a job where no chunk succeeded is `failed`.
- **Why:** one bad chunk (a database hiccup) shouldn't throw away the rest of the work.

### 2026-12-16 · One active rescore per company

- **Decision:** while a company's rescore job is queued or running, `POST /v1/batch-jobs` returns
  that job instead of starting another.
- **Why:** two parallel rescores would do the same work twice.
- **Changed on 2026-12-19:** the rule is now enforced by a unique index, because the check alone
  raced (see "After the code review" below).

## Phase 4: model lifecycle with MLflow

### 2026-12-16 · The whole bundle is the MLflow model

- **Decision:** each registered version (`leadscore-global`, `leadscore-client-a`, …) is the full
  bundle, logged as an MLflow pyfunc model from code (`leadscore/registry/pyfunc_model.py`), with
  an explicit signature and no input example.
- **Why:** the registry serves exactly what was evaluated. "Models from code" avoids pickling the
  wrapper class. No input example, because it would copy lead rows into the registry.
- **Alternative:** registering only the LightGBM model in its native flavor, with preprocessing
  rebuilt elsewhere (the skew problem again).

### 2026-12-16 · Aliases, not stages

- **Decision:** `champion` and `challenger` aliases on each registered model. Stages are
  deprecated in MLflow.

### 2026-12-16 · The promotion gate

- **Decision:** a challenger becomes champion only if, on the same held-out leads, its
  capture@20% is at least 0.005 higher than the champion's (`GATE_MIN_IMPROVEMENT`) and its Brier
  score is at most 0.005 worse (`GATE_MAX_BRIER_INCREASE`). Every decision is stored with its
  reasons in the `promotions` table and shown on the CRM's monitoring page. Tests:
  `tests/test_gate.py`.
- **Why:** the business metric decides, and calibration may not get noticeably worse because the
  API returns probabilities. The margin keeps noise from flipping models back and forth. The
  comparisons allow for floating-point error (1e-9), so an improvement of exactly the margin
  passes.
- **Alternatives:** promote on any improvement (flapping); a significance test (more defensible,
  rarely passes at this data size).
- **Changed on 2026-12-19:** both models are now measured on the validation leads; the test
  leads are only reported (see "After the code review" below).

### 2026-12-16 · Rollback goes back one champion

- **Decision:** `leadscore rollback` restores the champion in place before the current one and
  records the step as a promotion with the action `rollback`.

### 2026-12-16 · Reload without a restart, and survive a registry outage

- **Decision:** each API worker checks the registry for new champions every 30 seconds
  (`MODEL_REFRESH_SECONDS`); `POST /v1/admin/reload` checks at once. If MLflow can't be reached,
  the cached models keep serving. "MLflow is down" and "this model doesn't exist" are told apart by
  MLflow's error code. Every response includes the model scope and version.
- **Why:** a promotion takes effect within 30 seconds without a deploy, and a registry outage
  doesn't stop scoring.

### 2026-12-16 · The promotion demo starts from a deliberately weak champion

- **Decision:** `leadscore promotion-demo` first forces in a champion trained on 5% of the
  training leads, so that a challenger trained on all of them is accepted; then a challenger
  trained on noisy labels is rejected; then it rolls back and restores. Result:
  `reports/phase4/promotion_demo.md`.
- **Why:** retraining on the same fixed data gives the same model, which the gate correctly
  rejects, so an "accepted" step needs a champion that is really worse. With a larger share (25%
  was tried first) the weak model was sometimes within the gate's margin of the full model, so the
  outcome depended on the random seed.
- **Note:** run it before the drift demo. The drift demo adds leads, which changes the held-out set.

## Phase 5: monitoring, CI and load testing

### 2026-12-16 · Drift is measured against the company's own training leads

- **Decision:** a company's recent scoring inputs are compared with its own training-split leads
  from before the model was trained (up to 2,000, sampled). A company with too few falls back to
  the model's training sample.
- **Why:** comparing every company with the global training data flagged every company as drifted
  on the first run, because the companies have different lead mixes by design. Drift
  should mean "different from what this company used to send".
- **Alternatives:** the model's training sample (wrong for companies served by the global model);
  the previous time window (catches sudden changes, misses slow ones).
- **Changed on 2026-12-19:** the recent inputs are now the scores made through the API only;
  batch rescores are left out (see "After the code review" below).

### 2026-12-16 · What raises an alert

- **Decision:** a data-drift alert when at least 30% of the model's input columns drift
  (Evidently's per-column tests; `DRIFT_SHARE_THRESHOLD`), checked once at least 100 new
  predictions exist. A performance alert when capture@20% on at least 100 newly labeled leads falls
  more than 10 points below the model's test value (`CAPTURE_ALERT_DROP`).
- **Why:** one drifted column is common and often harmless; a third of the inputs changing is
  worth a look. The performance check matters most, but needs outcomes, which arrive late.

### 2026-12-16 · A loop service instead of cron (deviation in form only)

- **Decision:** `leadscore scheduler` runs the checks every hour (`SCHEDULER_INTERVAL_SECONDS`) as
  its own Compose service. The CRM's "Run checks now" runs the same code through the API.
- **Why:** it behaves the same on Windows and Linux, with no cron daemon in a container.
- **Alternatives:** cron in a container; APScheduler or Celery beat (more moving parts).

### 2026-12-16 · The drift demo also weakens what predicts conversion

- **Decision:** `leadscore simulate-drift` shifts lead sources and website time, and also makes
  engagement less predictive of conversion (concept drift; `engagement_effect=-0.5` in
  `leadscore/monitoring/simulate.py`).
- **Why:** data drift alone often doesn't lower capture@20%, because the model still ranks the new
  mix well, so the performance alert didn't fire reliably in the demo. Real drift often combines
  both kinds.

### 2026-12-16 · CI trains on synthetic data

- **Decision:** the CI quality gate trains on synthetic leads with a fixed seed and fails below a
  test ROC-AUC of 0.75.
- **Why:** `Leads.csv` is not in the repository (it must not be committed, and Kaggle requires a
  login). The gate checks that the pipeline still learns; it says nothing about quality on real
  leads.

### 2026-12-16 · The load test runs on the same laptop

- **Decision:** Locust runs on the host against the API in Docker; the report records the CPU,
  memory and Docker's resources (`reports/phase5/load_test.md`).
- **Why:** it is honest about the setup: load generator and API share the CPU, so the numbers
  are a lower bound for a dedicated server.

### 2026-12-16 · Security defaults

- **Decision:** published ports are bound to 127.0.0.1; secrets come from `.env`, generated by
  `leadscore init-env` and never printed or logged; the Python, MLflow and CRM containers run as
  non-root users; MLflow's Host-header check lists only the names actually used.
- **Why:** a demo should still not open a database or a model registry to the local network.

## After phase 5: running the whole stack

### 2026-12-17 · MLflow runs on the official image, with psycopg 3

- **Decision:** the `mlflow` service is built from `ghcr.io/mlflow/mlflow:v3.18.1`, the same
  version as the Python client (`mlflow-skinny` in `pyproject.toml`), plus psycopg 3, the app's
  PostgreSQL driver at the same pin. The backend store URI names the driver:
  `postgresql+psycopg://`.
- **Why:** the server's version matches the client's by construction, and the Dockerfile stays a
  few lines. The image ships SQLAlchemy 2.1, which uses psycopg 3 for a plain `postgresql://` URI
  but doesn't install it, so the server crashed at start with "No module named 'psycopg'".
  Naming the driver in the URI makes the choice visible. The image has no `useradd`, so the
  server runs under a numeric user ID.
- **Alternatives:** installing MLflow's full server package into our own Python image (a second,
  larger set of dependencies to keep in sync); psycopg2 (a second PostgreSQL driver next to the
  app's).

### 2026-12-17 · Scoring runs the preprocessing once per call

- **Decision:** `score_records` turns the leads into the model's input matrix once
  (`ModelBundle.transform`) and passes it to both the probability and the explanation.
- **Why:** profiling single-lead calls showed that the column transformer ran twice per call (once
  for the probability, once for the SHAP values), and that per-call pandas and scikit-learn
  overhead, not the model, takes most of a single lead's time. A test checks that the
  probabilities and reasons are unchanged.
- **Alternatives:** a NumPy fast path for single leads: faster, but a second implementation that
  could drift from training.

### 2026-12-17 · The batch benchmark waits for the job's run counter

- **Decision:** in queue mode, the benchmark notes how many times the job has run, submits it
  again, and waits until that count has gone up and the job is no longer queued or running.
- **Why:** the repeated job still had the status "succeeded" from its first run, so waiting for
  a final status stopped at the first poll and reported the first run's numbers a second time. A
  test with a slow fake worker covers it.

### 2026-12-17 · The load test sends the company's own leads, prepared before Locust starts

- **Decision:** `scripts/load_test.py` takes Client A's leads from the dataset the system was
  seeded with (assigned to companies the same way the seeding does) and hands them to Locust in a
  temporary file, with the API key in an environment variable. The locustfile imports nothing
  from the app. The report records how long requests actually flowed.
- **Why:** every prediction is stored and monitored, and the made-up leads the load test used to
  send set off a data-drift alert for Client A at the next check. And loading the data inside the
  locustfile made Locust end its runs early: gevent's event loop reads the clock when it is
  created, so slow work before the loop's first pass made the run-time limit fire early by about
  the time that work took.
- **Alternatives:** a separate load-test company (a fifth key, with its own alerts on the
  Monitoring page); leaving one-off scoring requests out of monitoring (they are exactly the
  traffic to watch in production).

### 2026-12-17 · The API names the charset of its JSON

- **Decision:** every JSON response is sent as `application/json; charset=utf-8`.
- **Why:** Windows PowerShell 5.1 decodes a response without a charset as Latin-1, so the curly
  quotes in the reasons came out garbled in the README's PowerShell example. JSON is always UTF-8;
  the header only says so.

### 2026-12-17 · Repeated alerts stay a documented limitation

- **Decision:** alerts are not grouped. While a problem lasts, every check raises its alert
  again; the README and the design doc say so.
- **Why:** the plan asks for an alert when drift or the business metric crosses a threshold,
  which the monitor does. Alerts that stay open while a problem lasts would be a new feature, so
  it should be agreed on first.
- **Alternatives:** a cooldown per company and alert type; one open alert per problem, closed by
  the first check that passes.

## After the code review

A review of the finished project raised five points. Each was checked against the code
before anything changed, and all five held. The older entries above that these replace now say
so.

### 2026-12-19 · Drift is checked on scores made through the API, not on batch rescores

- **Decision:** the drift check reads only predictions without a batch job
  (`batch_job_id IS NULL`): leads scored through the API as they arrive or change. Rows written
  by "Rescore all leads" are left out. Test: `test_a_full_rescore_after_a_promotion_does_not_hide_drift`
  in `tests/test_drift.py`.
- **Why:** after a promotion, a rescore writes a new prediction for every lead the company
  already had, and those are mostly the leads the model was trained on. The check took the most
  recent predictions, so the next run compared mostly training-like leads with the training
  leads, and real drift in the new leads was diluted. The test was written first and failed on
  the old code: after a full rescore the check reported "ok" instead of "drift".
- **Alternatives:** count the leads created since the last check (closest to "what is arriving
  now", but it needs a join, a special case for one-off scores of leads the service doesn't
  store, and it leaves out existing leads whose details changed); keep every row (hides drift
  after every promotion).
- **Trade-off:** a lead that is only ever scored by a batch job is not in the drift sample. Here,
  new leads are scored through the API when they arrive (`POST /v1/score`, or "Score this lead"
  in the CRM), and the drift demo scores its new leads that way. Right after seeding, the first
  check is recorded as skipped, because nothing has been scored through the API yet.

### 2026-12-19 · Decisions use the validation split; the test split is only reported

- **Decision:** the promotion gate and the per-company choice compare models on the validation
  leads. The test leads are used for nothing but the reported test metrics; gate records say
  `decided_on: validation`. The test split is still scored, so each model keeps its test metrics.
- **Why:** the split is fixed by a hash of the lead ID and reused by every retrain. When the gate
  chose on the test leads and then reported those same leads' numbers, the reported numbers
  belonged to whichever model happened to win on exactly those leads, and every retrain tuned
  the choice a little more to them. A test estimate is honest only if no decision looks at it.
- **Alternatives:** a fourth split carved from the training leads just for decisions (purer,
  because the validation leads also choose the model kind, fit the calibration and set the band
  cut-offs; but with about 9,000 leads every split gets smaller and noisier, and the champion and
  the challenger both used the validation leads in those same ways, so the comparison between
  them stays fair); keep deciding on test and say so (simplest, but the reported numbers keep
  their optimism).
- **Limitation:** every retrain is still judged on the same validation leads, plus new ones, so
  over many retrains the decisions can adapt to them. The test numbers stay clean. With dated
  leads, a time-based holdout would replace this.

### 2026-12-19 · A company's own model needs its whole 90% interval above zero

- **Decision:** a company with at least 1,000 labeled leads gets its own model only if, on its
  validation leads, its capture@20% beats the global model's by more than 0.005
  (`TENANT_MODEL_MIN_GAIN`) **and** the lower end of the gain's 90% bootstrap interval is above
  zero. The rule is `tenant_model_wins` in `leadscore/registry/gate.py`, with unit tests in
  `tests/test_gate.py`; in `tests/test_lifecycle.py` a company whose outcomes are reversed does
  get its own model. This replaces the margin-only rule of 2026-12-16.
- **Why:** the interval was computed and shown, but not used. For Clients B and C, with 612 and
  269 validation leads, one conversion more or less in the top 20% moves capture@20% by more than
  0.005 (`reports/phase2/tenant_models.json`), so the margin alone can't tell a real gain from
  noise; the interval can. The margin stays so that a real but tiny gain doesn't add a model to train and
  monitor. The bootstrap now uses the same capture share as the gate metric, which is therefore
  limited to capture@10%, @20% or @30% (all higher-is-better).
- **Result:** every simulated company keeps the global model (`reports/phase2/tenant_models.md`).
  Client C shows why the interval matters: its own model's gain is above the margin, but its
  interval includes zero. That is the honest result: the simulation changes each company's lead
  mix, not what makes a lead convert, so a company's own model learns the same patterns as the
  global one from fewer leads.
- **Alternatives:** the margin alone (the earlier rule; noise could switch a company's model);
  a stricter interval (95% or 99%: fewer false switches, and almost no real ones at this size);
  a hierarchical model that pulls each company's estimates towards the global model (better in
  principle, much more than this project needs). The 2026-12-16 entry rejected the interval
  because "almost no company model would ever be chosen"; that is the correct outcome when the
  companies don't really differ, and the reversed-outcome test shows it still chooses one when
  they do.

### 2026-12-19 · Every score made through the API is recorded; batch rows stay unique

- **Decision:** the unique key on (lead, model scope, model version, input hash) now covers only
  rows written by batch jobs: a partial unique index, created by migration `0002`. Every score
  made through the API is inserted, even an exact repeat. Tests: `tests/test_api.py`,
  `tests/test_batch.py` and, for the migration on a database with data, `tests/test_database.py`.
  This replaces the side effect noted in "Predictions are idempotent" (2026-12-16).
- **Why:** the plan asks for a predictions table that records every prediction, with its latency
  and time. Skipping an interactive repeat lost that call's latency and time. Batch jobs still
  need safe reruns (an RQ retry, a crashed worker), so they keep `ON CONFLICT DO NOTHING`. The
  CRM's lead page said a repeat wasn't stored; its hint now says every score is stored.
- **Alternatives:** a separate log table for API calls (two places to look for one thing); the
  job ID in the key (then two jobs with the same model would store everything twice).
- **Note:** `batch_job_id` is what marks a batch row. Jobs are never deleted, except the
  benchmark's, together with its predictions, so the marker can't be lost through the
  foreign key's `ON DELETE SET NULL`.

### 2026-12-19 · One active rescore per company, enforced by the database

- **Decision:** a partial unique index allows at most one queued or running batch job per company.
  `POST /v1/batch-jobs` still returns the active job when there is one. If two requests race past
  that check, the second insert fails and the API returns the first request's job. A job still
  queued or running 30 minutes after it was created counts as abandoned and is marked failed
  before a new job is created. Migration `0002` marks older duplicates of an active job failed
  before it creates the index. Tests: `tests/test_batch.py`.
- **Why:** the check and the insert were separate steps, so two clicks at the same moment could
  both find no active job and start two jobs. The index makes the database the referee, as
  `ON CONFLICT` already does for predictions. The 30-minute rule existed before; it now also stops
  an abandoned job from blocking the index for good.
- **Alternatives:** a row lock on the company (`SELECT … FOR UPDATE`: PostgreSQL only, and the
  tests run on SQLite); a lock in Redis (a second place for job state); only documenting the race
  (it is rare, but the fix is a few lines).

### 2026-12-19 · No single-lead fast path yet; the latency is explained instead

- **Decision:** the median latency under load, 750 ms (`reports/phase5/load_test.json`), is
  explained below instead of optimized now.
- **Why:** with 20 clients sending back to back to two workers on one laptop, the latency mostly
  measures queueing: clients ÷ throughput matches the measured average (Little's law). The
  2026-12-17 entry "Scoring runs the preprocessing once per call" stands: a NumPy fast path for
  one lead would be a second implementation of the pipeline, and it needs a test that it matches
  the pipeline exactly before it is safe.
- **Alternatives:** write the fast path now (out of scope for a review fix); more API workers
  (helps throughput on a bigger machine, not on this laptop, where Locust shares the CPU).

### 2026-12-19 · Reports regenerated for the changes, from a scratch database

- **Decision:** `reports/phase1/registration.json`, `reports/phase2/tenant_models.*` and
  `reports/phase4/promotion_demo.*` were regenerated with `leadscore bootstrap --synthetic` and
  `leadscore promotion-demo`, run with SQLite and the file-based model store, so the running
  Docker stack and its data stayed untouched. The other reports were kept: their numbers don't
  depend on these changes. The load test and the batch benchmark were not rerun: their timings
  belong to the machine and stack that produced them, and neither behaves differently now. The
  load test scores leads without an `external_id`, so its rows have no lead and the old unique key
  never skipped them, and a repeated batch job still adds nothing.
- **Why:** training on this Windows machine reproduces the Docker run: the phase 1 test metrics
  are identical, and the regenerated per-company report repeats the old test numbers. A few Brier
  and log-loss values differ in the 15th digit (Windows against Linux arithmetic). The drift
  demo would only differ by sampling: `tenant_reference` samples the reference leads from a query
  without `ORDER BY`, so PostgreSQL and SQLite sample different leads; the verdict and the alerts
  are the same.

