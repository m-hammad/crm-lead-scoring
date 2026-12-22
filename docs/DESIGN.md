# Design

## The problem

A software company sells one CRM to many client businesses. Each client's sales team gets more
leads than it can call, so it needs to know which leads to call first, and why. This layer:

- scores how likely each lead is to convert and explains the score in three plain sentences;
- keeps each client company's data and models apart;
- replaces a model only when a new one is measurably better, and can roll back;
- notices when a company's leads change.

This is a portfolio project. The client companies are simulated, and the leads are synthetic unless
the Kaggle file is added (see "What is simulated" in the README).

## Architecture

```mermaid
flowchart LR
    user(["Sales user (browser)"])
    subgraph stack["docker compose up"]
        crm["Demo CRM<br/>Laravel + Blade :8080"]
        api["Scoring API<br/>FastAPI :8000"]
        redis[("Redis<br/>job hand-off")]
        worker["Batch worker<br/>RQ"]
        scheduler["Monitoring scheduler<br/>Evidently, hourly"]
        bootstrap["Bootstrap, once per start<br/>migrate, seed, train, score"]
        pg[("PostgreSQL 16<br/>leadscore: tenants, leads, predictions,<br/>jobs, promotions, alerts<br/>mlflow: runs and registry")]
        mlflow["MLflow server :5000<br/>tracking and model registry"]
        artifacts[("Model files<br/>volume")]
    end
    user --> crm
    crm -- "HTTP, one API key per company" --> api
    api --> pg
    api -- "job ID" --> redis
    redis --> worker
    worker --> pg
    api -- "champion models, checked every 30 s" --> mlflow
    worker --> mlflow
    scheduler --> pg
    scheduler --> mlflow
    bootstrap --> pg
    bootstrap --> mlflow
    mlflow --> pg
    mlflow --> artifacts
```

**Scoring one lead.** The CRM sends the lead's details with its company's API key. The API hashes
the key to find the company (no request can name a company), takes that company's champion model
from memory, and runs the saved bundle: cleaning, features, model, calibration, band and the top
three reasons. It stores the prediction and returns the probability, band, reasons and model
version.

**Rescoring all leads.** `POST /v1/batch-jobs` creates a job row in PostgreSQL and puts its ID on
an RQ queue. The worker scores the company's leads in chunks of 500 and writes its progress to the
job row, which the CRM polls through the API.

**Changing models.** `leadscore retrain` trains a challenger and compares it with the champion on
the same validation leads; the test leads are never used for a decision, only reported. The gate's
verdict either moves MLflow's `champion` alias or not, and is stored with its reasons in the
`promotions` table. Each API worker checks the aliases every 30
seconds, so a promotion or a rollback takes effect without a restart.

**Monitoring.** Every hour the scheduler compares the leads each company scored through the API
since the last check with that company's own training leads (Evidently), saves an HTML report and
a summary, and raises alerts. Batch rescores are left out, because they rescore old leads that
look like the training data and would hide drift. The CRM's Monitoring page lists the results.

## Key decisions

| Decision | Why | Rejected alternative |
|---|---|---|
| Nine columns filled in during or after contact (`Tags`, `Lead Quality`, the activity and `Asymmetrique` columns…) are never used | They don't exist when a new lead is scored | Keep them: excellent offline numbers, useless in production |
| Choose and gate models on capture@20%: the share of all conversions among the top 20% of scores | It is what a sales team that can call a fifth of its leads experiences | ROC-AUC alone, which also rewards the order of leads nobody calls |
| One saved bundle (pipeline, calibrator, band cut-offs, explanation data) used by training, the API, the worker and monitoring | No training/serving skew: one code path | Re-implementing the preprocessing in the API |
| The company comes only from the hashed API key; another company's lead gives the same 404 as a missing one | Isolation is enforced in one place and can't be bypassed by a request field | A tenant ID in the request or URL |
| A company gets its own model only with ≥ 1,000 labeled leads and, on its validation leads, a capture@20% gain of more than 0.005 whose 90% bootstrap interval lies above zero | At a few hundred leads a gain of 0.005 is noise; the interval tells a real gain from noise | Always a model per company; the margin alone |
| The gate and the per-company choice decide on validation leads; test leads are only reported | The split is fixed and reused by every retrain, so deciding on test would make the reported test numbers optimistic | A fourth "gate" split (smaller, noisier splits at this data size) |
| Job state in PostgreSQL, RQ only hands over the job ID; batch predictions are unique on (lead, model version, input hash), every API score is recorded, one active job per company | Retries and repeated jobs can't create duplicates, the log is complete, and two clicks start one job; progress survives a Redis restart | Celery; delete-and-reinsert per job; a check without a database rule (it races) |
| MLflow aliases plus a gate: capture@20% +0.005 or better, Brier score at most 0.005 worse; rollback through the promotion history | The business metric decides, and calibration is protected because people read the probability | Stages (deprecated); promoting on any improvement |
| Drift compares the leads scored through the API with each company's own training leads | The companies send different lead mixes by design, and batch rescores of old leads would hide drift | The global training data, which flagged every company on the first run; all recent predictions |

Every decision, with its date and the alternatives, is in [DECISIONS.md](DECISIONS.md).

## Trade-offs

- **Simple infrastructure over scale.** One PostgreSQL server holds both the app data and MLflow's
  store; Redis has no persistence (it only carries job IDs); API workers poll the registry instead
  of being notified, so a promotion can take up to 30 seconds to reach every worker.
- **Explanations on every request.** Computing the top three reasons costs CPU on every call (the
  load test includes it), but the CRM never shows a score without its reasons. The preprocessing
  runs once per call and feeds both the probability and the reasons.
- **One code path for one lead and for ten thousand.** A single lead goes through the same pandas
  and scikit-learn pipeline as a batch. Profiling showed that this per-call overhead, not the
  model, takes most of a single lead's scoring time; a hand-written fast path would be quicker
  but would be a second implementation that could drift from training.
- **Hash split instead of a stratified random split.** A lead's split never changes as data grows
  or a model is retrained, so every comparison uses the same held-out leads; the class balance of
  the splits is only approximately equal. Because the split is reused, decisions use the
  validation leads and the test leads are kept for reporting.
- **A thin CRM.** The CRM has no database: leads live in the scoring service. That keeps one copy
  of every lead in the demo; a real CRM would own its leads and push them (`PUT /v1/leads/{id}`).
- **The whole bundle as an MLflow pyfunc model.** The registry serves exactly what was evaluated,
  but MLflow shows it as a generic Python model rather than a LightGBM one.

## Limitations

- The default data is synthetic. The real Kaggle file has no dates, so evaluation can't be
  time-based, and its website columns were measured at export time, possibly after first contact.
- The four companies are simulated from one dataset: their leads differ in mix, not in what makes
  them convert, so a company's own model rarely beats the global one.
- About 9,000 leads: differences of a point or two between models are close to noise. The
  per-company choice requires its bootstrap interval to lie above zero; the promotion gate uses a
  margin only.
- Every retrain is judged on the same validation leads (plus new ones); the test leads stay
  untouched. A time-based holdout would be better once leads carry dates.
- A lead that is only ever scored by a batch job is not part of the drift check.
- In real life outcomes arrive weeks late; the performance alert needs at least 100 newly labeled
  leads.
- Alerts are not grouped. The performance check covers every lead labeled in the last 30 days,
  so while a problem lasts, each hourly check raises the same alert again.
- Demo-grade security: no user login (a company switcher), keys in `.env`, no key rotation or rate
  limits, and MLflow without authentication (bound to localhost only).
- The load test runs on one machine, with the load generator sharing the CPU with the API.

## What I'd do next

1. Time-based validation and backtesting, once leads carry dates.
2. Shadow mode for challengers: score live traffic with both models and compare them on outcomes
   before any promotion.
3. An outcomes feed from the CRM and scheduled retraining that goes through the same gate.
4. Key rotation, per-company rate limits, and keys managed from the CRM's admin side.
5. Alert delivery by email or chat, alerts that stay open while a problem lasts instead of
   repeating, and performance checks per lead source.
6. A faster path for single leads (NumPy instead of pandas), with a test that it gives exactly
   the pipeline's result.
