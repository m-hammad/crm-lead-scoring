# CRM lead scoring

A lead-scoring layer for a CRM that many client businesses share. It scores how likely each lead
is to convert and explains every score in three plain sentences. It keeps each client company's
data and models apart, replaces a model only when a new one is measurably better, and notices
when a company's leads change.

> **Portfolio project, simulated data.** The client companies are simulated and there are no
> real clients or users. The leads are synthetic unless you download the public Kaggle dataset
> yourself. See [What is simulated](#what-is-simulated).

![The CRM and the code behind it: the lead list next to the function that scores it, the first lead with its reasons and the line of code that wrote one of them, a rescore of all leads next to the same job in PostgreSQL, and a drift alert with the line that wrote it](docs/images/demo.gif)

*Recorded from the running app and this repository's code. The captions, the window frames and the blue
rings were added afterwards. The wait in the job queue is cut; the rescore itself plays in real time.
The CRM's "(simulated)" labels were hidden for the recording: the companies and the leads are
simulated.*

**Video** (1:44, also as a [file](docs/demo.mp4)): more of the app and of the code behind it, recorded
the same way.

https://github.com/user-attachments/assets/2c1755e7-5f89-4bb5-8e2e-a5a4589d19f4

## What it does

- **Scores and explains leads.** For each lead the API returns the chance to convert, a band and
  the three factors that moved the score most, as sentences such as "Spent more time on the
  website than 90% of leads, which raises the score." The band cut-offs are set on the
  validation leads: the top 20% are hot, the next 30% warm.
- **Keeps companies apart.** Each company calls the API with its own key, stored only as a
  SHA-256 hash. The key alone decides the company, so no request can name another one. A company
  gets its own model only when it has at least 1,000 labeled leads and its model is clearly better
  than the global model on its own validation leads: a gain of more than 0.005 in capture@20%,
  with the whole 90% bootstrap interval of the gain above zero.
- **Rescores in the background.** "Rescore all leads" starts a batch job. The API queues it on
  Redis, an RQ worker scores the leads in chunks of 500 and retries a chunk that fails, and
  running the same job twice never stores a prediction twice. The database allows one active job
  per company, so two clicks start one job. Every score made through the API is recorded, even an
  exact repeat.
- **Manages models with MLflow.** Every model trained for serving is registered, whether it
  ends up serving or not. A challenger replaces the `champion` only if it passes a gate on the
  validation leads: capture@20% at least 0.005 better, Brier score at most 0.005 worse. The test
  leads are never used for a decision, only reported. Every decision is recorded with its reasons
  and can be rolled back. The API picks up a new champion within 30 seconds, without a restart.
- **Watches for drift.** Every hour, Evidently compares the leads each company scored through
  the API since the last check with that company's own training leads, and saves an HTML report.
  Batch rescores are left out: they rescore old, training-like leads and would hide drift. An
  alert is raised when at least 30% of the input columns drift, or when capture@20% on newly
  labeled leads falls more than 10 points below the model's test value.
- **Comes with a demo CRM.** A small Laravel + Blade app: leads sorted by score, a lead page with
  the reasons, rescoring with a progress bar, and a Monitoring page with alerts, drift reports
  and the model history. It stores nothing itself and talks to the API only.

![Lead page in the demo CRM: a 96.5% chance to convert, the Hot band, and the three reasons behind the score](docs/images/lead-page.png)

*A lead page in the demo CRM, with the three reasons behind the score. The lead is synthetic.*

## What is simulated

| Part | What is simulated, and how |
|---|---|
| Leads | By default, `leadscore/data/synthetic.py` generates the leads: same columns and similar patterns as the public Kaggle "Lead Scoring Dataset", but invented. To use the real file, download it yourself ([data/README.md](data/README.md)). Every report says which data it used. |
| Client companies | Four companies, "Client A (simulated)" to "Client D, new (simulated)", made by splitting one dataset with a weighted random rule (`leadscore/data/tenants.py`). They differ in lead mix (origins and sources), not in what makes a lead convert. Client D is a new company with 150 leads. |
| Users | No logins. A company switcher in the CRM picks which company's API key the CRM uses. |
| Outcomes | The historical leads arrive with their outcome already known. The drift demo gives its new leads outcomes at once; in real life outcomes come weeks later. |
| Drift | `leadscore simulate-drift` adds 600 new leads for Client A with a shifted mix of sources and website time, and makes engagement less predictive (`leadscore/monitoring/simulate.py`). |
| Batch load | `leadscore benchmark-batch` creates a separate "benchmark" company with 10,000 synthetic leads and deletes it afterwards. |
| API load | Locust plays 20 CRM clients on the same machine as the API, sending Client A's own leads. |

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

Training saves one model bundle (cleaning, features, model, calibration, band cut-offs and
explanation data), and the API, the worker and the scheduler all load that same bundle, so
training and serving can't drift apart. The design, the trade-offs and what I'd do next are in
[docs/DESIGN.md](docs/DESIGN.md); every decision, with the alternatives I rejected, is in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Results

Generated from the JSON files in `reports/` by `uv run leadscore readme-results`. Nothing in this
section is typed by hand. The numbers come from synthetic data (each line names its data source)
and from one machine, whose specs are in the timing reports.

<!-- results:start -->
**Model quality** (data: synthetic, chosen model: lightgbm, 1897 held-out test leads). Source: `reports/phase1/metrics.json`.

| Metric | Value |
|---|---|
| ROC-AUC | 0.818 |
| PR-AUC | 0.742 |
| Conversions reached by calling the top 10% / 20% / 30% | 23.2% / 42.8% / 58.2% |
| Best possible for the top 20% (conversion rate 37.4%) | 53.4% |
| Brier score (calibration) | 0.164 |
| ROC-AUC if the leaky columns were used (not deployable) | 0.984 |

**Per-tenant models** (simulated tenants). The choice is made on each tenant's validation leads; test leads are shown for information. Source: `reports/phase2/tenant_models.json`.

| Tenant | Labeled leads | Own model's gain, validation (90% interval) | Capture@20% on test, global / own | Uses |
|---|---|---|---|---|
| Client A (simulated) | 4415 | +0.000 (-0.015 to +0.023) | 41.4% / 39.3% | global |
| Client B (simulated) | 3205 | -0.022 (-0.049 to +0.016) | 47.2% / 44.6% | global |
| Client C (simulated) | 1470 | +0.007 (-0.008 to +0.020) | 33.0% / 33.0% | global |
| Client D, new (simulated) | 150 | – | 25.0% / – | global |

**Batch scoring**: 10,000 synthetic leads in 12.48 s (801.2 leads/s, RQ worker (queued through Redis)); repeating the job created 0 duplicate predictions. Source: `reports/phase3/batch_benchmark.json`.

**Promotion gate demo**. Source: `reports/phase4/promotion_demo.json`.

| Step | Accepted |
|---|---|
| 1. Simulate an early champion trained on 5% of today's labeled leads (forced) | yes |
| 2. Retrain on all labeled data (gate decides) | yes |
| 3. Retrain on corrupted labels (30% flipped) (gate decides) | no |
| 4. Roll back the last promotion | yes |
| 5. Restore version 3 manually | yes |

**Drift demo**: 0.46 of input columns drifted (total_visits, total_time_spent_on_website, page_views_per_visit, lead_origin, lead_source, free_interview_guide); alerts raised: data_drift, performance. Source: `reports/phase5/drift_demo.json`.

**Load test** (`POST /v1/score`, 20 concurrent clients for 60 s on one machine): median 750 ms, p95 1300 ms, p99 2800 ms, 24.1 requests/s, 0 failures in 1,368 requests. Machine specs and setup: `reports/phase5/load_test.md`. Source: `reports/phase5/load_test.json`.
<!-- results:end -->

**Why every company uses the global model.** It is the expected, honest result, not a failure of
the per-company models (`reports/phase2/tenant_models.md`). The companies are simulated from one
dataset: they differ in their mix of lead origins and sources, not in what makes a lead convert.
The global model learns those same patterns from every company's training leads, so a company's
own model, trained on its share alone, can't be clearly better. Client C's own model scores a
little higher on its validation leads, by more than the 0.005 margin, but its 90% interval
includes zero, so the difference could be noise. The margin alone would have given it its own
model. A test gives one company reversed outcomes, and that company does get its own model
(`tests/test_lifecycle.py`).

## How to run

You need Docker Desktop and [uv](https://docs.astral.sh/uv/). uv is only used to create `.env`,
and to run the tests and the load test on your machine.

```powershell
uv sync
```

```powershell
uv run leadscore init-env
```

```powershell
docker compose up
```

`init-env` creates `.env` with new random keys and never prints them. `.env` is git-ignored;
`.env.example` lists every setting. The first `docker compose up` builds the images, then the
`bootstrap` service creates the database, trains the models and scores every lead, which takes
several minutes. It is ready when the log shows `Bootstrap complete`.

| What | Where |
|---|---|
| Demo CRM | http://localhost:8080 |
| API documentation (try the endpoints) | http://localhost:8000/docs |
| MLflow (runs, registered models, aliases) | http://localhost:5000 |

All ports are bound to 127.0.0.1. To stop, run `docker compose down`. To start over and delete all
data, run `docker compose down -v`.

**Real data.** Download the Kaggle file yourself, as described in [data/README.md](data/README.md),
save it as `data/raw/Leads.csv` and start over. The bootstrap uses it whenever it exists.

### Demos and model commands

These run in the `tools` container, which can reach the database and MLflow:

```powershell
docker compose run --rm tools leadscore --help
```

| Command | What it does | Writes |
|---|---|---|
| `leadscore benchmark-batch --via-queue` | Scores 10,000 synthetic leads through the queue and the worker, then runs the same job again to check for duplicates | `reports/phase3/` |
| `leadscore promotion-demo` | A weak champion, an accepted challenger, a rejected one (corrupted labels), a rollback and a restore | `reports/phase4/` |
| `leadscore simulate-drift` | 600 drifted leads for Client A, then a monitoring run that raises the alerts shown in the CRM | `reports/phase5/` |
| `leadscore retrain` | Trains a challenger on the latest labeled leads and runs it through the gate | the promotion history |
| `leadscore rollback` | Puts back the champion that was in place before the current one | the promotion history |
| `leadscore train-baseline --synthetic` | Runs phase 1 again: leakage audit, model selection, evaluation, registration through the gate (drop `--synthetic` to use `Leads.csv`) | `reports/phase1/` |
| `leadscore train-tenants` | Trains each company's own model and keeps it only if it is clearly better than the global model on the company's validation leads | `reports/phase2/` |
| `leadscore quality-gate` | Trains on synthetic data and fails below a test ROC-AUC of 0.75 (what CI runs) | the file given with `--out` |

For example: `docker compose run --rm tools leadscore promotion-demo`. Run the promotion demo
before the drift demo: the drift demo adds leads, which changes the held-out set.

The load test and the README results run on your machine, with the stack up:

```powershell
uv run python scripts/load_test.py
```

```powershell
uv run leadscore readme-results
```

### Call the API from PowerShell

The key is read from `.env` into a variable and never shown. This takes the first company's key
(Client A):

```powershell
$key = ((Select-String -Path .env -Pattern '^TENANT_API_KEYS=').Line -split '=', 2)[1].Split(',')[0].Split(':', 2)[1]
$body = @{ lead = @{ lead_origin = "Landing Page Submission"; lead_source = "Google"; total_visits = 3; total_time_spent_on_website = 900; current_occupation = "Working Professional" } } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/score -Headers @{ "X-API-Key" = $key } -ContentType "application/json" -Body $body
$result.probability; $result.band; $result.reasons.text
```

Every field of a lead is optional; the API documentation lists them and their allowed values.

## Tests and CI

```powershell
uv run ruff check .
```

```powershell
uv run ruff format --check .
```

```powershell
uv run pytest
```

```powershell
docker build --target test crm
```

The Python tests need no Docker: they use SQLite and a file-based model store, run batch jobs in
the same process, and test the RQ queue against a fake Redis. The last command runs the CRM's
PHPUnit tests while building the CRM image.

[CI](.github/workflows/ci.yml) runs the same checks on every push and pull request, builds every
image and runs a model quality gate. **CI trains on synthetic data:** `Leads.csv` is not in the
repository and must not be (it is downloaded from Kaggle with a login). The synthetic generator
has the same columns and a planted signal, so the gate catches a broken pipeline: a feature that
stopped working, or a leakage fix that removed all signal. It says nothing about quality on
real leads.

## Project structure

```
leadscore/           the Python package
  data/              loading, cleaning, leakage audit, splits, synthetic leads, company split
  features/          the preprocessing pipeline
  training/          training, calibration, metrics, reports and the saved model bundle
  explain/           the three reasons (TreeSHAP for LightGBM, coefficients for logistic regression)
  api/               FastAPI app: company endpoints and admin endpoints
  worker/            RQ queue and batch job
  registry/          model store: MLflow (and a local one for tests), the promotion gate
  monitoring/        Evidently drift, the performance check, the scheduler, the drift demo
  db/                SQLAlchemy models and queries
  scoring.py         scoring used by the API and the worker
  batch.py           batch rescoring in chunks, safe to repeat
  lifecycle.py       retrain, promote, rollback
  pipeline.py        the bootstrap and the phase workflows
  demos.py           the measured demos behind reports/phase3 to phase5
  cli.py             the leadscore command
migrations/          Alembic database migrations
crm/                 the demo CRM (Laravel + Blade); calls the API only
docker/              Dockerfiles for the Python services and MLflow, database init script
scripts/             the Locust load test
tests/               pytest tests
reports/             generated reports: the source of every number in the docs
docs/                design and decisions
data/                raw data, git-ignored (see data/README.md)
```

## Limitations

- **Synthetic by default.** The Kaggle file has no dates, so evaluation can't be time-based, and
  its website columns were measured at export time, possibly after first contact.
- **Simulated companies.** They come from one dataset and differ in lead mix, not in what makes a
  lead convert, so a company's own model rarely beats the global one.
- **Small data.** About 9,000 leads: differences of a point or two between models are close to
  noise. The per-company choice therefore requires its bootstrap interval to lie above zero; the
  promotion gate uses a margin only.
- **One validation set for every decision.** The split is fixed by a hash of the lead ID, so every
  retrain is judged on the same validation leads (plus new ones). The test leads stay untouched
  for reporting; with dated leads, a time-based holdout would be better.
- **Drift sees API scores only.** A lead that is only ever scored by a batch job is not part of
  the drift check. Here, new leads are scored through the API when they arrive.
- **Alerts repeat.** The performance check looks at every lead labeled in the last 30 days, so
  while a problem lasts, each hourly check raises the same alert again. Nothing groups or closes
  alerts.
- **Demo-grade security.** No user login (a company switcher instead), and the Monitoring page is
  open to anyone who can reach the CRM. Keys live in `.env`, with no rotation and no rate limits.
  MLflow has no authentication; it is bound to localhost only.
- **One machine.** The load generator shares the CPU with the API, so the load-test numbers are
  a lower bound for a dedicated server.

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md): architecture, data flow, trade-offs, limitations, next steps
- [docs/DECISIONS.md](docs/DECISIONS.md): every decision, with its date, reasons and alternatives
- [data/README.md](data/README.md): where the data comes from
