# Part 2: Development lifecycle of a machine-learning product

This describes how I would run development from zero to production for a product with a
machine-learning core, under the given conditions: the product and acceptance criteria are
defined, code lives in git on Azure Repos, the languages are Python and R, and the platform is in
the cloud (I assume Azure). Where this repository already shows a practice in small, I point to it.

Three ideas run through everything:

1. **An ML product is three things that change independently: code, data and model.** Classic
   software versions and tests only the first. Most of what is specific here is about giving the
   other two the same care.
2. **Small steps, checked automatically.** The cheaper it is to make a change safely, the more
   often the team improves the product.
3. **Whoever builds it helps run it.** Hand-offs between "the people who train" and "the people
   who deploy" are where ML projects stall.

## 1. Steps of the development cycle, from zero to production

| # | Step | What happens | Result |
|---|---|---|---|
| 1 | Frame the problem | Turn the acceptance criteria into a measurable target ("recall on negative reviews above 90 % on last month's data") and a baseline to beat | One-page problem statement |
| 2 | Get and understand the data | Access, legal check (personal data), exploratory analysis, data quality report | Data report, list of risks |
| 3 | Build the data pipeline | Raw to clean to model-ready, with tests and counts at each step | Versioned datasets (bronze / silver / gold) |
| 4 | Baseline and experiments | Simplest model first, then tracked experiments against a fixed evaluation set | Experiment log, candidate model |
| 5 | Evaluate | Metrics on held-out, recent data; error analysis; check for leakage and bias | Model card |
| 6 | Make it a product | Package training and serving code, API contract, configuration, CI | Reviewed code on `main`, container image |
| 7 | Release to test | Deploy the image and the model to a test environment with production-shaped data | Passed integration and smoke tests |
| 8 | Release to production | Gradual rollout (rolling or canary), approval by a named person | Running service |
| 9 | Operate | Monitor the service, the data and the model quality; alerts; on-call | Dashboards, incident notes |
| 10 | Improve | Retrain on a schedule or on drift; feed errors back into step 2 | Next model version |

Steps 2-5 loop many times before step 6. That is normal; the point of tracking is that every loop
leaves a record. After the first release, steps 3-10 run continuously.

Three environments, with separate cloud subscriptions or resource groups and separate access:

- **dev**: engineers and data scientists experiment; synthetic or sampled data.
- **test (pre-production)**: same shape as production, realistic data, automatic deploys from
  `main`; acceptance tests run here.
- **production**: deploys only of artefacts that passed test; changes need approval; read-only
  for people.

This repository covers steps 1-6 in small: problem statement in the README, `make pipeline`,
`make report`, `make train`, `make evaluate`, tests and CI.

## 2. Tools

I choose tools that are standard for the platform, so new colleagues know them and the cloud
provider maintains them. The reason matters more than the name; equivalents exist on every cloud.

| Need | Tool | Why |
|---|---|---|
| Version control, review | Azure Repos (git) with branch policies | Given; policies enforce review and a green build before merge |
| Work tracking | Azure Boards | Links work items to commits, PRs and releases, so "why was this changed" has an answer |
| CI/CD | Azure Pipelines (YAML in the repo) | Pipeline is versioned and reviewed like code; integrates with Repos and Azure |
| Data processing | Azure Databricks with PySpark | Same code on a laptop and on a cluster; scales with the data |
| Data storage | Azure Data Lake Storage, Delta format | Cheap, versioned tables ("time travel"), schema enforcement |
| Experiment tracking, model registry | MLflow (built into Databricks and Azure ML) | Every run logs code version, data version, parameters and metrics; registry gives models a version and a stage |
| Training at scale, serving | Azure Machine Learning or AKS | Managed endpoints for simple cases; Kubernetes when the service has several parts or special needs |
| Images | Docker, Azure Container Registry | One immutable artefact moves through all environments |
| Infrastructure | Terraform or Bicep | Environments are created from code, so test really matches production |
| Secrets | Azure Key Vault | No secrets in code, pipeline variables or notebooks |
| Monitoring | Azure Monitor, Application Insights, plus model metrics in a dashboard | One place for service health and for model health |
| Python quality | `uv` (locked dependencies), `ruff`, `pytest`, `pre-commit` | Fast, one config file; used in this repository |
| R quality | `renv` (locked dependencies), `lintr`, `styler`, `testthat` | The same three guarantees for R: reproducible environment, style, tests |
| Data quality | Checks in the pipeline (own code or Great Expectations) | A data problem should fail a pipeline, not appear as a strange model |

Python and R together: both languages get the same rules (locked environment, linter, tests in
CI). They meet at files and APIs, not inside each other: an R model reads the same Delta or
Parquet table, logs to the same MLflow, and is served in its own container (for example with
`plumber`). That keeps each part testable on its own.

## 3. Best practices for committing code

**Branching: trunk-based with short-lived branches.** `main` is always releasable. Work happens on
a branch that lives one or two days and is merged by pull request. Long-lived branches hide
integration problems until they are expensive.

**Before the commit (on the developer's machine):**

- `pre-commit` runs the formatter, the linter and a secret scanner. Style is never discussed in
  review because the tool decides.
- Notebooks are committed without outputs (`nbstripout`): outputs make diffs unreadable and can
  leak data. Logic that survives exploration moves from the notebook into a tested module.
- No data, models or secrets in git. Data and models live in storage and the registry; git holds
  their version or path.

**The commit:**

- One logical change per commit, with a message that says what and why:
  `Drop 3-star reviews from the label (mixed sentiment adds noise)`.
- The work item id in the message or branch name links it to the board.

**The pull request:**

- Small (aim under about 300 changed lines); big ones get approved without being read.
- A short template: what changed, why, how it was tested, what to look at.
- Branch policy on `main`: build must pass, at least one reviewer who is not the author, comments
  resolved, linked work item. For model changes the PR also shows the evaluation table before and
  after.
- The reviewer checks behaviour and readability, not formatting. Reviews are answered within a
  working day; a waiting PR blocks more than it protects.
- Squash-merge, so `main` has one commit per change and a revert is one command.

**After the merge:** the pipeline deploys to test automatically. Unfinished features are hidden
behind a configuration flag instead of waiting on a branch.

## 4. Tests: which, where and how

A normal program is tested by checking code. Here data and model need tests too.

| Test | Question it answers | Where and when it runs | Tool |
|---|---|---|---|
| Lint, format, types | Is the code consistent and free of obvious mistakes? | Developer machine (pre-commit) and CI on every PR | ruff, lintr |
| Unit tests | Does each function do what it says, on small made-up data? | CI on every PR, on the build agent; seconds to minutes | pytest (with a local Spark session), testthat |
| Data contract tests | Do the inputs have the columns, types and ranges we expect? | First step of every pipeline run, in every environment | Schema + checks in the pipeline |
| Data quality tests | Nulls, duplicates, volumes and distributions within limits? | Every pipeline run; failures stop the run and alert | Pipeline checks, quality report |
| Pipeline integration test | Do the stages work together end to end? | CI after merge, on a small fixed sample, in the test environment | The real pipeline on sample data |
| Model evaluation gate | Is the new model at least as good as the current one on the fixed evaluation set, also per segment? | Training pipeline, before a model may be registered | MLflow metrics + a threshold check |
| Model behaviour tests | Does it get obvious cases right ("terrible" is negative), and is it stable to typos? | With the evaluation gate | pytest on a small curated set |
| Contract / API tests | Does the service answer in the agreed format? | CI, against the built container | pytest + HTTP client |
| Smoke test | Is the deployed service alive and answering sensibly? | After every deploy, in test and in production | A scripted request in the pipeline |
| Load test | Does it meet latency and throughput targets? | Test environment, before the first release and after big changes | Locust or k6 |
| Acceptance test | Are the acceptance criteria met? | Test environment, with the product owner | Scripted where possible |
| Monitoring in production | Is it still good today? | Continuously | Azure Monitor, drift and quality dashboards |

Two rules keep this workable:

- **Fast tests early, slow tests late.** A PR gets an answer in minutes; the slow, expensive tests
  run after merge or nightly.
- **A fixed, versioned evaluation set that is never used for training**, refreshed deliberately
  with recent data. Without it, "the model got better" cannot be checked.

In this repository: unit tests on in-memory Spark data (`tests/`), row-count checks inside the
pipeline (`pipeline/run.py` asserts that a join cannot add rows), a time-based test split and a
model card (`reports/model_card.md`).

## 5. What should be automated

Rule of thumb: automate what is repeated and what is dangerous to forget; keep a person where a
judgement is needed.

**Automate:**

- Formatting, linting, tests and builds on every pull request.
- Building the image once and promoting the same image through the environments.
- Deployment to test on every merge; deployment to production by one click or one approval.
- Creation of environments (infrastructure as code).
- Data pipelines on a schedule or on arrival of data, with quality checks that stop bad runs.
- Training runs, including logging of code version, data version, parameters and metrics.
- The evaluation gate that compares a new model with the current one.
- Rollback: the previous image and model stay available and one command restores them.
- Monitoring and alerts: service errors and latency, pipeline failures and delays, input drift,
  quality on freshly labelled samples, and cost.
- Dependency and security updates (automatic PRs, image scanning).
- Reports that people read regularly, such as the data quality report here.

**Keep manual, on purpose:**

- Approval of a production release, by a named person who sees the evaluation table.
- Deciding that a model is good enough when metrics disagree.
- Reviewing labels and reading errors; it is the best source of ideas.
- Changes to what the product should do.

Automatic retraining deserves care: retraining can be automatic, promotion of the retrained model
should pass the same gate and, at first, the same human approval as any other change.

## 6. Dealing with silos

Silos appear between roles (data scientists, engineers, operations, business) and between people
("only Petr understands the pipeline"). What I do against them:

- **One team, one backlog, one repository for one product.** The data scientist and the engineer
  work on the same code base with the same definition of done, not in "notebooks" versus
  "production code".
- **A shared definition of done** that includes tests, documentation, monitoring and a deployed
  result. A model in a notebook is not done.
- **Pairing across roles on the seams.** The moment a model becomes a service is the classic
  hand-off. If the two people do it together once, both can do it next time.
- **Reviews across roles.** An engineer reviews a feature change, a data scientist reviews a
  pipeline change. Slower at first, and the cheapest training there is.
- **Decisions written down.** Short architecture decision records ("we split by time because...")
  mean knowledge is in the repository, not in one head. New colleagues read them instead of asking.
- **Rotate the unpopular work**: on-call, release duty, the data quality check. Whoever has been
  woken by a pipeline writes better pipelines.
- **Regular demo** to the business owner, showing real outputs and real errors, not slides. It
  keeps the team honest and the business involved.
- **A platform, not a gate.** If a platform or operations team exists, it provides paved roads
  (pipeline templates, a cluster, monitoring) that product teams use themselves, instead of a
  queue of tickets.
- **Watch the bus factor.** For every component, at least two people can change and deploy it.
  Where that is not true, it goes on the board as a risk.

## 7. Team and workflow

What has worked for me is a small, cross-functional team that owns a product end to end.

**Team (5-7 people):** a product owner who decides priorities and accepts results; two or three
people leaning to data science and ML; two leaning to data and software engineering; shared
platform support. Roles overlap on purpose. One person is the technical lead: keeps the
architecture coherent, not the only one who decides.

**Rhythm:**

- Two-week iterations with a short planning, a demo and a retrospective. Research work gets a
  time box and a question to answer ("can we reach 90 % recall? two days"), because it cannot be
  estimated like a feature.
- A short daily sync about blockers, not status.
- A weekly refinement where upcoming work is cut small and gets acceptance criteria.

**How a piece of work flows:**

1. A work item with a goal and acceptance criteria.
2. For anything non-trivial, a short written design first (intent, options, decision, open
   points), reviewed by one colleague. An hour of writing regularly saves days of building the
   wrong thing.
3. A short-lived branch, small pull requests, review within a day.
4. Merge, automatic deploy to test, check, release.
5. Look at the result in production two weeks later: did it do what we wanted?

**What I pay attention to as the project grows:**

- Lead time from commit to production, and how often a release has to be rolled back. If a release
  is rare and frightening, the pipeline needs work before the model does.
- The platform's lead times: access, service accounts and network changes often take longer than
  the code, so I ask for them first.
- "Good enough to learn from" beats "perfect and late": a simple model in production with
  monitoring teaches more than a better model in a notebook.

**AI assistants in the workflow.** I use coding agents daily, with rules: they work on a branch,
never on `main`; everything they produce goes through the same tests and human review; and I
commit only what I can explain. They are very good at scaffolding, tests and first drafts, and
they make the practices above cheaper, not optional.
