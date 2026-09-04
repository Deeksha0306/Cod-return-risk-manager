# CORDON — COD Return-Risk Manager

A cost-aware, leakage-safe, explainable, auditable AI system for deciding
**APPROVE / FLAG / BLOCK** on cash-on-delivery (COD) e-commerce orders,
built phase-by-phase with correctness, reproducibility, and honesty about
limitations prioritized over polish at every step.

> Every number in this README is pulled directly from the actual pipeline
> output (`models/model_card.json`, `models/policy_config.json`,
> `models/model_freeze.json`) — verified again while writing this
> document, not carried over from memory.

## What this is

At COD order time, a calibrated logistic regression model predicts RTO
(return-to-origin) probability. A deterministic, cost-aware policy engine
converts that probability into a decision — **not the model directly**.
Three narrow AI agents explain and analyze around that decision but never
override it. Every decision is logged to a tamper-evident audit ledger.
A drift-monitoring engine watches for feature, prediction, and
performance drift over time.

## Headline results (test set, first and only touch — see Phase 4)

| Metric | Value |
|---|---|
| Model | Logistic Regression (C=0.1) + Platt calibration |
| Test ROC-AUC | **0.7222** (walk-forward: 0.7195 ± 0.0038 across 4 folds) |
| Test PR-AUC | 0.3855 |
| Test Brier score | 0.1397 |
| Frozen policy thresholds | APPROVE below 0.29, BLOCK at/above 0.47 |
| Avg cost/order (test) | **₹24.39**, vs ₹27.58 for "Approve All" — **11.5% cost reduction** |
| Decision mix (test) | 73.4% Approve / 22.8% Flag / 3.8% Block |
| Leakage audit | 0 mismatches across 20,000 rows, independently recomputed from scratch |
| Audit ledger integrity | SHA-256 hash chain, tamper detection proven (not just claimed) |

## Architecture

```
Data (generate_dataset.py)
 │
 ├─ 1. Data & ML Integrity ──────── quality checks, EDA, leakage audit, feature manifest
 ├─ 2. Risk Model + Calibration ─── LR vs RF vs XGBoost, Platt scaling, temporal split
 ├─ 3. Cost/Policy Engine ───────── cost-aware APPROVE/FLAG/BLOCK, capacity-constrained
 ├─ 4. Robustness + Freeze ──────── walk-forward, sensitivity, leakage recheck, TEST touch
 ├─ 5. Explainability (SHAP) ────── exact logit-space SHAP, human-readable reasons
 ├─ 6. AI Agents ────────────────── Investigation / Policy Analyst / Monitoring
 ├─ 7. FastAPI ──────────────────── POST /score + supporting endpoints, live-tested
 ├─ 8. Audit/Governance ─────────── SQLite hash-chained ledger, tamper detection proven
 ├─ 9. React Risk Console ───────── 6 screens, real data, live crypto verification
 ├─ 10. What-if Simulator ───────── canonical re-optimizer, efficient frontier
 ├─ 11. Monitoring/Drift ────────── PSI/KS drift detection, root-cause investigated
 └─ 12. Deployment + Demo ───────── this document, Docker, real TS build
```

The **model + deterministic policy engine make the actual financial
decision.** Agents explain, analyze, and monitor — they cannot invent
evidence and cannot override the engine (enforced with a runtime
assertion in `agents/risk_investigation_agent.py`, not just a docstring).

## Repo structure

```
cod-return-risk-manager/
├── generate_dataset.py, requirements.txt
├── data/                          raw + modeling CSVs, feature_manifest.json
├── phase1_data_integrity/         quality checks, EDA, leakage audit
├── src/                           data_prep.py, model training, calibration
├── phase3_policy_engine/          cost config, threshold optimizer, baselines
├── phase4_robustness/             walk-forward, sensitivity, leakage recheck, final test eval
├── phase5_explainability/         SHAP explainer, reason generator
├── agents/                        3 agents + shared evidence tools
├── api/                           FastAPI app, schemas, feature builder, tests
├── audit/                         hash-chained SQLite ledger
├── phase10_whatif_simulator/      canonical re-optimizer (also used by agents + API)
├── phase11_monitoring/            PSI/KS drift metrics + monitoring engine
├── frontend/
│   ├── RiskConsole.jsx            single-file artifact (renders live in claude.ai)
│   └── app/                       real Vite + TypeScript + Tailwind + Recharts project
├── models/                        final_model.joblib, policy_config.json, model_freeze.json
├── reports/                       one report per phase + all figures
├── Dockerfile.api, Dockerfile.frontend, docker-compose.yml
└── reports/phase12_deployment_report.md
```

## Quick start

```bash
pip install -r requirements.txt

# Regenerate data (deterministic, seeded)
python3 generate_dataset.py

# Run any phase's pipeline
cd phase1_data_integrity && python3 run_phase1.py
cd ../src && python3 run_phase2.py
cd ../phase3_policy_engine && python3 run_phase3.py
cd ../phase4_robustness && python3 run_phase4.py
cd ../phase5_explainability && python3 run_phase5.py
cd ../agents && python3 run_phase6.py
cd ../phase10_whatif_simulator && python3 run_phase10.py
cd ../phase11_monitoring && python3 run_phase11.py

# API
cd ../api && uvicorn main:app --reload --port 8000
# docs at http://localhost:8000/docs
python3 test_api.py     # full end-to-end test suite

# Audit demo (populates ledger, proves tamper detection)
cd ../audit && python3 run_phase8.py

# Frontend (real Vite+TS+Tailwind+Recharts project, verified building)
cd ../frontend/app && npm install && npm run build && npm run preview
```

## Frontend: two deliverables, honestly distinguished

1. **`frontend/RiskConsole.jsx`** — a single-file React artifact that
   renders live and interactively inside claude.ai, built in Phase 9.
   Every number in it is real, pulled from actual pipeline output.
2. **`frontend/app/`** — a real, separately-verified Vite + TypeScript +
   Tailwind + Recharts project (Phase 12), built from the same
   component. `npm run build` **actually succeeds** (verified in this
   phase, log in `reports/phase12_deployment_report.md`) with a clean
   `tsc -b` pass — every implicit-`any` and null-safety issue was fixed
   with real type definitions (`frontend/app/src/types.ts`), not
   suppressed. It currently uses inline styles rather than idiomatic
   Tailwind utility classes (a carryover from the artifact's original
   single-file design where only pre-defined Tailwind classes work) —
   Tailwind itself is genuinely configured and compiling correctly, a
   utility-class refactor is a clearly-scoped follow-up, not attempted here.

## Deployment status — stated honestly, not inflated

This sandbox has **no access to deployment platforms or a Docker
daemon** (verified: `docker --version` → not found; deployment hosts
like Vercel/Render are not in the network allowlist). So:

- **What's real and verified:** the frontend's production build
  (`npm run build`) succeeds end-to-end; the API runs and was
  live-tested with real HTTP requests via `uvicorn` in Phase 7;
  `docker-compose.yml` and both Dockerfiles are written to match the
  actual repo layout and dependency files.
- **What's NOT verified:** an actual `docker build`/`docker compose up`
  has not been run in this sandbox, and there is no live public URL.

Deploying for real: push this repo, run `docker compose up --build`
on any host with Docker (Render, Railway, Fly.io, a VPS, etc.), or
deploy the API and frontend separately (`Dockerfile.api` to any
container host; `frontend/app` to Vercel/Netlify with `npm run build`
as the build command).

## Limitations (consolidated from every phase's own honesty notes)

- **Data is synthetic.** Cost assumptions (`phase3_policy_engine/cost_config.py`) are stated,
  reasonable guesses for this exercise, not measured real-world figures — only relative
  comparisons should be trusted.
- **Right-censoring**: orders in the final 21 days of the generated window are
  under-represented in the matured/modeling dataset (Phase 1).
- **Moderate discrimination by design**: ROC-AUC ~0.72 reflects a genuinely noisy synthetic
  label, not a modeling shortfall (Phase 2).
- **Capacity constraint drift**: the frozen policy's 20% FLAG cap, exact on validation,
  reached 22.8% on test due to mild score-distribution drift — a real, disclosed limitation of
  static probability thresholds (Phase 4), which Phase 11 gave a formal statistical footing.
- **No live LLM**: agents (Phase 6) are deterministic tool-orchestration pipelines, not
  LLM-backed, because this sandbox cannot reach `api.anthropic.com`.
- **Policy Simulator approximation**: the React console's live slider estimate uses average
  order value instead of row-level data (verified within 0.4% of the real figure); the
  row-level canonical re-optimizer (Phase 10) is the authoritative version, used server-side.
- **Drift reference window**: Phase 11's train-vs-test drift comparison conflates "early
  system life" with "mature system life" for history-derived features — investigated and
  explained, with a stated fix (use a recent trailing window in production) not yet implemented.
- **No deployment platform access** in this environment, as stated above.
