# CORDON — COD Return-Risk Manager

CORDON estimates the probability that a cash-on-delivery (COD) order will return to origin (RTO). A calibrated logistic regression model produces the risk score, and a cost-aware policy assigns **APPROVE**, **FLAG**, or **BLOCK**. The FastAPI service returns the score, decision, and contributing factors. A React console supports policy analysis, monitoring, and audit review.

**On the synthetic test set, CORDON reduced simulated cost per order by 11.5% versus approving every order.** The frozen policy flagged 22.8% of test orders against a 20% review-capacity target.

**[Live Demo](https://cordon-frontend.onrender.com/)**

![CORDON dashboard showing a live order-scoring result](docs/images/cordon-dashboard.png)

## Run locally

### API on Windows Command Prompt

Use a Python environment and run these commands from a fresh clone. The setup and API smoke test were verified on Windows with an existing Conda environment.

```cmd
git clone https://github.com/Deeksha0306/Cod-return-risk-manager.git
cd Cod-return-risk-manager
python -m pip install -r requirements.txt
if not exist data mkdir data
cd data
python ..\generate_dataset.py
cd ..
python phase1_data_integrity\run_phase1.py
python src\run_phase2.py
python phase3_policy_engine\run_phase3.py
cmd /d /c "set PYTHONPATH=%CD%&& python phase4_robustness\run_phase4.py"
python -m uvicorn api.main:app
```

The generator writes both CSVs to its working directory. Phases 1–4 prepare the feature manifest, train and calibrate the model, set policy thresholds, and write the freeze manifest. The Phase 4 command adds the repository root to Python's import path for that run.

Leave Uvicorn running and open the [health endpoint](http://localhost:8000/health). The response should include `"status": "ok"`.

### Score a sample order

Open [Swagger UI](http://localhost:8000/docs), expand **POST /score**, select **Try it out**, and execute this request:

```json
{
  "category": "Fashion",
  "coupon_used": true,
  "customer_id": "CUST01393",
  "delivery_pincode": "PIN0377",
  "device_type": "Mobile",
  "discount_percent": 13.3,
  "item_count": 1,
  "order_timestamp": "2025-05-09T21:26:59",
  "order_value": 543.16,
  "pincode_tier": "Metro"
}
```

The verified request returned **HTTP 200**, a risk score of **0.3346**, and a **FLAG** decision. The score falls between the frozen thresholds of 0.29 and 0.47. The response also includes expected costs, computed features, and factors affecting the score.

### React console

With the API running, open another terminal at the repository root. Use Node.js 22.

```cmd
cd frontend\app
npm ci
npm run dev
```

Open the URL printed by Vite. Run `npm run build` to type-check and create a production bundle. [Frontend CI](.github/workflows/frontend-ci.yml) runs `npm ci` and `npm run build` on pull requests.

## Evaluation

The model was trained on a temporal split of synthetic data. Phase 4 evaluates the frozen model and policy on the held-out test set.

| Metric | Result |
| --- | --- |
| Model | Logistic regression (C=0.1) with Platt calibration |
| Test ROC-AUC | 0.7222 |
| Test PR-AUC | 0.3855 |
| Test Brier score | 0.1397 |
| Walk-forward ROC-AUC | 0.7195 ± 0.0038 across four folds (mean ± standard deviation) |
| Policy thresholds | APPROVE below 0.29, FLAG from 0.29 to below 0.47, BLOCK at 0.47 or higher |
| Simulated average cost per test order | ₹24.39 vs. ₹27.58 for approve-all |
| Test decision mix | 73.4% APPROVE, 22.8% FLAG, 3.8% BLOCK |
| Point-in-time feature audit | Zero recomputation mismatches across 20,000 synthetic rows |

## Architecture and repository guide

| Component | Location | Role |
| --- | --- | --- |
| Synthetic data and integrity | `generate_dataset.py`, `phase1_data_integrity/` | Seeded data generation, quality checks, point-in-time leakage audit, feature manifest |
| Risk model | `src/` | Temporal split, model comparison, and probability calibration |
| Cost-aware policy | `phase3_policy_engine/` | Expected costs, threshold optimization, and approve-all baseline |
| Robustness and freeze | `phase4_robustness/` | Walk-forward validation, sensitivity analysis, leakage recheck, final test evaluation |
| Explanations | `phase5_explainability/` | Logit-space SHAP contributions and readable reasons |
| Analysis agents | `agents/` | Deterministic investigation, policy analysis, and monitoring workflows with read access to decision evidence |
| API | `api/` | FastAPI scoring, request validation, feature assembly, and API checks |
| Governance | `audit/` | SQLite audit ledger with a SHA-256 hash chain and a tamper-detection demo |
| Risk console | `frontend/app/` | Vite, React, TypeScript, Tailwind, and Recharts application |
| Single-file console | `frontend/RiskConsole.jsx` | Earlier interactive React artifact |
| What-if simulation | `phase10_whatif_simulator/` | Row-level threshold re-optimization |
| Drift monitoring | `phase11_monitoring/` | Feature, prediction, and performance monitoring with PSI and KS metrics |

The policy has final decision authority. The investigation agent checks that the decision remains intact with a runtime assertion. The local pipeline writes data to `data/`, model and policy artifacts to `models/`, and phase outputs to `reports/`.

## Deployment status

The API and frontend have been verified locally, and the frontend has a pull-request build check. The local commands above are the verified demo path. Docker-based deployment is a follow-up.

## Limitations

- **Synthetic data and costs.** Cost assumptions are defined in `phase3_policy_engine/cost_config.py`. Savings are simulated and depend on those assumptions.
- **Right-censoring.** Orders from the final 21 days are underrepresented among orders with known outcomes.
- **Model discrimination.** Test ROC-AUC is approximately 0.72 on the noisy synthetic labels.
- **Review capacity.** Score-distribution drift pushed the test FLAG rate to 22.8%, above the 20% target used for policy tuning.
- **Agent scope.** Investigation, policy analysis, and monitoring use deterministic tool orchestration.
- **Simulator approximation.** The console slider estimates costs using average order value. The server-side optimizer uses row-level data.
- **Monitoring reference window.** The train-versus-test comparison mixes early and mature customer histories. A recent trailing reference window is a follow-up.