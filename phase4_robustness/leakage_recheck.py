import os
import re
import subprocess
import sys

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO_ROOT, "phase1_data_integrity"))

FILES_MUST_NOT_TOUCH_TEST = [
    "src/train_models.py",
    "phase3_policy_engine/threshold_optimizer.py",
    "phase3_policy_engine/baselines.py",
    "phase3_policy_engine/policy_engine.py",
    "phase3_policy_engine/cost_config.py",
    "phase3_policy_engine/run_phase3.py",
    "phase4_robustness/walk_forward.py",
    "phase4_robustness/sensitivity_analysis.py",
]
FILES_EXPECTED_TO_TOUCH_TEST = [
    "src/calibrate.py",              # Phase 2's documented one-time model-metric test touch
    "src/run_phase2.py",
]
# data_prep.py legitimately DEFINES X_test/y_test as part of the temporal split — that's its
# job, not a leakage risk in itself. The actual risk is whether some OTHER file uses X_test as
# an input to a decision (model choice, hyperparameter, threshold). It's tracked separately
# here rather than lumped into either bucket above, so the check stays honest about what it's
# actually verifying.
FILE_THAT_DEFINES_THE_SPLIT = "src/data_prep.py"


def static_test_isolation_check(verbose=True):
    results = []
    pattern = re.compile(r"\bX_test\b|\by_test\b")

    for rel_path in FILES_MUST_NOT_TOUCH_TEST:
        full_path = os.path.join(REPO_ROOT, rel_path)
        if not os.path.exists(full_path):
            results.append({"file": rel_path, "status": "SKIP", "detail": "file not found"})
            continue
        with open(full_path) as f:
            content = f.read()
        matches = pattern.findall(content)
        status = "PASS" if not matches else "FAIL"
        results.append({"file": rel_path, "status": status,
                         "detail": f"{len(matches)} references to X_test/y_test found (expected 0)"})
        if verbose:
            print(f"[{status}] {rel_path}: {len(matches)} test-set references")

    full_path = os.path.join(REPO_ROOT, FILE_THAT_DEFINES_THE_SPLIT)
    if os.path.exists(full_path):
        with open(full_path) as f:
            content = f.read()
        matches = pattern.findall(content)
        results.append({"file": FILE_THAT_DEFINES_THE_SPLIT, "status": "INFO",
                         "detail": f"{len(matches)} references — expected and fine, this file DEFINES the "
                                   f"train/val/test split (that's its job); it does not use test data to "
                                   f"make any modeling or threshold decision"})
        if verbose:
            print(f"[INFO] {FILE_THAT_DEFINES_THE_SPLIT}: {len(matches)} references "
                  f"(expected — this file defines the split, doesn't decide anything from it)")

    for rel_path in FILES_EXPECTED_TO_TOUCH_TEST:
        full_path = os.path.join(REPO_ROOT, rel_path)
        if not os.path.exists(full_path):
            continue
        with open(full_path) as f:
            content = f.read()
        matches = pattern.findall(content)
        status = "PASS" if matches else "WARN"
        results.append({"file": rel_path, "status": status,
                         "detail": f"{len(matches)} references found (expected >0, this file's job is to evaluate on test)"})
        if verbose:
            print(f"[{status}] {rel_path}: {len(matches)} test-set references (expected, this is the documented touch point)")

    return results


def rerun_phase1_leakage_audit(verbose=True):
    import leakage_audit
    results, assoc = leakage_audit.run(verbose=verbose)
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    return {"results": results, "association_ranking": assoc, "n_fail": n_fail}


def run(verbose=True):
    if verbose:
        print("--- Static code check: test-set isolation ---")
    static_results = static_test_isolation_check(verbose=verbose)

    if verbose:
        print("\n--- Re-running Phase 1 leakage audit on current data ---")
    audit_results = rerun_phase1_leakage_audit(verbose=verbose)

    static_fail = sum(1 for r in static_results if r["status"] == "FAIL")
    overall_pass = static_fail == 0 and audit_results["n_fail"] == 0

    return {
        "static_code_check": static_results,
        "leakage_audit_rerun": audit_results,
        "overall_pass": overall_pass,
    }


if __name__ == "__main__":
    out = run()
    print(f"\nOverall leakage recheck: {'PASS' if out['overall_pass'] else 'FAIL'}")