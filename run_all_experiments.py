"""
Master experiment runner.

Loads OHLC data once and passes it to each experiment, avoiding repeated
API calls.  Experiments 5 and 6 are simulation-only and need no data.
Results are written to results/.
"""

import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(__file__))

from data.data_loader import load_all_assets, load_ohlc_massive

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FROM_DATE_EXP1 = "2000-01-01"
TO_DATE_EXP1   = "2015-04-30"
FROM_DATE_MAIN = "2005-04-19"
TO_DATE_MAIN   = "2015-04-22"


def run_exp1() -> None:
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 1: Volatility Estimator Comparison")
    print("=" * 70)
    try:
        from exp.exp_1_volatility_comparison import run_exp1 as _run
        _run()
    except Exception as exc:
        warnings.warn(f"[runner] EXP1 failed: {exc}")
        import traceback; traceback.print_exc()


def run_exp2(asset_data: dict) -> None:
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 2: GK Roughness Scaling")
    print("=" * 70)
    try:
        from exp.exp_2_roughness_scaling_gk import run_exp2 as _run
        _run(asset_data=asset_data)
    except Exception as exc:
        warnings.warn(f"[runner] EXP2 failed: {exc}")
        import traceback; traceback.print_exc()


def run_exp3(asset_data: dict) -> None:
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 3: Parkinson Roughness Scaling")
    print("=" * 70)
    try:
        from exp.exp_3_roughness_scaling_parkinson import run_exp3 as _run
        _run(asset_data=asset_data)
    except Exception as exc:
        warnings.warn(f"[runner] EXP3 failed: {exc}")
        import traceback; traceback.print_exc()


def run_exp4() -> None:
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 4: Distributional Check")
    print("=" * 70)
    try:
        from exp.exp_4_distributional_check import run_exp4 as _run
        _run()
    except Exception as exc:
        warnings.warn(f"[runner] EXP4 failed: {exc}")
        import traceback; traceback.print_exc()


def run_exp5() -> None:
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 5: RFSV Simulation Validation")
    print("=" * 70)
    try:
        from exp.exp_5_rfsv_simulation import run_exp5 as _run
        _run()
    except Exception as exc:
        warnings.warn(f"[runner] EXP5 failed: {exc}")
        import traceback; traceback.print_exc()


def run_exp6() -> None:
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 6: FSV vs RFSV Discrimination")
    print("=" * 70)
    try:
        from exp.exp_6_fsv_vs_rfsv import run_exp6 as _run
        _run()
    except Exception as exc:
        warnings.warn(f"[runner] EXP6 failed: {exc}")
        import traceback; traceback.print_exc()


def run_exp7(asset_data: dict) -> None:
    print("\n" + "=" * 70)
    print("RUNNING EXPERIMENT 7: Forecasting RFSV vs Benchmarks")
    print("=" * 70)
    try:
        from exp.exp_7_forecasting import run_exp7 as _run
        _run(asset_data=asset_data)
    except Exception as exc:
        warnings.warn(f"[runner] EXP7 failed: {exc}")
        import traceback; traceback.print_exc()


def main():
    t0 = time.time()

    # ------------------------------------------------------------------ #
    # EXP 5 & 6: pure simulation, no data loading
    # ------------------------------------------------------------------ #
    run_exp5()
    run_exp6()

    # ------------------------------------------------------------------ #
    # Load SPY for EXP 1  (Jan 2000 – Apr 2015)
    # ------------------------------------------------------------------ #
    print("\n[runner] Loading SPY OHLC 2000-2015 for Exp 1 ...")
    # exp_1 loads its own data internally; just let it run
    run_exp1()

    # ------------------------------------------------------------------ #
    # Load 16-asset panel for EXP 2, 3, 4, 7 (April 2005 – April 2015)
    # ------------------------------------------------------------------ #
    print("\n[runner] Loading 16-asset OHLC panel (Apr 2005 – Apr 2015) ...")
    asset_data = load_all_assets(FROM_DATE_MAIN, TO_DATE_MAIN)
    if not asset_data:
        warnings.warn("[runner] No asset data loaded – EXP 2/3/7 will be skipped.")
    else:
        print(f"[runner] Loaded {len(asset_data)} assets.")

    # EXP 4: loads SP100 internally (but SPY data was already pulled for
    # exp_1; exp_4 uses its own FROM_DATE/TO_DATE so let it load fresh)
    run_exp4()

    # EXP 2, 3, 7 share the asset_data panel
    run_exp2(asset_data)
    run_exp3(asset_data)
    run_exp7(asset_data)

    elapsed = time.time() - t0
    print(f"\n[runner] All experiments complete in {elapsed/60:.1f} min.")
    print(f"[runner] Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
