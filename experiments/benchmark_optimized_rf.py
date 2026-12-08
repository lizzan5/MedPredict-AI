
import os
import sys
import gc
import time
import json
import ctypes
import subprocess

from pathlib import Path
from ctypes import wintypes


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = (
    BASE_DIR
    / "experiments"
    / "outputs"
    / "random_forest_optimization"
)

TREE_COUNTS = [200, 150, 100, 75, 50, 25]

MEMORY_TARGET = 400
RENDER_LIMIT = 512


# --------------------------------------------------
# 2. Windows memory measurement
# --------------------------------------------------

class ProcessMemoryCounters(ctypes.Structure):

    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t)
    ]


def memory_usage():

    counters = ProcessMemoryCounters()

    counters.cb = ctypes.sizeof(counters)

    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi

    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD
    ]

    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    success = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb
    )

    if not success:
        raise ctypes.WinError()

    return (
        counters.WorkingSetSize / (1024 ** 2),
        counters.PeakWorkingSetSize / (1024 ** 2)
    )


# --------------------------------------------------
# 3. Individual model benchmark
# --------------------------------------------------

def benchmark(tree_count):

    import joblib
    import numpy as np

    from scipy.sparse import csr_matrix

    model_path = (
        OUTPUT_DIR
        / f"random_forest_{tree_count}.pkl"
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    before_ram, _ = memory_usage()

    start = time.perf_counter()

    model = joblib.load(model_path)

    loading_time = time.perf_counter() - start

    model.n_jobs = 1
    model.verbose = 0

    assert len(model.estimators_) == tree_count

    loaded_ram, loading_peak = memory_usage()

    # Reproducible synthetic benchmark input

    rng = np.random.default_rng(42)

    X = csr_matrix(
        rng.integers(
            0,
            2,
            size=(1, model.n_features_in_)
        ).astype(np.float32)
    )

    # Warm-up prediction

    model.predict_proba(X)

    # Measure repeated predictions

    start = time.perf_counter()

    for _ in range(50):
        probabilities = model.predict_proba(X)

    prediction_time = (
        time.perf_counter() - start
    ) / 50

    inference_ram, inference_peak = memory_usage()

    assert probabilities.shape == (1, 49)

    assert np.isclose(
        probabilities.sum(),
        1.0
    )

    del model

    gc.collect()

    released_ram, final_peak = memory_usage()

    result = {
        "trees": tree_count,

        "model_size_mib": round(
            model_path.stat().st_size / (1024 ** 2),
            2
        ),

        "before_ram_mib": round(
            before_ram, 2
        ),

        "loaded_ram_mib": round(
            loaded_ram, 2
        ),

        "loading_peak_mib": round(
            loading_peak, 2
        ),

        "inference_ram_mib": round(
            inference_ram, 2
        ),

        "peak_ram_mib": round(
            final_peak, 2
        ),

        "released_ram_mib": round(
            released_ram, 2
        ),

        "loading_seconds": round(
            loading_time, 3
        ),

        "prediction_ms": round(
            prediction_time * 1000, 2
        )
    }

    print(json.dumps(result))


# --------------------------------------------------
# 4. Run isolated benchmark processes
# --------------------------------------------------

def run_all_benchmarks():

    print("=" * 70)
    print("MEDPREDICT AI - OPTIMIZED RF MEMORY BENCHMARK")
    print("=" * 70)

    results = []

    environment = os.environ.copy()

    environment["OMP_NUM_THREADS"] = "1"
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"

    for tree_count in TREE_COUNTS:

        print(
            f"\nBenchmarking {tree_count} trees...",
            flush=True
        )

        process = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(tree_count)
            ],
            capture_output=True,
            text=True,
            env=environment
        )

        if process.returncode != 0:

            print(process.stderr)

            raise RuntimeError(
                f"Benchmark failed: {tree_count} trees"
            )

        result = json.loads(
            process.stdout.strip().splitlines()[-1]
        )

        results.append(result)

        print(
            f"Model size: "
            f"{result['model_size_mib']:.2f} MiB"
        )

        print(
            f"Loaded RAM: "
            f"{result['loaded_ram_mib']:.2f} MiB"
        )

        print(
            f"Peak RAM: "
            f"{result['peak_ram_mib']:.2f} MiB"
        )

        print(
            f"Loading time: "
            f"{result['loading_seconds']:.3f} s"
        )

        print(
            f"Prediction time: "
            f"{result['prediction_ms']:.2f} ms"
        )

        if result["peak_ram_mib"] < MEMORY_TARGET:

            print("RF memory target: PASSED")

        elif result["peak_ram_mib"] < RENDER_LIMIT:

            print("RF memory target: LIMITED HEADROOM")

        else:

            print("RF memory target: FAILED")


    # --------------------------------------------------
    # 5. Save final results
    # --------------------------------------------------

    import pandas as pd

    comparison = pd.DataFrame(results)

    baseline_peak = comparison.loc[
        comparison["trees"] == 200,
        "peak_ram_mib"
    ].iloc[0]

    comparison["peak_reduction_pct"] = (
        (baseline_peak - comparison["peak_ram_mib"])
        / baseline_peak
        * 100
    ).round(2)

    comparison.to_csv(
        OUTPUT_DIR / "memory_benchmark_results.csv",
        index=False
    )

    with open(
        OUTPUT_DIR / "memory_benchmark_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            comparison.to_dict(orient="records"),
            file,
            indent=4
        )

    columns = [
        "trees",
        "model_size_mib",
        "loaded_ram_mib",
        "peak_ram_mib",
        "loading_seconds",
        "prediction_ms",
        "peak_reduction_pct"
    ]

    print("\n" + "=" * 70)
    print("FINAL MEMORY BENCHMARK RESULTS")
    print("=" * 70)

    print(
        comparison[columns].to_string(index=False)
    )

    print("\nResults saved to:", OUTPUT_DIR)

    print("\nOriginal production model preserved.")
    print("All candidates tested in separate processes.")
    print("Full backend memory testing still required.")

    print("\n" + "=" * 70)
    print("MEMORY BENCHMARK COMPLETED")
    print("=" * 70)


# --------------------------------------------------
# 6. Entry point
# --------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) > 1:

        benchmark(int(sys.argv[1]))

    else:

        run_all_benchmarks()
