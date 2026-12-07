
import json
import time
import threading
import statistics

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import requests
import numpy as np
import pandas as pd
import psutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_URL = "http://127.0.0.1:8000"

PORT = 8000

TIMEOUT = 60

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = (
    BASE_DIR
    / "experiments"
    / "outputs"
    / "backend_benchmark"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SAMPLE_REQUEST = {
    "age": 25,
    "sex": "M",
    "evidences": {
        "E_91": True,
        "E_201": True,
        "E_97": True,
        "E_59": 4,
        "E_55": ["V_89", "V_108"]
    },
    "top_k": 5
}

EMPTY_REQUEST = {
    "age": 25,
    "sex": "M",
    "evidences": {}
}

all_results = []

summary_results = []

resource_samples = []

thread_local = threading.local()

reference_signature = None


# --------------------------------------------------
# 2. Find the backend server process
# --------------------------------------------------

def find_server_process():

    candidates = []

    for connection in psutil.net_connections(
        kind="tcp"
    ):

        if (
            connection.status == psutil.CONN_LISTEN
            and connection.laddr
            and connection.laddr.port == PORT
            and connection.pid
        ):

            try:

                process = psutil.Process(
                    connection.pid
                )

                candidates.append(process)

            except (
                psutil.NoSuchProcess,
                psutil.AccessDenied
            ):

                continue

    if not candidates:

        raise RuntimeError(
            "Unable to locate backend process."
        )

    # Uvicorn reload mode may have a parent
    # process and a separate server process.

    processes = {}

    for process in candidates:

        processes[process.pid] = process

        try:

            for child in process.children(
                recursive=True
            ):

                processes[child.pid] = child

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):

            pass

    python_processes = []

    for process in processes.values():

        try:

            if "python" in process.name().lower():

                python_processes.append(process)

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):

            pass

    if not python_processes:

        python_processes = list(
            processes.values()
        )

    return max(
        python_processes,
        key=lambda process:
            process.memory_info().rss
    )


# --------------------------------------------------
# 3. Process resource measurements
# --------------------------------------------------

def get_resources(process):

    return {
        "pid": process.pid,

        "memory_mb": (
            process.memory_info().rss
            / 1024 ** 2
        ),

        "cpu_percent": process.cpu_percent(
            interval=None
        ),

        "threads": process.num_threads()
    }


def monitor_resources(process, stop_event):

    process.cpu_percent(interval=None)

    start = time.perf_counter()

    while not stop_event.wait(0.2):

        try:

            sample = get_resources(process)

            sample["elapsed_seconds"] = (
                time.perf_counter() - start
            )

            resource_samples.append(sample)

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):

            break


# --------------------------------------------------
# 4. HTTP session management
# --------------------------------------------------

def get_session():

    if not hasattr(thread_local, "session"):

        thread_local.session = requests.Session()

    return thread_local.session


# --------------------------------------------------
# 5. Stable prediction signature
# --------------------------------------------------

def prediction_signature(data):

    return json.dumps(
        {
            "status": data.get("status"),

            "prediction": data.get("prediction"),

            "top_predictions":
                data.get("top_predictions"),

            "display_predictions":
                data.get("display_predictions"),

            "uncertainty_assessment":
                data.get("uncertainty_assessment")
        },
        sort_keys=True
    )


# --------------------------------------------------
# 6. Execute one HTTP request
# --------------------------------------------------

def execute_request(
    test_name,
    method,
    endpoint,
    payload=None,
    expected_prediction_status=None
):

    start = time.perf_counter()

    result = {
        "test": test_name,
        "endpoint": endpoint,
        "status_code": None,
        "success": False,
        "latency_ms": None,
        "inference_time_ms": None,
        "prediction_status": None,
        "consistent": None,
        "error": None
    }

    try:

        response = get_session().request(

            method=method,

            url=f"{BASE_URL}{endpoint}",

            json=payload,

            timeout=TIMEOUT
        )

        result["status_code"] = (
            response.status_code
        )

        response.raise_for_status()

        data = response.json()

        result["inference_time_ms"] = (
            data.get("inference_time_ms")
        )

        result["prediction_status"] = (
            data.get("status")
        )

        if expected_prediction_status:

            if (
                data.get("status")
                != expected_prediction_status
            ):

                raise ValueError(
                    "Unexpected prediction status."
                )

            if (
                data.get("display_predictions")
                is not False
                or data.get("prediction") is not None
                or data.get("top_predictions") != []
            ):

                raise ValueError(
                    "Withheld prediction was exposed."
                )

        if (
            endpoint == "/api/v2/predict"
            and expected_prediction_status
            == "uncertain"
        ):

            if data.get("inference_performed") is not True:

                raise ValueError(
                    "Expected inference was not performed."
                )

            result["consistent"] = (
                prediction_signature(data)
                == reference_signature
            )

            if not result["consistent"]:

                raise ValueError(
                    "Inconsistent prediction response."
                )

        result["success"] = True

    except Exception as error:

        result["error"] = str(error)

    result["latency_ms"] = (
        time.perf_counter() - start
    ) * 1000

    return result


# --------------------------------------------------
# 7. Run benchmark group
# --------------------------------------------------

def run_benchmark(
    name,
    method,
    endpoint,
    request_count,
    workers=1,
    payload=None,
    expected_prediction_status=None
):

    print("\n" + "-" * 60)

    print(name)

    print("-" * 60)

    print("Requests:", request_count)

    print("Concurrent workers:", workers)

    start = time.perf_counter()

    def task(index):

        return execute_request(
            name,
            method,
            endpoint,
            payload,
            expected_prediction_status
        )

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        results = list(
            executor.map(
                task,
                range(request_count)
            )
        )

    duration = time.perf_counter() - start

    all_results.extend(results)

    successful = [
        result
        for result in results
        if result["success"]
    ]

    failed = request_count - len(successful)

    latencies = [
        result["latency_ms"]
        for result in successful
    ]

    inference_times = [
        result["inference_time_ms"]
        for result in successful
        if result["inference_time_ms"] is not None
    ]

    summary = {

        "Test": name,

        "Requests": request_count,

        "Workers": workers,

        "Successful": len(successful),

        "Failed": failed,

        "Success Rate": (
            len(successful) / request_count
        ),

        "Duration (s)": duration,

        "Throughput (requests/s)": (
            len(successful) / duration
        ),

        "Mean Latency (ms)": (
            statistics.mean(latencies)
            if latencies else None
        ),

        "Minimum Latency (ms)": (
            min(latencies)
            if latencies else None
        ),

        "Maximum Latency (ms)": (
            max(latencies)
            if latencies else None
        ),

        "P50 Latency (ms)": (
            float(np.percentile(latencies, 50))
            if latencies else None
        ),

        "P95 Latency (ms)": (
            float(np.percentile(latencies, 95))
            if latencies else None
        ),

        "P99 Latency (ms)": (
            float(np.percentile(latencies, 99))
            if latencies else None
        ),

        "Mean Inference (ms)": (
            statistics.mean(inference_times)
            if inference_times else None
        )
    }

    summary_results.append(summary)

    print("Successful:", len(successful))

    print("Failed:", failed)

    print(
        f"Success rate: "
        f'{summary["Success Rate"]:.2%}'
    )

    print(
        f"Throughput: "
        f'{summary["Throughput (requests/s)"]:.3f}'
        " requests/sec"
    )

    if latencies:

        for key in [
            "Mean Latency (ms)",
            "Minimum Latency (ms)",
            "Maximum Latency (ms)",
            "P50 Latency (ms)",
            "P95 Latency (ms)",
            "P99 Latency (ms)",
            "Mean Inference (ms)"
        ]:

            if summary[key] is not None:

                print(
                    f"{key}: {summary[key]:.3f}"
                )

    if failed:

        print("\nRequest failures:")

        for result in results:

            if not result["success"]:

                print(result["error"])

    return summary


# --------------------------------------------------
# 8. Generate benchmark visualizations
# --------------------------------------------------

def generate_plots(summary_df, resources_df):

    prediction_df = summary_df[
        summary_df["Test"].str.startswith(
            "Prediction"
        )
    ].copy()

    # Plot 1: Endpoint latency

    plt.figure(figsize=(11, 6))

    plt.barh(
        summary_df["Test"],
        summary_df["Mean Latency (ms)"],
        color="#0d9488"
    )

    plt.xlabel("Mean latency (ms)")

    plt.title("MedPredict AI V2 - API Latency")

    plt.gca().invert_yaxis()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "api_latency.png",
        dpi=150
    )

    plt.close()

    # Plot 2: Concurrent throughput

    plt.figure(figsize=(9, 5))

    plt.plot(
        prediction_df["Workers"],
        prediction_df["Throughput (requests/s)"],
        marker="o",
        linewidth=2,
        color="#0d9488"
    )

    plt.xticks([1, 2, 4, 8])

    plt.xlabel("Concurrent workers")

    plt.ylabel("Successful requests per second")

    plt.title("Concurrent Prediction Throughput")

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "concurrent_throughput.png",
        dpi=150
    )

    plt.close()

    # Plot 3: Concurrent latency percentiles

    plt.figure(figsize=(9, 5))

    for column in [
        "P50 Latency (ms)",
        "P95 Latency (ms)",
        "P99 Latency (ms)"
    ]:

        plt.plot(
            prediction_df["Workers"],
            prediction_df[column],
            marker="o",
            label=column
        )

    plt.xticks([1, 2, 4, 8])

    plt.xlabel("Concurrent workers")

    plt.ylabel("Latency (ms)")

    plt.title("Prediction Latency Percentiles")

    plt.legend()

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "latency_percentiles.png",
        dpi=150
    )

    plt.close()

    if not resources_df.empty:

        # Plot 4: Memory usage

        plt.figure(figsize=(10, 5))

        plt.plot(
            resources_df["elapsed_seconds"],
            resources_df["memory_mb"],
            color="#0d9488"
        )

        plt.xlabel("Elapsed time (seconds)")

        plt.ylabel("Process RSS memory (MiB)")

        plt.title("Backend Memory Consumption")

        plt.grid(alpha=0.2)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "memory_usage.png",
            dpi=150
        )

        plt.close()

        # Plot 5: CPU usage

        plt.figure(figsize=(10, 5))

        plt.plot(
            resources_df["elapsed_seconds"],
            resources_df["cpu_percent"],
            color="#2563eb"
        )

        plt.xlabel("Elapsed time (seconds)")

        plt.ylabel("Process CPU usage (%)")

        plt.title("Backend CPU Utilization")

        plt.grid(alpha=0.2)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "cpu_usage.png",
            dpi=150
        )

        plt.close()


# --------------------------------------------------
# 9. Main benchmark
# --------------------------------------------------

def main():

    global reference_signature

    print("=" * 60)

    print("MEDPREDICT AI V2 - BACKEND BENCHMARK")

    print("=" * 60)

    # ----------------------------------------------
    # Server readiness
    # ----------------------------------------------

    print("\n1. SERVER READINESS")

    response = requests.get(
        f"{BASE_URL}/api/v2/health",
        timeout=TIMEOUT
    )

    response.raise_for_status()

    health = response.json()

    assert health["status"] == "ready"

    assert health["loaded_models"] == 5

    print("Server: READY")

    print("Loaded models:", health["loaded_models"])

    # ----------------------------------------------
    # Warm-up
    # ----------------------------------------------

    print("\n2. WARM-UP REQUESTS")

    for index in range(5):

        response = requests.post(
            f"{BASE_URL}/api/v2/predict",
            json=SAMPLE_REQUEST,
            timeout=TIMEOUT
        )

        response.raise_for_status()

        data = response.json()

        assert data["status"] == "uncertain"

        signature = prediction_signature(data)

        if reference_signature is None:

            reference_signature = signature

        assert signature == reference_signature

        print(f"Warm-up {index + 1}/5: PASSED")

    # ----------------------------------------------
    # System information
    # ----------------------------------------------

    print("\n3. SYSTEM INFORMATION")

    process = find_server_process()

    initial_resources = get_resources(process)

    logical_cpus = psutil.cpu_count(
        logical=True
    )

    total_ram_gb = (
        psutil.virtual_memory().total
        / 1024 ** 3
    )

    print("Backend PID:", process.pid)

    print("Logical CPUs:", logical_cpus)

    print(f"Total RAM: {total_ram_gb:.2f} GiB")

    print(
        "Initial backend memory:",
        f'{initial_resources["memory_mb"]:.2f} MiB'
    )

    # ----------------------------------------------
    # Start resource monitoring
    # ----------------------------------------------

    stop_event = threading.Event()

    monitor = threading.Thread(
        target=monitor_resources,
        args=(process, stop_event),
        daemon=True
    )

    monitor.start()

    benchmark_start = time.perf_counter()

    try:

        print("\n4. ENDPOINT PERFORMANCE TESTS")

        run_benchmark(
            "Health endpoint",
            "GET",
            "/api/v2/health",
            20
        )

        run_benchmark(
            "Evidence catalog",
            "GET",
            "/api/v2/evidences",
            20
        )

        run_benchmark(
            "Insufficient evidence",
            "POST",
            "/api/v2/predict",
            30,
            payload=EMPTY_REQUEST,
            expected_prediction_status=(
                "insufficient_evidence"
            )
        )

        print("\n5. SEQUENTIAL PREDICTION TEST")

        run_benchmark(
            "Prediction - 1 worker",
            "POST",
            "/api/v2/predict",
            50,
            workers=1,
            payload=SAMPLE_REQUEST,
            expected_prediction_status="uncertain"
        )

        print("\n6. CONCURRENT PREDICTION TESTS")

        for workers in [2, 4, 8]:

            run_benchmark(
                f"Prediction - {workers} workers",
                "POST",
                "/api/v2/predict",
                30,
                workers=workers,
                payload=SAMPLE_REQUEST,
                expected_prediction_status="uncertain"
            )

    finally:

        stop_event.set()

        monitor.join(timeout=5)

    total_duration = (
        time.perf_counter() - benchmark_start
    )

    final_resources = get_resources(process)

    # ----------------------------------------------
    # Resource analysis
    # ----------------------------------------------

    print("\n7. RESOURCE CONSUMPTION")

    resources_df = pd.DataFrame(resource_samples)

    memory_values = [
        initial_resources["memory_mb"],
        final_resources["memory_mb"]
    ]

    if not resources_df.empty:

        memory_values.extend(
            resources_df["memory_mb"].tolist()
        )

    peak_memory = max(memory_values)

    mean_cpu = (
        float(resources_df["cpu_percent"].mean())
        if not resources_df.empty else None
    )

    peak_cpu = (
        float(resources_df["cpu_percent"].max())
        if not resources_df.empty else None
    )

    print(
        "Initial memory:",
        f'{initial_resources["memory_mb"]:.2f} MiB'
    )

    print(
        "Final memory:",
        f'{final_resources["memory_mb"]:.2f} MiB'
    )

    print(
        "Peak sampled memory:",
        f"{peak_memory:.2f} MiB"
    )

    if mean_cpu is not None:

        print(f"Average CPU usage: {mean_cpu:.2f}%")

        print(f"Peak CPU usage: {peak_cpu:.2f}%")

    # ----------------------------------------------
    # Save benchmark results
    # ----------------------------------------------

    print("\n8. SAVING BENCHMARK RESULTS")

    summary_df = pd.DataFrame(summary_results)

    requests_df = pd.DataFrame(all_results)

    summary_df.to_csv(
        OUTPUT_DIR / "benchmark_summary.csv",
        index=False
    )

    requests_df.to_csv(
        OUTPUT_DIR / "request_results.csv",
        index=False
    )

    resources_df.to_csv(
        OUTPUT_DIR / "resource_usage.csv",
        index=False
    )

    successful = sum(
        result["success"]
        for result in all_results
    )

    failed = len(all_results) - successful

    report = {

        "model_version": "2.0.0",

        "environment": "Local development",

        "backend_pid": process.pid,

        "logical_cpus": logical_cpus,

        "total_ram_gib": total_ram_gb,

        "warmup_requests": 5,

        "benchmark_requests": len(all_results),

        "successful_requests": successful,

        "failed_requests": failed,

        "success_rate": (
            successful / len(all_results)
        ),

        "duration_seconds": total_duration,

        "initial_memory_mib":
            initial_resources["memory_mb"],

        "final_memory_mib":
            final_resources["memory_mb"],

        "peak_sampled_memory_mib": peak_memory,

        "average_cpu_percent": mean_cpu,

        "peak_cpu_percent": peak_cpu,

        "benchmark_groups": summary_results
    }

    with open(
        OUTPUT_DIR / "benchmark_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False
        )

    generate_plots(
        summary_df,
        resources_df
    )

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    print("\n" + "=" * 60)

    print("FINAL BACKEND BENCHMARK SUMMARY")

    print("=" * 60)

    print(
        summary_df[
            [
                "Test",
                "Requests",
                "Failed",
                "Mean Latency (ms)",
                "P95 Latency (ms)",
                "Throughput (requests/s)"
            ]
        ].to_string(index=False)
    )

    print("\nTotal benchmark requests:", len(all_results))

    print("Successful requests:", successful)

    print("Failed requests:", failed)

    print(
        f"Success rate: "
        f"{successful / len(all_results):.2%}"
    )

    print(
        f"Peak sampled backend memory: "
        f"{peak_memory:.2f} MiB"
    )

    print(
        f"Total benchmark time: "
        f"{total_duration:.3f} seconds"
    )

    print("\nResults saved to:")

    print(OUTPUT_DIR)

    print("\n" + "=" * 60)

    if failed == 0:

        print("BACKEND PERFORMANCE TESTS COMPLETED")

    else:

        print("BENCHMARK COMPLETED WITH FAILURES")

    print("=" * 60)

    if failed:

        raise SystemExit(1)


if __name__ == "__main__":

    main()
