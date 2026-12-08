
import os
import sys
import time
import gc
import ctypes
import joblib
import numpy as np

from pathlib import Path
from ctypes import wintypes
from scipy.sparse import csr_matrix


BASE_DIR = Path(__file__).resolve().parent.parent

MODE = sys.argv[1] if len(sys.argv) > 1 else "compressed"

if MODE not in ("compressed", "mmap"):
    raise ValueError("Use compressed or mmap")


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

    # Define Windows API argument and return types
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD
    ]

    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    process_handle = kernel32.GetCurrentProcess()

    success = psapi.GetProcessMemoryInfo(
        process_handle,
        ctypes.byref(counters),
        counters.cb
    )

    if not success:
        raise ctypes.WinError()

    return (
        counters.WorkingSetSize / (1024 ** 2),
        counters.PeakWorkingSetSize / (1024 ** 2)
    )



def print_memory(stage):

    current, peak = memory_usage()

    print(f"\n{stage}")
    print(f"Current RAM: {current:.2f} MiB")
    print(f"Peak RAM:    {peak:.2f} MiB")


if MODE == "compressed":

    path = (
        BASE_DIR
        / "backend"
        / "assets_v2"
        / "models"
        / "random_forest.pkl"
    )

    mmap_mode = None

else:

    path = (
        BASE_DIR
        / "experiments"
        / "outputs"
        / "memory_test"
        / "random_forest_uncompressed.pkl"
    )

    mmap_mode = "r"


print("=" * 60)
print("MEDPREDICT AI - MEMORY BENCHMARK")
print("=" * 60)

print("Mode:", MODE)
print("Process ID:", os.getpid())

print_memory("1. BEFORE MODEL LOADING")

start = time.perf_counter()

model = joblib.load(
    path,
    mmap_mode=mmap_mode
)

loading_time = time.perf_counter() - start

model.n_jobs = 1
model.verbose = 0

print_memory("2. AFTER MODEL LOADING")

print(f"Loading time: {loading_time:.3f} seconds")

rng = np.random.default_rng(42)

X = csr_matrix(
    rng.integers(
        0,
        2,
        size=(1, model.n_features_in_)
    ).astype(np.float32)
)

start = time.perf_counter()

for _ in range(20):
    probabilities = model.predict_proba(X)

prediction_time = (
    time.perf_counter() - start
) / 20

print_memory("3. AFTER 20 PREDICTIONS")

print(
    f"Average prediction time: "
    f"{prediction_time * 1000:.2f} ms"
)

del model
gc.collect()

print_memory("4. AFTER MODEL RELEASE")

print("\n" + "=" * 60)
print("BENCHMARK COMPLETED")
print("=" * 60)
