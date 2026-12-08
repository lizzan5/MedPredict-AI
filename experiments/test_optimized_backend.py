
import os
import sys

from pathlib import Path


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

TREE_COUNT = (
    int(sys.argv[1])
    if len(sys.argv) > 1
    else 75
)

if TREE_COUNT not in [25, 50, 75, 100, 150, 200]:
    raise ValueError("Invalid tree count")


# --------------------------------------------------
# 2. Environment configuration
# --------------------------------------------------

os.environ["PUBLIC_DEMO"] = "true"

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


# --------------------------------------------------
# 3. Locate experimental model
# --------------------------------------------------

candidate_path = (
    BASE_DIR
    / "experiments"
    / "outputs"
    / "random_forest_optimization"
    / f"random_forest_{TREE_COUNT}.pkl"
)

if not candidate_path.is_file():

    raise FileNotFoundError(candidate_path)


# --------------------------------------------------
# 4. Temporarily override model configuration
# --------------------------------------------------

from backend.config_v2 import MODEL_FILES

original_path = MODEL_FILES["Random Forest"]

MODEL_FILES["Random Forest"] = candidate_path


# --------------------------------------------------
# 5. Display experiment information
# --------------------------------------------------

print("=" * 65)
print("MEDPREDICT AI - OPTIMIZED BACKEND TEST")
print("=" * 65)

print("Process ID:", os.getpid())

print("Random Forest trees:", TREE_COUNT)

print("Original model:", original_path)

print("Experimental model:", candidate_path)

print("Public demo: ENABLED")

print("Ensemble components:", len(MODEL_FILES))

print("Original production model preserved.")

print("=" * 65)


# --------------------------------------------------
# 6. Start complete FastAPI backend
# --------------------------------------------------

from backend.main import app

import uvicorn

if __name__ == "__main__":

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        workers=1,
        reload=False
    )
