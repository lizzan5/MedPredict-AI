
import joblib
import numpy as np

from pathlib import Path
from scipy.sparse import csr_matrix

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE = (
    BASE_DIR
    / "backend"
    / "assets_v2"
    / "models"
    / "random_forest.pkl"
)

DESTINATION = (
    BASE_DIR
    / "experiments"
    / "outputs"
    / "memory_test"
    / "random_forest_uncompressed.pkl"
)

DESTINATION.parent.mkdir(
    parents=True,
    exist_ok=True
)

print("=" * 60)
print("MEDPREDICT AI - MODEL STORAGE OPTIMIZATION")
print("=" * 60)

# Load original model
print("\nLoading original Random Forest...")

model = joblib.load(SOURCE)

print("Trees:", len(model.estimators_))
print("Features:", model.n_features_in_)

# Generate reproducible test inputs
rng = np.random.default_rng(42)

X = csr_matrix(
    rng.integers(
        0, 2,
        size=(20, model.n_features_in_)
    ).astype(np.float32)
)

original_predictions = model.predict(X)
original_probabilities = model.predict_proba(X)

# Save without compression
print("\nSaving uncompressed model...")

joblib.dump(
    model,
    DESTINATION,
    compress=0
)

del model

# Test memory-mapped loading
print("\nTesting memory-mapped loading...")

optimized_model = joblib.load(
    DESTINATION,
    mmap_mode="r"
)

optimized_predictions = optimized_model.predict(X)
optimized_probabilities = optimized_model.predict_proba(X)

# Verify prediction consistency
np.testing.assert_array_equal(
    original_predictions,
    optimized_predictions
)

np.testing.assert_allclose(
    original_probabilities,
    optimized_probabilities,
    rtol=1e-7,
    atol=1e-9
)

# Compare file sizes
original_size = SOURCE.stat().st_size / (1024 ** 2)

optimized_size = (
    DESTINATION.stat().st_size / (1024 ** 2)
)

print("\n" + "=" * 60)
print("OPTIMIZATION SUMMARY")
print("=" * 60)

print(f"Original file size: {original_size:.2f} MiB")
print(f"Uncompressed size: {optimized_size:.2f} MiB")

print("Memory-mapped loading: PASSED")
print("Prediction consistency: PASSED")
print("Probability consistency: PASSED")

print("\nOriginal model preserved.")
print("No model retraining performed.")
print("Runtime memory savings not yet measured.")

print("=" * 60)
