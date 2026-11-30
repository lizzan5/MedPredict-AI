
import pandas as pd

# Load cleaned datasets
train_df = pd.read_csv("dataset/cleaned_training.csv")
test_df = pd.read_csv("dataset/cleaned_testing.csv")

# Separate features and target
X_train = train_df.drop(columns=["prognosis"])
y_train = train_df["prognosis"]

X_test = test_df.drop(columns=["prognosis"])
y_test = test_df["prognosis"]

# 1. Check feature consistency
if set(X_train.columns) != set(X_test.columns):
    raise ValueError("Feature columns do not match!")

X_test = X_test[X_train.columns]

print("Feature columns match: True")

# 2. Check binary values
print("\nValid binary training features:")
print(X_train.isin([0, 1]).all().all())

print("\nValid binary testing features:")
print(X_test.isin([0, 1]).all().all())

# 3. Check conflicting disease labels
features = X_train.columns.tolist()

conflicts = train_df.groupby(features)["prognosis"].nunique()

print("\nConflicting symptom patterns:")
print((conflicts > 1).sum())

# 4. Check data leakage
overlap = X_test.merge(
    X_train.drop_duplicates(),
    on=features,
    how="inner"
)

print("\nTotal testing records:", len(X_test))

print("Overlapping records:", len(overlap))

leakage_percentage = len(overlap) / len(X_test) * 100

print(f"Overlap percentage: {leakage_percentage:.2f}%")

# 5. Check unseen disease labels
unseen_diseases = set(y_test) - set(y_train)

print("\nUnseen diseases:", unseen_diseases)

# 6. Display dataset dimensions
print("\nX_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("\nX_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

print("\nData validation completed!")
