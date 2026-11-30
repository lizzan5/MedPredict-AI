
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_training.csv")

# Set visualization style
sns.set_theme(style="whitegrid")

# Separate symptoms and disease labels
X = df.drop(columns=["prognosis"])
y = df["prognosis"]

# 1. Basic statistics
print("Dataset shape:", df.shape)
print("\nDataset statistics:")
print(X.describe())

# 2. Disease distribution
plt.figure(figsize=(12, 10))

sns.countplot(
    data=df,
    y="prognosis",
    order=y.value_counts().index
)

plt.title("Disease Distribution")
plt.xlabel("Number of Records")
plt.ylabel("Disease")
plt.tight_layout()
plt.savefig("visualizations/disease_distribution.png")
plt.show()

# 3. Top 15 most frequent symptoms
top_symptoms = X.sum().sort_values(
    ascending=False
).head(15)

plt.figure(figsize=(12, 7))

sns.barplot(
    x=top_symptoms.values,
    y=top_symptoms.index
)

plt.title("Top 15 Most Frequent Symptoms")
plt.xlabel("Frequency")
plt.ylabel("Symptoms")
plt.tight_layout()
plt.savefig("visualizations/top_symptoms.png")
plt.show()

# 4. Symptom correlation heatmap
selected_symptoms = top_symptoms.index

correlation = X[selected_symptoms].corr()

plt.figure(figsize=(12, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Symptom Correlation Heatmap")
plt.tight_layout()
plt.savefig("visualizations/correlation.png")
plt.show()

# 5. Number of symptoms per record
symptom_count = X.sum(axis=1)

plt.figure(figsize=(10, 6))

sns.histplot(symptom_count, discrete=True)

plt.title("Number of Symptoms per Record")
plt.xlabel("Number of Symptoms")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("visualizations/symptom_count.png")
plt.show()

# 6. Check class imbalance
print("\nDisease distribution:")
print(y.value_counts())

print("\nMinimum records per disease:")
print(y.value_counts().min())

print("\nMaximum records per disease:")
print(y.value_counts().max())

print("\nEDA completed successfully!")
