import pandas as pd

train_df = pd.read_csv("dataset/Training.csv")
test_df = pd.read_csv("dataset/Testing.csv")

print("Before cleaning:", train_df.shape)

train_df = train_df.dropna(axis=1, how="all")
test_df = test_df.dropna(axis=1, how="all")

train_df["prognosis"] = train_df["prognosis"].str.strip()
test_df["prognosis"] = test_df["prognosis"].str.strip()

train_df = train_df.drop_duplicates().reset_index(drop=True)
test_df = test_df.drop_duplicates().reset_index(drop=True)

print("After cleaning:", train_df.shape)
print("Missing values:", train_df.isnull().sum().sum())
print("Duplicate records:", train_df.duplicated().sum())
print("Number of diseases:", train_df["prognosis"].nunique())

train_df.to_csv("dataset/cleaned_training.csv", index=False)
test_df.to_csv("dataset/cleaned_testing.csv", index=False)

print("Data cleaning completed successfully!")
