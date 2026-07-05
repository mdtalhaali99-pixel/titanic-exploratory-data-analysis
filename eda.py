import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/train.csv")

# Show basic info
print("Shape:", df.shape)
print(df.head())

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# 🔥 FIXED: Survival count plot
plt.figure()
sns.countplot(x="Survived", data=df)
plt.title("Survival Count (0 = Not Survived, 1 = Survived)")
plt.show()

# Gender vs survival (FIXED)
plt.figure()
sns.barplot(x="Sex", y="Survived", data=df)
plt.title("Gender vs Survival Rate")
plt.show()

# Age distribution
plt.figure()
sns.histplot(df["Age"].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

# EXTRA CHECK (IMPORTANT)
print("\nSurvival counts:")
print(df["Survived"].value_counts())