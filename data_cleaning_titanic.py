
"""
Titanic Dataset - Data Cleaning & Preprocessing
Author: Amit
Objective:
Clean and preprocess the Titanic dataset by handling missing values,
encoding categorical variables, treating outliers, and scaling features
to prepare the dataset for Machine Learning.
"""

# ===============================
# 1. Import Required Libraries
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ===============================
# 2. Load Dataset
# ===============================

df = pd.read_csv("Titanic-Dataset.csv")

print("Initial Dataset Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())

# ===============================
# 3. Drop Irrelevant Columns
# ===============================

df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True)

# ===============================
# 4. Handle Missing Values
# ===============================

# Age → Median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Embarked → Mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

print("\nMissing Values After Treatment:")
print(df.isnull().sum())

# ===============================
# 5. Encode Categorical Features
# ===============================

# Encode Sex (Binary)
le = LabelEncoder()
df['Sex'] = le.fit_transform(df['Sex'])

# One-Hot Encode Embarked
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# ===============================
# 6. Outlier Detection (Fare)
# ===============================

plt.figure()
plt.boxplot(df['Fare'])
plt.title("Boxplot of Fare")
plt.show()

Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1

df = df[(df['Fare'] >= Q1 - 1.5 * IQR) &
        (df['Fare'] <= Q3 + 1.5 * IQR)]

# ===============================
# 7. Feature Scaling
# ===============================

y = df['Survived']
X = df.drop('Survived', axis=1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X = pd.DataFrame(X_scaled, columns=X.columns)

# ===============================
# 8. Final Cleaned Dataset
# ===============================

final_df = pd.concat([X, y.reset_index(drop=True)], axis=1)

print("\nFinal Cleaned Dataset Preview:")
print(final_df.head())

# Save cleaned dataset
final_df.to_csv("titanic_cleaned.csv", index=False)

print("\nData cleaning completed successfully.")
