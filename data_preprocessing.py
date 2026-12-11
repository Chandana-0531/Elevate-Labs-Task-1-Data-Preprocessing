# ==========================================
# ELEVATE LABS - AI & ML INTERNSHIP
# Task 1: Data Cleaning and Preprocessing
# ==========================================

# 1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Load the Titanic dataset
df = pd.read_csv("dataset/Titanic-Dataset.csv")

# 3. Display the first five rows
print("\nFirst Five Rows:")
print(df.head())

# 4. Display dataset information
print("\nDataset Information:")
print(df.info())

# 5. Check dataset shape
print("\nDataset Shape:")
print(df.shape)

# 6. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 7. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 8. Display statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 9. Check column data types
print("\nColumn Data Types:")
print(df.dtypes)


# ==========================================
# 10. HANDLE MISSING VALUES
# ==========================================

# Create a copy of the original dataset
df_cleaned = df.copy()

# Fill missing Age values with median
df_cleaned['Age'] = df_cleaned['Age'].fillna(
    df_cleaned['Age'].median()
)

# Fill missing Embarked values with mode
df_cleaned['Embarked'] = df_cleaned['Embarked'].fillna(
    df_cleaned['Embarked'].mode()[0]
)

# Drop Cabin column due to excessive missing values
df_cleaned.drop(columns=['Cabin'], inplace=True)

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df_cleaned.isnull().sum())

print("\nUpdated Dataset Shape:")
print(df_cleaned.shape)

# ==========================================
# 11. CATEGORICAL ENCODING
# ==========================================

# Label Encoding for Sex column
df_cleaned['Sex'] = df_cleaned['Sex'].map({
    'male': 1,
    'female': 0
})

# One-Hot Encoding for Embarked column
df_cleaned = pd.get_dummies(
    df_cleaned,
    columns=['Embarked'],
    dtype=int
)

# Display encoded dataset
print("\nDataset After Categorical Encoding:")
print(df_cleaned.head())

# Check updated data types
print("\nUpdated Data Types:")
print(df_cleaned.dtypes)

print("\nUpdated Dataset Shape:")
print(df_cleaned.shape)


# ==========================================
# 12. FEATURE SCALING
# ==========================================

from sklearn.preprocessing import StandardScaler

# Create a copy of the encoded dataset
df_scaled = df_cleaned.copy()

# Select numerical features for scaling
numerical_features = ['Age', 'SibSp', 'Parch', 'Fare']

# Initialize StandardScaler
scaler = StandardScaler()

# Apply standardization
df_scaled[numerical_features] = scaler.fit_transform(
    df_scaled[numerical_features]
)

# Display scaled data
print("\nDataset After Feature Scaling:")
print(df_scaled.head())

# Verify scaling
print("\nMean After Scaling:")
print(df_scaled[numerical_features].mean())

print("\nStandard Deviation After Scaling:")
print(df_scaled[numerical_features].std())

print("\nFinal Dataset Shape:")
print(df_scaled.shape)


# ==========================================
# 13. OUTLIER DETECTION USING BOXPLOTS
# ==========================================

# Select numerical features
outlier_features = ['Age', 'SibSp', 'Parch', 'Fare']

# Visualize outliers before removal
plt.figure(figsize=(12, 8))

for i, column in enumerate(outlier_features, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(y=df_cleaned[column])
    plt.title(f'Boxplot of {column}')

plt.tight_layout()
plt.savefig("boxplots_before_removal.png")
plt.show()


# ==========================================
# 14. OUTLIER REMOVAL USING IQR METHOD
# ==========================================

df_no_outliers = df_cleaned.copy()

# Apply IQR only to continuous numerical features
outlier_features = ['Age', 'Fare']

# Calculate bounds using the original cleaned data
bounds = {}

for column in outlier_features:
    Q1 = df_cleaned[column].quantile(0.25)
    Q3 = df_cleaned[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    bounds[column] = (lower_bound, upper_bound)

# Remove rows outside the original IQR bounds
for column, (lower, upper) in bounds.items():
    df_no_outliers = df_no_outliers[
        (df_no_outliers[column] >= lower) &
        (df_no_outliers[column] <= upper)
    ]

print("\nDataset Shape Before Outlier Removal:")
print(df_cleaned.shape)

print("\nDataset Shape After Outlier Removal:")
print(df_no_outliers.shape)

print("\nTotal Rows Removed:")
print(len(df_cleaned) - len(df_no_outliers))

# Visualize after removal
plt.figure(figsize=(12, 8))

for i, column in enumerate(
    ['Age', 'SibSp', 'Parch', 'Fare'], 1
):
    plt.subplot(2, 2, i)
    sns.boxplot(y=df_no_outliers[column])
    plt.title(f'{column} After Outlier Removal')

plt.tight_layout()
plt.savefig("boxplots_after_removal.png")
plt.show()


# ==========================================
# 15. FINAL DATASET AND EXPORT
# ==========================================

# Create final dataset from outlier-filtered data
df_final = df_no_outliers.copy()

# Apply standardization after outlier removal
final_scaler = StandardScaler()

numerical_features = ['Age', 'SibSp', 'Parch', 'Fare']

df_final[numerical_features] = final_scaler.fit_transform(
    df_final[numerical_features]
)

# Save the final preprocessed dataset
df_final.to_csv(
    "dataset/cleaned_titanic.csv",
    index=False
)

print("\nFinal Preprocessed Dataset:")
print(df_final.head())

print("\nFinal Dataset Shape:")
print(df_final.shape)

print("\nFinal Missing Values:")
print(df_final.isnull().sum().sum())

print("\nFinal Dataset Successfully Saved!")
