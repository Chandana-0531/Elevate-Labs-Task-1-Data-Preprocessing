# Task 1: Data Cleaning and Preprocessing

## Internship
Elevate Labs – AI & ML Internship

## Objective
To learn how to clean and prepare raw data for Machine Learning by performing data exploration, handling missing values, categorical encoding, feature scaling, and outlier detection.

## Dataset
Titanic Dataset (Kaggle)

- Original records: 891
- Original columns: 12
- Final records: 721
- Final columns: 13

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Tasks Performed

1. **Data Exploration:** Loaded the Titanic dataset and examined its structure, data types, missing values, and duplicate records.

2. **Missing Value Treatment:**
   - Filled missing Age values using median.
   - Filled missing Embarked values using mode.
   - Removed the Cabin column due to excessive missing values.

3. **Categorical Encoding:**
   - Applied label encoding to the Sex column.
   - Applied one-hot encoding to the Embarked column.

4. **Feature Scaling:** Applied StandardScaler to numerical features.

5. **Outlier Detection:** Visualized outliers using boxplots and applied the IQR method to Age and Fare.

## Results

- Original dataset: 891 rows and 12 columns.
- Final dataset: 721 rows and 13 columns.
- Missing values in final dataset: 0.
- Duplicate records in original dataset: 0.
- Generated before-and-after outlier visualization plots.

## Project Files

- `data_preprocessing.py` – Main Python implementation.
- `dataset/Titanic-Dataset.csv` – Original dataset.
- `dataset/cleaned_titanic.csv` – Final preprocessed dataset.
- `boxplots_before_removal.png` – Original outlier visualizations.
- `boxplots_after_removal.png` – Visualizations after outlier filtering.

## Conclusion

Successfully performed data cleaning and preprocessing on the Titanic dataset using Python libraries. The final processed dataset is saved as a CSV file and is ready for further analysis or machine learning experimentation.