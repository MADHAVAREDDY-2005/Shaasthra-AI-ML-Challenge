

---

# Shaastra Techathon AI ML Challenge 2: Temperature Prediction

## 📌 Project Overview

This repository contains a complete machine learning regression pipeline developed for the **Shaastra Techathon AI ML Challenge 2**. The primary objective is to accurately predict the average temperature (`TAVG`) based on historical weather metrics and geospatial data points.

The project demonstrates an end-to-end approach to building predictive models, featuring advanced feature engineering, robust data preprocessing, automated hyperparameter tuning, and a weighted ensemble methodology to minimize Mean Absolute Error (MAE).

## 📊 Dataset

The dataset consists of weather and location metrics provided in two files:

* `train.csv`: Training data containing historical weather features, locations (A, B, C), and the target variable `TAVG`.
* `test.csv`: Testing data used for final model inference and submission.

## 🛠️ Pipeline Architecture

### 1. Feature Engineering

To extract maximum signal from the raw data, several derived features were created:

* **Temporal Dynamics:** Decomposed the `DATE` column into `MONTH`, `DAY`, `DAY_OF_YEAR`, and `WEEK_OF_YEAR`.
* **Cyclical Time:** Applied sine and cosine transformations to `DAY_OF_YEAR` to capture the continuous, cyclical nature of time.
* **Geospatial Distances:** Calculated the Euclidean distances between the central observation point and three distinct locations (A, B, and C).
* **Cross-Location Interactions:** Generated interaction features between maximum/minimum temperatures and precipitation across different locations (e.g., `TMAX_A` * `PRCP_B`).

### 2. Data Preprocessing

A `scikit-learn` Pipeline was utilized to ensure clean and consistent data transformations without data leakage:

* **Imputation:** Filled missing numeric values using the mean strategy (`SimpleImputer`).
* **Polynomial Features:** Generated 2nd-degree polynomial and interaction features to capture non-linear relationships.
* **Standardization:** Scaled all features to a mean of 0 and variance of 1 (`StandardScaler`) to optimize model convergence.

### 3. Modeling & Hyperparameter Tuning

Two powerful tree-based ensemble models were utilized. Hyperparameter tuning was automated using **Optuna** (Bayesian Optimization via TPESampler) over 250 trials to find the optimal configurations for minimizing MAE:

* **Gradient Boosting Regressor (GBR)**
* **Extra Trees Regressor (ET)**

### 4. Ensemble Strategy

Instead of selecting a single best model, the final predictions were generated using a **Weighted Average Ensemble**. Weights were assigned based on the inverse of each model's MAE on the validation set, giving slightly more influence to the more accurate model.

## 🚀 Results (Validation Set)

* **Gradient Boosting Regressor MAE:** ~1.265
* **Extra Trees Regressor MAE:** ~1.328
* **Final Approach:** Inverse-MAE Weighted Ensemble

## 💻 Tech Stack

* **Language:** Python 3.10
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-learn (Pipelines, Imputers, Scalers, Ensembles)
* **Optimization:** Optuna

## ⚙️ How to Run

1. Clone this repository to your local machine.
2. Ensure you have the required dependencies installed (`pip install pandas numpy scikit-learn optuna`).
3. Place `train.csv` and `test.csv` in the root directory (or update the file paths in the script).
4. Run the Jupyter Notebook or Python script to execute the pipeline, train the models, and generate the final `submission_weighted__10.csv` file.

---
