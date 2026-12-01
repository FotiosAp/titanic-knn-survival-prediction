# Titanic Survival Prediction (k-NN Classifier)

A machine learning classification project that predicts passenger survival on the Titanic using a **k-Nearest Neighbors (k-NN)** model tuned with **GridSearchCV**.

## Project Structure

```text
titanic-knn-survival-prediction/
├── main.py              # Data preprocessing, GridSearchCV tuning, model evaluation & visualization
├── titanic_data.csv     # Titanic passenger dataset
├── requirements.txt     # Required Python dependencies
└── .gitignore           # Ignored environment and cache files
```

## Features & Workflow

1. **Data Preprocessing:** Cleans and prepares the passenger dataset (`titanic_data.csv`), handling missing values, encoding categorical variables, and scaling numerical features.
2. **Hyperparameter Tuning:** Uses `GridSearchCV` with 5-fold cross-validation (`cv=5`) to find the optimal k-NN hyperparameters.
3. **Model Evaluation:** Evaluates the best estimator on the test set using **Accuracy** and a **Confusion Matrix**.
4. **Visualization:** Plots the confusion matrix using `matplotlib` and `seaborn`.

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/FotiosAp/titanic-knn-survival-prediction.git](https://github.com/FotiosAp/titanic-knn-survival-prediction.git)
   cd titanic-knn-survival-prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the script:**
   ```bash
   python main.py
   ```

## Technologies Used

- **Python 3**
- **pandas** & **NumPy** – Data manipulation and numerical operations
- **scikit-learn** – Preprocessing, k-NN classifier, `GridSearchCV`, and evaluation metrics
- **Matplotlib** & **Seaborn** – Confusion matrix visualization
