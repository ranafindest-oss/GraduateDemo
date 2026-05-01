# Customer Engagement Prediction Demo - Graduate Version

This package demonstrates a graduate-level machine learning workflow for customer engagement prediction.

## Files

- `customer_engagement.ipynb` - main notebook
- `src/customer_engagement_companies.csv` - repeatable CSV dataset with natural missing values
- `src/feature_engineering.py` - feature engineering logic
- `src/modeling.py` - preprocessing and model definitions
- `src/evaluation.py` - evaluation metrics
- `requirements.txt` - Python dependencies

## Run instructions

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start Jupyter:

```bash
jupyter notebook
```

4. Open `customer_engagement.ipynb` and run cells from top to bottom.

## Demo storyline

1. Load company data from CSV.
2. Perform EDA: missingness, distributions, skewness, correlations, feature separation.
3. Engineer model-friendly features.
4. Compare Logistic Regression, Random Forest, and XGBoost.
5. Evaluate using accuracy, F1, ROC AUC, PR AUC, and Precision@10%.
6. Show a deployment-style scoring example for a new company.
