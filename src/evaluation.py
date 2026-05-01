import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

def precision_at_k(y_true, scores, k=0.10):
    n_top = max(1, int(len(scores) * k))
    top_idx = np.argsort(scores)[::-1][:n_top]
    return pd.Series(y_true).iloc[top_idx].mean()

def summarize_predictions(y_true, pred, proba):
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "ROC AUC": roc_auc_score(y_true, proba),
        "PR AUC": average_precision_score(y_true, proba),
        "Precision@10%": precision_at_k(y_true, proba, 0.10),
    }
