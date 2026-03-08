"""
evaluate.py
Funções de avaliação do modelo.
"""
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
)


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Avalia o modelo e retorna dict de métricas.
    Métrica principal: F1-score (macro), pois a distribuição de classes é
    desbalanceada — o F1 penaliza igualmente precision e recall,
    sendo mais confiável para colocar o modelo em produção.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "f1_macro": round(f1_score(y_test, y_pred, average="macro"), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "classification_report": classification_report(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return metrics


def print_metrics(metrics: dict):
    print("=" * 50)
    print(f"F1-Score (macro): {metrics['f1_macro']}")
    print(f"ROC-AUC:          {metrics['roc_auc']}")
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print("Confusion Matrix:")
    print(np.array(metrics["confusion_matrix"]))
    print("=" * 50)
