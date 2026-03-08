"""
train.py
Pipeline completo de treinamento do modelo preditivo de defasagem escolar.
Uso: python src/train.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_engineering import apply_feature_engineering
from preprocessing import load_data, preprocess
from evaluate import evaluate_model, print_metrics
from utils import save_artifacts, setup_logging

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data",
                         "BASE_DE_DADOS_PEDE_2024_-_DATATHON.xlsx")


def train(data_path: str = DATA_PATH):
    logger = setup_logging()
    logger.info("Iniciando pipeline de treinamento")

    # 1. Carregar dados
    df = load_data(data_path)
    logger.info(f"Dataset carregado: {df.shape}")

    # 2. Feature engineering
    df = apply_feature_engineering(df)
    logger.info("Feature engineering aplicada")

    # 3. Pré-processamento
    X, y, encoders = preprocess(df, fit=True)
    logger.info(f"Features: {list(X.columns)}")
    logger.info(f"Distribuição do target:\n{y.value_counts()}")

    # 4. Split treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info(f"Treino: {X_train.shape}, Teste: {X_test.shape}")

    # 5. Treinamento — RandomForest com balanceamento de classes
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    logger.info("Modelo treinado")

    # 6. Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="f1_macro")
    logger.info(f"CV F1-macro (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 7. Avaliação no conjunto de teste
    metrics = evaluate_model(model, X_test, y_test)
    print_metrics(metrics)
    logger.info(f"F1-macro teste: {metrics['f1_macro']} | ROC-AUC: {metrics['roc_auc']}")

    # 8. Salvar artefatos
    save_artifacts(model, encoders)
    logger.info("Artefatos salvos com sucesso")

    return model, encoders, metrics


if __name__ == "__main__":
    train()
