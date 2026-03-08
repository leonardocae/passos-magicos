"""
preprocessing.py
Funções de pré-processamento dos dados PEDE - Passos Mágicos.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

NUMERIC_FEATURES = [
    "Fase", "Idade 22", "INDE 22",
    "IAA", "IEG", "IPS", "IDA", "IPV",
    "Matem", "Portug", "anos_na_pm"
]
# IAN (Indicador de Adequação ao Nível) foi EXCLUÍDO:
# ele é derivado diretamente da mesma lógica que cria a variável target (Defas),
# portanto constitui data leakage. Rankings (Cg, Cf, Ct) também foram excluídos
# pois derivam do INDE e não estariam disponíveis num cenário de predição antecipada.

CATEGORICAL_FEATURES = ["Gênero", "Pedra 22"]

TARGET_COL = "target_defasagem"


def load_data(filepath: str) -> pd.DataFrame:
    """Carrega o dataset Excel."""
    return pd.read_excel(filepath)


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria coluna binária target_defasagem:
      1 = aluno em defasagem (Defas < 0)
      0 = aluno no nível ou adiantado (Defas >= 0)
    """
    df = df.copy()
    df[TARGET_COL] = (df["Defas"] < 0).astype(int)
    return df


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Preenche valores ausentes."""
    df = df.copy()
    # Numéricas: mediana
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())
    # Categóricas: moda
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


def encode_categoricals(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    """
    Codifica variáveis categóricas com LabelEncoder.
    Retorna (df_transformado, encoders_dict).
    """
    df = df.copy()
    if encoders is None:
        encoders = {}
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        df[col] = df[col].astype(str).str.strip()
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
        else:
            le = encoders[col]
            # Trata labels desconhecidos como -1
            df[col] = df[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    return df, encoders


def preprocess(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    """
    Pipeline de pré-processamento completo.
    Retorna (X, y, encoders).
    """
    df = create_target(df)
    df = fill_missing(df)
    df, encoders = encode_categoricals(df, encoders=encoders, fit=fit)

    feature_cols = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c in df.columns]
    X = df[feature_cols]
    y = df[TARGET_COL]
    return X, y, encoders
