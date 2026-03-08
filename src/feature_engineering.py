"""
feature_engineering.py
Engenharia de features para o modelo de defasagem escolar.
"""
import pandas as pd
import numpy as np


def add_years_in_pm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula há quantos anos o aluno está na Passos Mágicos.
    Referência: ano base 2024.
    """
    df = df.copy()
    df["anos_na_pm"] = 2024 - df["Ano ingresso"].fillna(2024)
    return df


def add_pedra_encoded(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria versão ordinal da pedra (classificação INDE):
    Quartzo=1, Ágata=2, Ametista=3, Topázio=4
    """
    mapa = {"Quartzo": 1, "Ágata": 2, "Ametista": 3, "Topázio": 4}
    df = df.copy()
    for col in ["Pedra 20", "Pedra 21", "Pedra 22"]:
        if col in df.columns:
            new_col = col.replace(" ", "_").lower() + "_ord"
            df[new_col] = df[col].map(mapa).fillna(0).astype(int)
    return df


def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica todas as transformações de engenharia de features."""
    df = add_years_in_pm(df)
    df = add_pedra_encoded(df)
    return df
