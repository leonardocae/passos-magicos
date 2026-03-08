"""
test_pipeline.py
Testes unitários da pipeline — Passos Mágicos.
Cobertura: preprocessing, feature_engineering, evaluate, utils.
"""
import sys
import os
import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import create_target, fill_missing, encode_categoricals, preprocess, TARGET_COL
from feature_engineering import add_years_in_pm, add_pedra_encoded, apply_feature_engineering
from evaluate import evaluate_model


# ─── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "RA": ["RA-1", "RA-2", "RA-3", "RA-4", "RA-5"],
        "Fase": [3, 4, 5, 2, 3],
        "Turma": ["A", "B", "A", "C", "B"],
        "Nome": ["Aluno A", "Aluno B", "Aluno C", "Aluno D", "Aluno E"],
        "Ano nasc": [2008, 2007, 2009, 2010, 2008],
        "Idade 22": [14, 15, 13, 12, 14],
        "Gênero": ["M", "F", "M", "F", "M"],
        "Ano ingresso": [2018, 2016, 2020, 2019, 2017],
        "Instituição de ensino": ["Escola A", "Escola B", "Escola A", "Escola C", "Escola B"],
        "Pedra 20": ["Ágata", np.nan, "Quartzo", np.nan, "Ametista"],
        "Pedra 21": ["Ágata", "Quartzo", np.nan, "Ágata", "Ametista"],
        "Pedra 22": ["Ágata", "Quartzo", "Ametista", "Ágata", "Topázio"],
        "INDE 22": [6.5, 5.2, 7.8, 6.1, 8.5],
        "Cg": [10, 30, 5, 20, 3],
        "Cf": [5, 15, 2, 10, 1],
        "Ct": [3, 8, 1, 5, 1],
        "Nº Av": [3, 3, 3, 3, 3],
        "Avaliador1": ["Prof A", "Prof B", "Prof A", "Prof B", "Prof A"],
        "Rec Av1": ["Reavaliar", "Avançar", "Reavaliar", "Avançar", "Manter"],
        "Avaliador2": ["Prof C", "Prof D", "Prof C", "Prof D", "Prof C"],
        "Rec Av2": ["Reavaliar", "Avançar", "Reavaliar", "Avançar", "Manter"],
        "Avaliador3": [np.nan, np.nan, np.nan, np.nan, np.nan],
        "Rec Av3": [np.nan, np.nan, np.nan, np.nan, np.nan],
        "Avaliador4": [np.nan, np.nan, np.nan, np.nan, np.nan],
        "Rec Av4": [np.nan, np.nan, np.nan, np.nan, np.nan],
        "IAA": [7.0, 6.5, 8.0, 6.0, 9.0],
        "IEG": [6.8, 5.5, 7.5, 6.2, 8.8],
        "IPS": [7.2, 6.0, 7.8, 6.5, 8.5],
        "Rec Psicologia": ["Atenção", "Normal", "Normal", "Atenção", "Normal"],
        "IDA": [6.0, 5.0, 7.5, 5.5, 8.5],
        "Matem": [6.0, 5.5, 7.0, 5.0, 9.0],
        "Portug": [6.5, 5.0, 7.5, 6.0, 8.5],
        "Inglês": [np.nan, np.nan, 7.0, np.nan, 8.0],
        "Indicado": ["Não", "Sim", "Não", "Não", "Sim"],
        "Atingiu PV": ["Não", "Sim", "Não", "Não", "Sim"],
        "IPV": [5.5, 6.0, 7.0, 5.0, 8.5],
        "IAN": [6.0, 5.0, 7.5, 5.5, 8.5],
        "Fase ideal": ["4", "3", "5", "3", "3"],
        "Defas": [-1, 1, 0, -1, 0],
        "Destaque IEG": ["Melhorar", "Destaque", "Melhorar", "Destaque", "Melhorar"],
        "Destaque IDA": ["Melhorar", "Destaque", "Melhorar", "Destaque", "Melhorar"],
        "Destaque IPV": ["Melhorar", "Destaque", "Melhorar", "Destaque", "Melhorar"],
    })


# ─── Testes: preprocessing ─────────────────────────────────────────────────────

class TestCreateTarget:
    def test_defas_negativo_vira_1(self, sample_df):
        df = create_target(sample_df)
        assert df.loc[df["Defas"] == -1, TARGET_COL].all() == True

    def test_defas_zero_vira_0(self, sample_df):
        df = create_target(sample_df)
        assert (df.loc[df["Defas"] == 0, TARGET_COL] == 0).all()

    def test_defas_positivo_vira_0(self, sample_df):
        df = create_target(sample_df)
        assert (df.loc[df["Defas"] == 1, TARGET_COL] == 0).all()

    def test_coluna_criada(self, sample_df):
        df = create_target(sample_df)
        assert TARGET_COL in df.columns

    def test_valores_binarios(self, sample_df):
        df = create_target(sample_df)
        assert set(df[TARGET_COL].unique()).issubset({0, 1})


class TestFillMissing:
    def test_nao_ha_nulos_numericos_apos_fill(self, sample_df):
        df = apply_feature_engineering(sample_df)
        df = fill_missing(df)
        for col in ["Fase", "INDE 22", "IAA", "IEG", "IPS", "IDA", "IPV", "Matem", "Portug"]:
            assert df[col].isnull().sum() == 0

    def test_nao_ha_nulos_categoricos_apos_fill(self, sample_df):
        df = fill_missing(sample_df)
        for col in ["Gênero", "Pedra 22"]:
            assert df[col].isnull().sum() == 0

    def test_preserva_shape(self, sample_df):
        df = fill_missing(sample_df)
        assert df.shape[0] == sample_df.shape[0]


class TestEncoding:
    def test_encoding_fit(self, sample_df):
        df, encoders = encode_categoricals(sample_df, fit=True)
        assert "Gênero" in encoders
        assert "Pedra 22" in encoders

    def test_encoding_transform(self, sample_df):
        df_fit, encoders = encode_categoricals(sample_df, fit=True)
        df_transform, _ = encode_categoricals(sample_df.copy(), encoders=encoders, fit=False)
        assert df_fit["Gênero"].tolist() == df_transform["Gênero"].tolist()

    def test_label_desconhecido_vira_menos1(self, sample_df):
        _, encoders = encode_categoricals(sample_df, fit=True)
        df_new = sample_df.copy()
        df_new["Gênero"] = "X"  # label inexistente
        df_enc, _ = encode_categoricals(df_new, encoders=encoders, fit=False)
        assert (df_enc["Gênero"] == -1).all()


class TestPreprocess:
    def test_retorna_X_y_encoders(self, sample_df):
        df = apply_feature_engineering(sample_df)
        X, y, encoders = preprocess(df, fit=True)
        assert X is not None
        assert y is not None
        assert isinstance(encoders, dict)

    def test_X_sem_nulos(self, sample_df):
        df = apply_feature_engineering(sample_df)
        X, y, encoders = preprocess(df, fit=True)
        assert X.isnull().sum().sum() == 0

    def test_y_valores_binarios(self, sample_df):
        df = apply_feature_engineering(sample_df)
        X, y, encoders = preprocess(df, fit=True)
        assert set(y.unique()).issubset({0, 1})


# ─── Testes: feature_engineering ───────────────────────────────────────────────

class TestFeatureEngineering:
    def test_anos_na_pm(self, sample_df):
        df = add_years_in_pm(sample_df)
        assert "anos_na_pm" in df.columns
        assert (df["anos_na_pm"] >= 0).all()

    def test_pedra_ordinal(self, sample_df):
        df = add_pedra_encoded(sample_df)
        assert "pedra_22_ord" in df.columns

    def test_pedra_ordinal_quartzo_eh_1(self, sample_df):
        df = add_pedra_encoded(sample_df)
        quartzo_mask = sample_df["Pedra 22"] == "Quartzo"
        assert (df.loc[quartzo_mask, "pedra_22_ord"] == 1).all()

    def test_pedra_ordinal_topazio_eh_4(self, sample_df):
        df = add_pedra_encoded(sample_df)
        topazio_mask = sample_df["Pedra 22"] == "Topázio"
        assert (df.loc[topazio_mask, "pedra_22_ord"] == 4).all()

    def test_apply_feature_engineering_completo(self, sample_df):
        df = apply_feature_engineering(sample_df)
        assert "anos_na_pm" in df.columns
        assert "pedra_22_ord" in df.columns


# ─── Testes: evaluate ──────────────────────────────────────────────────────────

class TestEvaluate:
    def test_metricas_retornadas(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0, 1, 1, 0, 1])
        mock_model.predict_proba.return_value = np.array([
            [0.8, 0.2], [0.3, 0.7], [0.2, 0.8], [0.9, 0.1], [0.1, 0.9]
        ])
        X_test = np.zeros((5, 3))
        y_test = np.array([0, 1, 1, 0, 1])
        metrics = evaluate_model(mock_model, X_test, y_test)
        assert "f1_macro" in metrics
        assert "roc_auc" in metrics
        assert "confusion_matrix" in metrics
        assert "classification_report" in metrics

    def test_f1_perfeito(self):
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([0, 1, 1, 0])
        mock_model.predict_proba.return_value = np.array([
            [0.9, 0.1], [0.1, 0.9], [0.1, 0.9], [0.9, 0.1]
        ])
        X = np.zeros((4, 2))
        y = np.array([0, 1, 1, 0])
        metrics = evaluate_model(mock_model, X, y)
        assert metrics["f1_macro"] == 1.0
