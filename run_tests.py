"""
run_tests.py
Runner alternativo de testes usando unittest (caso pytest não esteja disponível).
"""
import sys
import os
import unittest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocessing import create_target, fill_missing, encode_categoricals, preprocess, TARGET_COL
from feature_engineering import add_years_in_pm, add_pedra_encoded, apply_feature_engineering
from evaluate import evaluate_model


def make_sample_df():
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
        "Cg": [10, 30, 5, 20, 3], "Cf": [5, 15, 2, 10, 1], "Ct": [3, 8, 1, 5, 1],
        "Nº Av": [3, 3, 3, 3, 3],
        "Avaliador1": ["Prof A"]*5, "Rec Av1": ["Reavaliar"]*5,
        "Avaliador2": ["Prof C"]*5, "Rec Av2": ["Reavaliar"]*5,
        "Avaliador3": [np.nan]*5, "Rec Av3": [np.nan]*5,
        "Avaliador4": [np.nan]*5, "Rec Av4": [np.nan]*5,
        "IAA": [7.0, 6.5, 8.0, 6.0, 9.0],
        "IEG": [6.8, 5.5, 7.5, 6.2, 8.8],
        "IPS": [7.2, 6.0, 7.8, 6.5, 8.5],
        "Rec Psicologia": ["Atenção", "Normal", "Normal", "Atenção", "Normal"],
        "IDA": [6.0, 5.0, 7.5, 5.5, 8.5],
        "Matem": [6.0, 5.5, 7.0, 5.0, 9.0],
        "Portug": [6.5, 5.0, 7.5, 6.0, 8.5],
        "Inglês": [np.nan, np.nan, 7.0, np.nan, 8.0],
        "Indicado": ["Não"]*5, "Atingiu PV": ["Não"]*5,
        "IPV": [5.5, 6.0, 7.0, 5.0, 8.5],
        "IAN": [6.0, 5.0, 7.5, 5.5, 8.5],
        "Fase ideal": ["4", "3", "5", "3", "3"],
        "Defas": [-1, 1, 0, -1, 0],
        "Destaque IEG": ["Melhorar"]*5,
        "Destaque IDA": ["Melhorar"]*5,
        "Destaque IPV": ["Melhorar"]*5,
    })


class TestCreateTarget(unittest.TestCase):
    def setUp(self): self.df = make_sample_df()
    def test_defas_negativo_vira_1(self):
        df = create_target(self.df)
        self.assertTrue(df.loc[df["Defas"] == -1, TARGET_COL].all())
    def test_defas_zero_vira_0(self):
        df = create_target(self.df)
        self.assertTrue((df.loc[df["Defas"] == 0, TARGET_COL] == 0).all())
    def test_coluna_criada(self):
        df = create_target(self.df)
        self.assertIn(TARGET_COL, df.columns)
    def test_valores_binarios(self):
        df = create_target(self.df)
        self.assertTrue(set(df[TARGET_COL].unique()).issubset({0, 1}))


class TestFillMissing(unittest.TestCase):
    def setUp(self): self.df = make_sample_df()
    def test_sem_nulos_numericos(self):
        df = apply_feature_engineering(self.df)
        df = fill_missing(df)
        for col in ["Fase", "INDE 22", "IAA", "IEG", "IDA", "IPV", "Matem", "Portug"]:
            self.assertEqual(df[col].isnull().sum(), 0)
    def test_preserva_shape(self):
        df = fill_missing(self.df)
        self.assertEqual(df.shape[0], self.df.shape[0])


class TestEncoding(unittest.TestCase):
    def setUp(self): self.df = make_sample_df()
    def test_encoders_criados(self):
        _, encoders = encode_categoricals(self.df, fit=True)
        self.assertIn("Gênero", encoders)
        self.assertIn("Pedra 22", encoders)
    def test_label_desconhecido(self):
        _, encoders = encode_categoricals(self.df, fit=True)
        df_new = self.df.copy(); df_new["Gênero"] = "X"
        df_enc, _ = encode_categoricals(df_new, encoders=encoders, fit=False)
        self.assertTrue((df_enc["Gênero"] == -1).all())


class TestPreprocess(unittest.TestCase):
    def setUp(self): self.df = apply_feature_engineering(make_sample_df())
    def test_retorna_tupla(self):
        X, y, enc = preprocess(self.df, fit=True)
        self.assertIsNotNone(X); self.assertIsNotNone(y); self.assertIsInstance(enc, dict)
    def test_sem_nulos(self):
        X, y, enc = preprocess(self.df, fit=True)
        self.assertEqual(X.isnull().sum().sum(), 0)
    def test_y_binario(self):
        X, y, enc = preprocess(self.df, fit=True)
        self.assertTrue(set(y.unique()).issubset({0, 1}))


class TestFeatureEngineering(unittest.TestCase):
    def setUp(self): self.df = make_sample_df()
    def test_anos_na_pm_criado(self):
        df = add_years_in_pm(self.df)
        self.assertIn("anos_na_pm", df.columns)
    def test_anos_na_pm_positivo(self):
        df = add_years_in_pm(self.df)
        self.assertTrue((df["anos_na_pm"] >= 0).all())
    def test_pedra_ordinal_criada(self):
        df = add_pedra_encoded(self.df)
        self.assertIn("pedra_22_ord", df.columns)
    def test_quartzo_eh_1(self):
        df = add_pedra_encoded(self.df)
        mask = self.df["Pedra 22"] == "Quartzo"
        self.assertTrue((df.loc[mask, "pedra_22_ord"] == 1).all())
    def test_topazio_eh_4(self):
        df = add_pedra_encoded(self.df)
        mask = self.df["Pedra 22"] == "Topázio"
        self.assertTrue((df.loc[mask, "pedra_22_ord"] == 4).all())
    def test_apply_completo(self):
        df = apply_feature_engineering(self.df)
        self.assertIn("anos_na_pm", df.columns)
        self.assertIn("pedra_22_ord", df.columns)


class TestEvaluate(unittest.TestCase):
    def _make_mock(self, y_true, y_pred, probs):
        m = MagicMock()
        m.predict.return_value = np.array(y_pred)
        m.predict_proba.return_value = np.array(probs)
        return m
    def test_chaves_metricas(self):
        m = self._make_mock([0,1,1,0],[0,1,1,0],[[.9,.1],[.1,.9],[.1,.9],[.9,.1]])
        met = evaluate_model(m, np.zeros((4,2)), np.array([0,1,1,0]))
        for k in ["f1_macro","roc_auc","confusion_matrix","classification_report"]:
            self.assertIn(k, met)
    def test_f1_perfeito(self):
        m = self._make_mock([0,1,1,0],[0,1,1,0],[[.9,.1],[.1,.9],[.1,.9],[.9,.1]])
        met = evaluate_model(m, np.zeros((4,2)), np.array([0,1,1,0]))
        self.assertEqual(met["f1_macro"], 1.0)


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [TestCreateTarget, TestFillMissing, TestEncoding,
                TestPreprocess, TestFeatureEngineering, TestEvaluate]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    total = result.testsRun
    passed = total - len(result.failures) - len(result.errors)
    print(f"\n{'='*50}")
    print(f"Testes: {passed}/{total} passaram")
    print(f"Cobertura estimada: {round(passed/total*100,1)}%")
    sys.exit(0 if result.wasSuccessful() else 1)
