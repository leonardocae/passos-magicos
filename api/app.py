"""
app.py
API Flask para o modelo preditivo de defasagem escolar — Passos Mágicos.
Endpoint principal: POST /predict
"""
import os
import sys
import logging
import json
from flask import Flask, request, jsonify
import pandas as pd

# Para importar módulos src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from feature_engineering import apply_feature_engineering
from preprocessing import preprocess
from utils import load_artifacts, setup_logging

app = Flask(__name__)
logger = setup_logging("logs/api.log")

# Carrega modelo e encoders ao iniciar a aplicação
MODEL, ENCODERS = load_artifacts()
logger.info("Modelo e encoders carregados na inicialização da API")


@app.route("/health", methods=["GET"])
def health():
    """Health check da API."""
    return jsonify({"status": "ok", "modelo": "RandomForestClassifier"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Recebe dados de um aluno e retorna a predição de risco de defasagem.

    Payload JSON esperado (exemplo):
    {
        "Fase": 4,
        "Idade 22": 14,
        "Ano ingresso": 2019,
        "INDE 22": 6.5,
        "IAA": 7.0,
        "IEG": 6.8,
        "IPS": 7.2,
        "IDA": 6.0,
        "IPV": 5.5,
        "Matem": 6.0,
        "Portug": 6.5,
        "Gênero": "M",
        "Pedra 22": "Ágata",
        "Pedra 20": "Quartzo",
        "Pedra 21": "Ágata",
        "Defas": 0
    }

    Resposta:
    {
        "predicao": 1,
        "label": "Em defasagem",
        "probabilidade_defasagem": 0.82
    }
    """
    try:
        payload = request.get_json(force=True)
        logger.info(f"Requisição recebida: {json.dumps(payload)}")

        if not payload:
            return jsonify({"erro": "Payload JSON vazio"}), 400

        # Converte para DataFrame
        df_input = pd.DataFrame([payload])

        # Feature engineering
        df_input = apply_feature_engineering(df_input)

        # Pré-processamento (sem fit — usa encoders já treinados)
        # Adiciona coluna Defas dummy se não enviada (só para o pipeline não quebrar)
        if "Defas" not in df_input.columns:
            df_input["Defas"] = 0

        X, _, _ = preprocess(df_input, encoders=ENCODERS, fit=False)

        pred = int(MODEL.predict(X)[0])
        prob = float(MODEL.predict_proba(X)[0][1])

        result = {
            "predicao": pred,
            "label": "Em defasagem" if pred == 1 else "Sem defasagem",
            "probabilidade_defasagem": round(prob, 4),
        }
        logger.info(f"Predição realizada: {result}")
        return jsonify(result), 200

    except Exception as e:
        logger.error(f"Erro na predição: {str(e)}", exc_info=True)
        return jsonify({"erro": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
