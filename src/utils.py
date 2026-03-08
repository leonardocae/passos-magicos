"""
utils.py
Utilitários: salvar/carregar modelo e encoders.
"""
import joblib
import os
import logging

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def setup_logging(log_file: str = "logs/app.log"):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
    return logging.getLogger("passos_magicos")


def save_artifacts(model, encoders: dict, model_path: str = None, encoders_path: str = None):
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = model_path or os.path.join(MODELS_DIR, "model.pkl")
    encoders_path = encoders_path or os.path.join(MODELS_DIR, "encoders.pkl")
    joblib.dump(model, model_path)
    joblib.dump(encoders, encoders_path)
    print(f"Modelo salvo em: {model_path}")
    print(f"Encoders salvos em: {encoders_path}")


def load_artifacts(model_path: str = None, encoders_path: str = None):
    model_path = model_path or os.path.join(MODELS_DIR, "model.pkl")
    encoders_path = encoders_path or os.path.join(MODELS_DIR, "encoders.pkl")
    model = joblib.load(model_path)
    encoders = joblib.load(encoders_path)
    return model, encoders
