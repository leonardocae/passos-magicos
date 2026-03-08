"""
dashboard.py
Dashboard simples de monitoramento de drift e métricas da API.
Uso: python monitoring/dashboard.py
"""
import os
import sys
import json
import re
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "logs", "api.log")


def parse_predictions_from_log(log_path: str) -> list:
    """Extrai predições registradas no log da API."""
    predictions = []
    if not os.path.exists(log_path):
        return predictions
    with open(log_path) as f:
        for line in f:
            if "Predição realizada:" in line:
                try:
                    match = re.search(r"\{.*\}", line)
                    if match:
                        data = json.loads(match.group())
                        predictions.append(data)
                except Exception:
                    pass
    return predictions


def compute_drift_alert(predictions: list, window: int = 50, threshold: float = 0.15) -> dict:
    """
    Detecta drift simples: compara a taxa de defasagem predita na janela mais
    recente versus a janela anterior. Alerta se a diferença for > threshold.
    """
    if len(predictions) < window * 2:
        return {"status": "dados insuficientes", "total": len(predictions)}

    recent = predictions[-window:]
    previous = predictions[-window * 2: -window]

    rate_recent = sum(1 for p in recent if p.get("predicao") == 1) / window
    rate_previous = sum(1 for p in previous if p.get("predicao") == 1) / window
    drift = abs(rate_recent - rate_previous)

    return {
        "status": "ALERTA DE DRIFT" if drift > threshold else "OK",
        "taxa_defasagem_recente": round(rate_recent, 3),
        "taxa_defasagem_anterior": round(rate_previous, 3),
        "drift_detectado": round(drift, 3),
        "threshold": threshold,
    }


def print_dashboard(predictions: list):
    """Imprime painel de monitoramento no terminal."""
    sep = "=" * 60
    print(sep)
    print("  PASSOS MÁGICOS — PAINEL DE MONITORAMENTO")
    print(f"  Gerado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(sep)

    total = len(predictions)
    if total == 0:
        print("  Nenhuma predição registrada nos logs.")
        print(sep)
        return

    defasados = sum(1 for p in predictions if p.get("predicao") == 1)
    nao_defasados = total - defasados
    prob_media = sum(p.get("probabilidade_defasagem", 0) for p in predictions) / total

    print(f"\n  Total de predições:        {total}")
    print(f"  Em defasagem (pred=1):     {defasados} ({100*defasados/total:.1f}%)")
    print(f"  Sem defasagem (pred=0):    {nao_defasados} ({100*nao_defasados/total:.1f}%)")
    print(f"  Probabilidade média:       {prob_media:.3f}")

    drift_info = compute_drift_alert(predictions)
    print(f"\n  --- Drift Monitor ---")
    for k, v in drift_info.items():
        print(f"  {k}: {v}")
    print(sep)


if __name__ == "__main__":
    preds = parse_predictions_from_log(LOG_FILE)
    print_dashboard(preds)
