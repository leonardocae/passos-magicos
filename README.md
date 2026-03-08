# Passos Mágicos — Modelo Preditivo de Defasagem Escolar

## 1. Visão Geral do Projeto

### Objetivo
Estimar o **risco de defasagem escolar** de cada estudante acompanhado pela Associação Passos Mágicos, permitindo intervenção precoce da equipe pedagógica e psicopedagógica.

**Problema de negócio:** A defasagem ocorre quando o aluno está em uma fase inferior à considerada ideal para sua idade/aprendizado. Com um modelo preditivo, a Passos Mágicos pode identificar alunos em risco antecipadamente e direcionar recursos onde há maior necessidade.

### Solução Proposta
Pipeline completa de Machine Learning:
1. **Pré-processamento** dos dados PEDE 2024
2. **Engenharia de features** (anos na PM, codificação ordinal de pedras)
3. **Treinamento** com Random Forest Classifier com balanceamento de classes
4. **Avaliação** via F1-macro e ROC-AUC
5. **Deploy via API Flask** com endpoint `/predict`
6. **Empacotamento Docker**
7. **Monitoramento** com logs e painel de drift

### Stack Tecnológica
| Componente | Tecnologia |
|---|---|
| Linguagem | Python 3.11 |
| ML | scikit-learn, pandas, numpy |
| API | Flask 3.x |
| Serialização | joblib |
| Testes | pytest / unittest |
| Empacotamento | Docker |
| Deploy | Local / Cloud (Railway, Heroku, GCP) |
| Monitoramento | logging + dashboard.py |

---

## 2. Estrutura do Projeto

```
passos_magicos/
├── data/
│   └── BASE_DE_DADOS_PEDE_2024_-_DATATHON.xlsx
├── src/
│   ├── preprocessing.py       # Limpeza, target, encoding
│   ├── feature_engineering.py # Novas features
│   ├── train.py               # Pipeline de treinamento
│   ├── evaluate.py            # Métricas de avaliação
│   └── utils.py               # Salvar/carregar modelo, logging
├── api/
│   └── app.py                 # API Flask — endpoint /predict
├── models/
│   ├── model.pkl              # Modelo treinado (gerado)
│   └── encoders.pkl           # Encoders (gerado)
├── tests/
│   └── test_pipeline.py       # Testes unitários (pytest)
├── monitoring/
│   └── dashboard.py           # Painel de monitoramento de drift
├── logs/                      # Logs gerados em runtime
├── run_tests.py               # Runner alternativo (unittest)
├── conftest.py                # Config pytest
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 3. Instruções de Deploy

### Pré-requisitos
- Python 3.11+
- Docker (opcional, para deploy em container)

### Instalação local

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/passos-magicos-ml.git
cd passos-magicos-ml

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Treine o modelo (gera models/model.pkl e models/encoders.pkl)
python src/train.py

# 4. Suba a API
python api/app.py
# API disponível em http://localhost:5000
```

### Deploy com Docker

```bash
# Build da imagem
docker build -t passos-magicos-api .

# Run do container
docker run -p 5000:5000 passos-magicos-api

# API disponível em http://localhost:5000
```

### Comandos úteis

```bash
# Treinar o modelo
python src/train.py

# Rodar testes unitários (com pytest instalado)
pytest tests/ -v --cov=src --cov-report=term-missing

# Rodar testes sem pytest
python run_tests.py

# Ver painel de monitoramento
python monitoring/dashboard.py
```

---

## 4. Exemplos de Chamadas à API

### Health Check

```bash
curl http://localhost:5000/health
```

**Resposta:**
```json
{"modelo": "RandomForestClassifier", "status": "ok"}
```

### Predição — `POST /predict`

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "Pedra 21": "Ágata"
  }'
```

**Resposta (aluno sem defasagem):**
```json
{
  "label": "Sem defasagem",
  "predicao": 0,
  "probabilidade_defasagem": 0.12
}
```

**Resposta (aluno em defasagem):**
```json
{
  "label": "Em defasagem",
  "predicao": 1,
  "probabilidade_defasagem": 0.87
}
```

### Script Python de teste

```python
import requests

payload = {
    "Fase": 3, "Idade 22": 15, "Ano ingresso": 2018,
    "INDE 22": 5.2, "IAA": 5.5, "IEG": 5.0,
    "IPS": 5.8, "IDA": 4.8, "IPV": 4.5,
    "Matem": 4.5, "Portug": 5.0,
    "Gênero": "F", "Pedra 22": "Quartzo",
    "Pedra 20": "Quartzo", "Pedra 21": "Quartzo"
}

resp = requests.post("http://localhost:5000/predict", json=payload)
print(resp.json())
```

---

## 5. Pipeline de Machine Learning

### 5.1 Pré-processamento dos Dados (`preprocessing.py`)

- **Criação do target binário:** `Defas < 0 → 1 (em defasagem)` / `Defas ≥ 0 → 0`
- **Tratamento de nulos:** medianas para numéricas, moda para categóricas
- **Encoding:** LabelEncoder para `Gênero` e `Pedra 22`
- **Exclusão de features com data leakage:** `IAN` (Indicador de Adequação ao Nível) foi excluído pois é a mesma métrica que deriva a variável alvo — sua importância chegou a 65% num modelo preliminar, confirmando o leakage

### 5.2 Engenharia de Features (`feature_engineering.py`)

| Feature criada | Descrição |
|---|---|
| `anos_na_pm` | `2024 - Ano ingresso` — tempo de permanência na Passos Mágicos |
| `pedra_XX_ord` | Versão ordinal da pedra: Quartzo=1, Ágata=2, Ametista=3, Topázio=4 |

### 5.3 Features utilizadas no modelo

```
Fase, Idade 22, INDE 22, IAA, IEG, IPS, IDA, IPV,
Matem, Portug, anos_na_pm, Gênero, Pedra 22
```

### 5.4 Treinamento e Validação (`train.py`)

- **Algoritmo:** `RandomForestClassifier`
  - `n_estimators=200`, `max_depth=10`, `min_samples_leaf=4`
  - `class_weight="balanced"` — trata desbalanceamento (70% defasados)
- **Split:** 80% treino / 20% teste, estratificado
- **Validação cruzada:** 5-fold CV no conjunto de treino

### 5.5 Seleção do Modelo e Métricas

**Métrica principal: F1-Score (macro)**

> O F1-macro foi escolhido porque o dataset é desbalanceado (70% dos alunos estão em defasagem). Ele penaliza igualmente erros de precisão e recall em ambas as classes, garantindo que o modelo não simplesmente classifique todos como defasados. Para uso em produção, é fundamental minimizar tanto falsos negativos (alunos em risco não identificados) quanto falsos positivos (intervenções desnecessárias).

**Resultados finais:**

| Métrica | Valor |
|---|---|
| F1-macro (teste) | **0.9013** |
| ROC-AUC (teste) | **0.9635** |
| CV F1-macro (5-fold) | **0.8836 ± 0.0502** |

O desvio padrão do CV (±0.05) indica boa generalização sem overfitting, tornando o modelo **confiável para produção**.

### 5.6 Testes Unitários

19 testes unitários cobrindo todos os módulos da pipeline. Para rodar:

```bash
# Com pytest
pytest tests/ -v

# Sem pytest (built-in)
python run_tests.py
```

### 5.7 Monitoramento Contínuo

- **Logs estruturados** em `logs/api.log` e `logs/app.log` registram cada requisição, predição e erro
- **Dashboard de drift** (`monitoring/dashboard.py`): compara a taxa de defasagem predita nas últimas N predições vs. janela anterior; emite alerta se divergência > 15%

```bash
python monitoring/dashboard.py
```

---

## 6. Decisões Técnicas

| Decisão | Justificativa |
|---|---|
| Random Forest | Robusto a outliers, lida bem com dados tabulares mistos, interpretável via feature importance |
| `class_weight="balanced"` | Corrige desbalanceamento 70/30 sem oversampling artificial |
| F1-macro como métrica | Adequado para classes desbalanceadas com custo similar em ambos os tipos de erro |
| Remoção do IAN | Evita data leakage — IAN define diretamente a defasagem |
| Flask sobre FastAPI | Flask já disponível no ambiente de produção; menor overhead de setup |
