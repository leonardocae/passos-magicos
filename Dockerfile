FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Garante que o modelo já treinado existe; se não, treina na build
RUN python src/train.py || true

EXPOSE 5000

CMD ["python", "api/app.py"]
