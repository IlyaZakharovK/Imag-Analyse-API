FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .env ./

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir -r requirements.txt

ARG APP_PORT=8000

ENV APP_PORT=$API_PORT

EXPOSE $APP_PORT

COPY . .

CMD ["python", "run.py"]
