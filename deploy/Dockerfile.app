FROM python:3.12-slim
WORKDIR /app
COPY requirements-serving.lock .
RUN pip install --no-cache-dir -r requirements-serving.lock
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir --no-deps -e .
USER 65532:65532
EXPOSE 8000
CMD ["uvicorn","metaware.api.app:app","--host","0.0.0.0","--port","8000"]
