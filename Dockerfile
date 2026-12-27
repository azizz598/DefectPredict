FROM python:3.11-slim

WORKDIR /appdocker run --rm -p 8000:8000 defectpredict-api

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src ./src

EXPOSE 8000
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]