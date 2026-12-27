from fastapi import FastAPI

app = FastAPI(title="DefectPredict API")


@app.get("/health")
def health():
    return {"status": "ok"}