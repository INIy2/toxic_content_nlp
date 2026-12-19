import asyncio
import os
import sys
import time
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.config import LABEL2ID, LABEL_NAMES_RU

if os.getenv("VOICE_CPU") == "1":
    from deploy.cpu import CLASSIFIERS, Transcriber, load_audio
else:
    from src.asr.whisper import Transcriber, load_audio
    from src.predict import CLASSIFIERS

models = {}
lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app):
    print("загрузка моделей...")
    models["asr"] = Transcriber()
    models["clf"] = CLASSIFIERS[os.getenv("CLASSIFIER", "rubert_base")]()
    print("сервер готов")
    yield
    models.clear()


app = FastAPI(title="toxic voice", lifespan=lifespan)


class TextIn(BaseModel):
    text: str


def classify(text):
    result = models["clf"].predict([text])[0]
    return {
        "label": LABEL2ID[result["label"]],
        "label_name": LABEL_NAMES_RU[result["label"]],
        "doubtful": result["doubtful"],
        "confidence": round(result["confidence"], 4),
        "probs": {k: round(v, 4) for k, v in result["probs"].items()},
        "text": text,
    }


def run_audio(data):
    start = time.perf_counter()
    audio = load_audio(data)
    text = models["asr"]([audio])[0] if len(audio) else ""
    asr_time = time.perf_counter() - start
    if not text:
        return {"label": -1, "text": "", "asr_seconds": round(asr_time, 2)}
    out = classify(text)
    out["asr_seconds"] = round(asr_time, 2)
    out["total_seconds"] = round(time.perf_counter() - start, 2)
    return out


@app.get("/health")
async def health():
    return {"ready": "clf" in models}


@app.post("/predict/audio")
async def predict_audio(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(400, "пустой файл")
    async with lock:
        try:
            return await asyncio.to_thread(run_audio, data)
        except Exception as e:
            raise HTTPException(422, f"не удалось обработать аудио: {e}")


@app.post("/predict/text")
async def predict_text(item: TextIn):
    if not item.text.strip():
        raise HTTPException(400, "пустой текст")
    async with lock:
        return await asyncio.to_thread(classify, item.text.strip())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv()
    uvicorn.run(app, host=os.getenv("SERVER_HOST", "127.0.0.1"), port=int(os.getenv("SERVER_PORT", "8000")))
