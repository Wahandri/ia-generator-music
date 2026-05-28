import os
import asyncio
import aiofiles
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional, Dict
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from schemas import (
    TrainingType, TrainingStatus, GenerationRequest,
    RestyleRequest, ModelInfo
)
from services.rvc_service import RVCService
from services.bark_service import BarkService
from services.demucs_service import DemucsService

BASE_DIR = Path("/app/data")
DATASETS_DIR = BASE_DIR / "datasets"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

for d in [DATASETS_DIR, OUTPUTS_DIR, MODELS_DIR / "rvc", MODELS_DIR / "bark"]:
    d.mkdir(parents=True, exist_ok=True)

training_tasks: Dict[str, dict] = {}
generation_tasks: Dict[str, dict] = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rvc = RVCService(str(MODELS_DIR / "rvc"))
    app.state.bark = BarkService(str(OUTPUTS_DIR))
    app.state.demucs = DemucsService(str(DATASETS_DIR))
    generation_tasks.clear()
    yield

app = FastAPI(
    title="Música IA API",
    description="Generador de música con IA - Pipeline local",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "musica-ia"}

@app.post("/train/upload")
async def upload_training_files(
    dataset_name: str,
    files: List[UploadFile] = File(...)
):
    dataset_dir = DATASETS_DIR / dataset_name
    dataset_dir.mkdir(exist_ok=True)

    uploaded = []
    for file in files:
        if not file.filename.endswith(('.mp3', '.wav', '.flac', '.m4a')):
            raise HTTPException(400, f"Formato no soportado: {file.filename}")

        filepath = dataset_dir / file.filename
        async with aiofiles.open(filepath, 'wb') as f:
            content = await file.read()
            await f.write(content)
        uploaded.append(str(filepath))

    return {
        "dataset_name": dataset_name,
        "files_uploaded": len(uploaded),
        "files": [Path(f).name for f in uploaded]
    }

@app.post("/train/start/{dataset_name}")
async def start_training(
    dataset_name: str,
    training_type: TrainingType,
    background_tasks: BackgroundTasks
):
    dataset_dir = DATASETS_DIR / dataset_name
    if not dataset_dir.exists():
        raise HTTPException(404, "Dataset no encontrado")

    audio_files = list(dataset_dir.glob("*.wav")) + list(dataset_dir.glob("*.mp3")) + list(dataset_dir.glob("*.flac")) + list(dataset_dir.glob("*.m4a"))
    if len(audio_files) < 1:
        raise HTTPException(400, "Se necesita al menos 1 archivo de audio")

    task_id = f"{dataset_name}_{training_type.value}_{uuid.uuid4().hex[:8]}"

    async def run_training():
        import logging
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(__name__)

        try:
            logger.info(f"Iniciando entrenamiento para {dataset_name}")
            training_tasks[task_id] = {"status": "starting", "progress": 0, "message": "Iniciando..."}

            if training_type in [TrainingType.VOICE, TrainingType.BOTH]:
                async for progress in app.state.rvc.train_model(
                    dataset_name, [str(f) for f in audio_files]
                ):
                    logger.info(f"Training progress: {progress}")
                    training_tasks[task_id] = progress
            else:
                training_tasks[task_id] = {"status": "completed", "progress": 100, "message": "Estilo no implementado aún"}
        except Exception as e:
            logger.error(f"Error en entrenamiento: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            training_tasks[task_id] = {"status": "failed", "error": str(e)}

    background_tasks.add_task(run_training)

    return {"task_id": task_id, "status": "started", "message": "Entrenamiento iniciado"}

@app.get("/train/status/{task_id}")
async def get_training_status(task_id: str):
    status = training_tasks.get(task_id, {"status": "unknown"})
    return status

@app.get("/models")
async def list_models():
    rvc_models = app.state.rvc.list_models()
    voices = await app.state.rvc.get_pretrained_voices()
    styles = app.state.musicgen.list_styles()

    return {
        "voice_models": [
            {**m, "type": "trained"} for m in rvc_models
        ] + [
            {**v, "type": "pretrained"} for v in voices
        ],
        "style_models": [
            {**s, "type": "local"} for s in styles
        ]
    }

@app.post("/generate")
async def generate_song(request: GenerationRequest):
    task_id = f"gen_{uuid.uuid4().hex[:8]}"
    generation_tasks[task_id] = {"status": "preparing", "progress": 0, "message": "Iniciando..."}

    async def run_generation():
        try:
            async for progress in app.state.bark.generate(
                lyrics=request.lyrics,
                style=request.style_model,
                duration=request.duration,
                seed=request.seed
            ):
                generation_tasks[task_id] = progress
                await asyncio.sleep(0.5)
        except Exception as e:
            print(f"Generation error: {e}")
            import traceback
            traceback.print_exc()
            generation_tasks[task_id] = {"status": "failed", "error": str(e)}

    asyncio.create_task(run_generation())

    return {"task_id": task_id, "message": "Generación iniciada", "status": "processing"}

@app.get("/generate/status/{task_id}")
async def get_generation_status(task_id: str):
    return generation_tasks.get(task_id, {"status": "unknown"})

@app.get("/generate/status")
async def get_latest_generation_status():
    if generation_tasks:
        latest = list(generation_tasks.values())[-1]
        return latest
    return {"status": "no_generation"}

@app.post("/restyle")
async def restyle_audio(request: RestyleRequest):
    async def run_restyle():
        try:
            async for progress in app.state.musicgen.restyle(
                source_audio=request.source_audio,
                target_style=request.target_style,
                preserve_lyrics=request.preserve_lyrics
            ):
                await asyncio.sleep(0.1)
        except Exception as e:
            pass

    asyncio.create_task(run_restyle())

    return {"message": "Re-estilización iniciada", "status": "processing"}

@app.get("/outputs/{filename}")
async def download_output(filename: str):
    filepath = OUTPUTS_DIR / filename
    if not filepath.exists():
        raise HTTPException(404, "Archivo no encontrado")
    return FileResponse(filepath, media_type="audio/wav", filename=filename)

@app.get("/outputs")
async def list_outputs():
    outputs = []
    for f in OUTPUTS_DIR.glob("*"):
        if f.is_file():
            outputs.append({
                "name": f.name,
                "size_mb": round(f.stat().st_size / (1024*1024), 2),
                "created": f.stat().st_mtime
            })
    return {"outputs": outputs}

@app.delete("/models/{model_type}/{model_name}")
async def delete_model(model_type: str, model_name: str):
    if model_type == "voice":
        model_path = MODELS_DIR / "rvc" / model_name / f"{model_name}.pth"
    else:
        raise HTTPException(400, "Tipo de modelo no soportado para eliminar")

    if model_path.exists():
        model_path.unlink()
        return {"deleted": str(model_path)}

    raise HTTPException(404, "Modelo no encontrado")
