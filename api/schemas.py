from pydantic import BaseModel
from typing import Optional, Literal
from enum import Enum

class TrainingType(str, Enum):
    VOICE = "voice"
    STYLE = "style"
    BOTH = "both"

class TrainingStatus(str, Enum):
    IDLE = "idle"
    PREPARING = "preparing"
    TRAINING = "training"
    COMPLETED = "completed"
    FAILED = "failed"

class GenerationRequest(BaseModel):
    lyrics: str
    voice_model: Optional[str] = None
    style_model: Optional[str] = None
    duration: int = 30
    seed: Optional[int] = None

class RestyleRequest(BaseModel):
    source_audio: str
    target_style: str
    preserve_lyrics: bool = True

class ModelInfo(BaseModel):
    name: str
    type: TrainingType
    path: str
    created_at: str
    size_mb: float
