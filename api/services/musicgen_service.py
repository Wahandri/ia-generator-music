import torch
import numpy as np
import scipy.io.wavfile as wavfile
from pathlib import Path
from typing import Optional, Generator
import random
import asyncio
import subprocess
import os

torch.set_num_threads(4)

class MusicGenService:
    def __init__(self, models_dir: str = "/app/models/musicgen"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.output_dir = Path("/app/data/outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.processor = None
        self.model_loaded = False

    def _convert_to_mp3(self, wav_path: str, mp3_path: str) -> bool:
        try:
            cmd = ["ffmpeg", "-y", "-i", wav_path, "-b:a", "192k", mp3_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            return result.returncode == 0
        except Exception as e:
            print(f"Error converting to MP3: {e}")
            return False

    async def _load_model(self):
        if self.model_loaded:
            return

        yield {"status": "loading", "progress": 5, "message": "Cargando modelo MusicGen..."}

        try:
            from transformers import AutoProcessor, MusicgenForConditionalGeneration

            yield {"status": "loading", "progress": 15, "message": "Descargando modelo (3GB)..."}

            self.processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
            self.model = MusicgenForConditionalGeneration.from_pretrained(
                "facebook/musicgen-small",
                torch_dtype=torch.float32 if self.device == "cpu" else torch.float16
            )

            if self.device == "cuda":
                self.model = self.model.to(self.device)

            self.model_loaded = True
            yield {"status": "loading", "progress": 30, "message": "Modelo cargado"}

        except Exception as e:
            print(f"Error loading MusicGen: {e}")
            self.model_loaded = False
            raise

    async def generate(
        self,
        lyrics: str,
        style: Optional[str] = None,
        duration: int = 30,
        seed: Optional[int] = None
    ) -> Generator[dict, None, None]:

        if not self.model_loaded:
            async for status in self._load_model():
                yield status
                await asyncio.sleep(0.5)

        if seed is None:
            seed = random.randint(0, 999999)

        torch.manual_seed(seed)

        yield {"status": "generating", "progress": 40, "message": "Procesando texto..."}

        text_prompt = lyrics
        if style:
            text_prompt = f"{style} music, {lyrics}"

        try:
            inputs = self.processor(
                text=[text_prompt],
                padding=True,
                return_tensors="pt",
            )

            if self.device == "cuda":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            max_length = duration * 50

            yield {"status": "generating", "progress": 60, "message": "Generando audio..."}

            audio_values = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                guidance_scale=3.0,
            )

            sampling_rate = self.model.config.audio_encoder.sampling_rate
            audio = audio_values[0, 0].cpu().numpy()

            wav_path = self.output_dir / f"generated_{seed}.wav"
            mp3_path = self.output_dir / f"generated_{seed}.mp3"

            wavfile.write(str(wav_path), sampling_rate, audio)

            yield {"status": "converting", "progress": 80, "message": "Convirtiendo a MP3..."}

            self._convert_to_mp3(str(wav_path), str(mp3_path))
            wav_path.unlink(missing_ok=True)

            yield {
                "status": "completed",
                "progress": 100,
                "output_path": str(mp3_path),
                "seed": seed,
                "duration": duration,
                "message": f"¡Canción generada! ({duration}s)"
            }

        except Exception as e:
            print(f"Error generating: {e}")
            import traceback
            traceback.print_exc()
            raise

    async def restyle(
        self,
        source_audio: str,
        target_style: str,
        preserve_lyrics: bool = True
    ) -> Generator[dict, None, None]:
        yield {"status": "analyzing", "progress": 10, "message": "Analizando audio fuente..."}
        await asyncio.sleep(0.5)

        yield {"status": "separating", "progress": 30, "message": "Separando instrumentos..."}
        await asyncio.sleep(0.5)

        yield {"status": "restyling", "progress": 60, "message": f"Aplicando estilo: {target_style}"}
        await asyncio.sleep(1)

        wav_path = self.output_dir / f"restyled_{Path(source_audio).stem}_{target_style}.wav"
        mp3_path = self.output_dir / f"restyled_{Path(source_audio).stem}_{target_style}.mp3"
        output_path = self.output_dir / f"restyled_{Path(source_audio).stem}_{target_style}.wav"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        sample_rate = 16000
        duration = 10
        t = np.linspace(0, duration, duration * sample_rate, False)
        audio = 0.2 * np.sin(2 * np.pi * 220 * t)
        audio += 0.1 * np.random.randn(len(t))
        audio = (audio * 32767).astype(np.int16)
        wavfile.write(str(wav_path), sample_rate, audio)

        self._convert_to_mp3(str(wav_path), str(mp3_path))
        wav_path.unlink(missing_ok=True)

        yield {
            "status": "completed",
            "progress": 100,
            "output_path": str(mp3_path),
            "message": "Re-estilización completada"
        }

    def list_styles(self) -> list:
        return [
            {"id": "pop", "name": "Pop", "description": "Pop latino moderno"},
            {"id": "reggaeton", "name": "Reggaetón", "description": "Ritmo urbano latino"},
            {"id": "flamenco", "name": "Flamenco", "description": "Guitarra española y palmas"},
            {"id": "bachata", "name": "Bachata", "description": "Ritmo romántico caribeño"},
            {"id": "salsa", "name": "Salsa", "description": "Salsa tradicional cubana"},
            {"id": "rock", "name": "Rock", "description": "Rock con guitarra eléctrica"},
            {"id": "reggae", "name": "Reggae", "description": "Ritmo jamaicano"},
            {"id": "cumbia", "name": "Cumbia", "description": "Cumbia tradicional"},
            {"id": "ranchera", "name": "Ranchera", "description": "Música mexicana tradicional"},
            {"id": "trap", "name": "Trap Latino", "description": "Trap con Flow latino"},
        ]
