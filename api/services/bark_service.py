import torch
import numpy as np
from pathlib import Path
from typing import Optional, Generator
import random
import asyncio
import subprocess
import scipy.io.wavfile as wavfile

torch.set_num_threads(8)

class BarkService:
    def __init__(self, output_dir: str = "/app/data/outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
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

        try:
            from bark import SAMPLE_RATE, generate_audio, preload_models

            yield {"status": "loading", "progress": 10, "message": "Cargando modelo Bark..."}

            preload_models()

            self.model = "loaded"
            self.model_loaded = True

            yield {"status": "loading", "progress": 30, "message": "Modelo Bark cargado"}

        except Exception as e:
            print(f"Error loading Bark: {e}")
            import traceback
            traceback.print_exc()
            raise Exception(f"No se pudo cargar Bark: {e}")

    async def generate(
        self,
        lyrics: str,
        style: Optional[str] = None,
        duration: int = 30,
        seed: Optional[int] = None
    ) -> Generator[dict, None, None]:

        async for load_progress in self._load_model():
            yield load_progress

        if self.model is None:
            raise Exception("No se pudo cargar el modelo Bark")

        if seed is None:
            seed = random.randint(0, 999999)

        random.seed(seed)
        np.random.seed(seed)

        yield {"status": "generating", "progress": 40, "message": "Generando voz con Bark..."}

        try:
            from bark import generate_audio, SAMPLE_RATE

            voice_preset = self._get_voice_preset(style) if style else "v2/es_speaker_6"

            audio_array = generate_audio(
                lyrics,
                history_prompt=voice_preset,
                text_temp=0.7,
                waveform_temp=0.7,
            )

            wav_path = self.output_dir / f"bark_{seed}.wav"
            mp3_path = self.output_dir / f"bark_{seed}.mp3"

            wavfile.write(str(wav_path), SAMPLE_RATE, audio_array)

            yield {"status": "converting", "progress": 80, "message": "Convirtiendo a MP3..."}

            self._convert_to_mp3(str(wav_path), str(mp3_path))
            wav_path.unlink(missing_ok=True)

            yield {
                "status": "completed",
                "progress": 100,
                "output_path": f"/outputs/bark_{seed}.mp3",
                "seed": seed,
                "duration": len(audio_array) / SAMPLE_RATE,
                "message": "¡Audio generado!"
            }

        except Exception as e:
            print(f"Error generating: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _get_voice_preset(self, style: str) -> str:
        voice_presets = {
            "flamenco": "v2/es_speaker_3",
            "reggaeton": "v2/es_speaker_7",
            "pop": "v2/es_speaker_6",
            "rock": "v2/es_speaker_9",
            "bachata": "v2/es_speaker_4",
            "salsa": "v2/es_speaker_5",
            "reggae": "v2/es_speaker_8",
            "cumbia": "v2/es_speaker_2",
            "ranchera": "v2/es_speaker_1",
            "trap": "v2/es_speaker_7",
        }
        return voice_presets.get(style, "v2/es_speaker_6")
