import os
import subprocess
import aiofiles
from pathlib import Path

class DemucsService:
    def __init__(self, base_dir: str = "/app/data/datasets"):
        self.base_dir = Path(base_dir)
        self.demucs_model = "htdemucs"

    async def separate_stems(self, audio_path: str, output_name: str) -> dict:
        output_dir = self.base_dir / "stems" / output_name
        output_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python", "-m", "demucs",
            "--out", str(output_dir),
            "--model", self.demucs_model,
            audio_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            raise Exception(f"Demucs failed: {result.stderr}")

        stems = {}
        stem_path = output_dir / self.demucs_model / output_name
        if stem_path.exists():
            for stem_file in stem_path.glob("*.wav"):
                stems[stem_file.stem] = str(stem_file)

        return {
            "output_dir": str(output_dir),
            "stems": stems,
            "status": "completed"
        }

    async def get_available_models(self) -> list:
        return ["htdemucs", "htdemucs_ft", "htdemucs_6s", "mdx", "mdx_extra"]
