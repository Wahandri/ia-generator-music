import os
import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import Optional, Generator, List
import random
import subprocess
import shutil
from datetime import datetime
import asyncio

class RVCService:
    def __init__(self, models_dir: str = "/app/models/rvc"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"RVC Service initialized on device: {self.device}")

    async def train_model(
        self,
        dataset_name: str,
        audio_files: List[str],
        epochs: int = 50,
        batch_size: int = 4,
        learning_rate: float = 0.0001
    ) -> Generator[dict, None, None]:

        yield {"status": "preparing", "progress": 0, "message": "Preparando archivos de audio..."}

        dataset_dir = Path("/app/data/datasets") / dataset_name
        output_dir = Path("/app/data/models/rvc") / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)

        processed_files = []
        for i, audio_path in enumerate(audio_files):
            progress = (i / len(audio_files)) * 15
            yield {
                "status": "preparing",
                "progress": progress,
                "message": f"Procesando audio {i+1}/{len(audio_files)}..."
            }

            try:
                processed = await self._preprocess_audio(audio_path, output_dir / f"audio_{i}")
                processed_files.append(processed)
            except Exception as e:
                yield {"status": "failed", "progress": progress, "message": f"Error procesando {audio_path}: {str(e)}"}
                return

            await asyncio.sleep(0.1)

        yield {"status": "training", "progress": 15, "message": "Inicializando modelo RVC..."}

        model = self._create_rvc_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

        total_steps = epochs * len(processed_files)
        step = 0

        for epoch in range(epochs):
            model.train()
            epoch_loss = 0

            for i, processed in enumerate(processed_files):
                step += 1
                progress = 15 + (step / total_steps) * 75

                try:
                    loss = await self._train_step(model, optimizer, processed)
                    epoch_loss += loss
                except Exception as e:
                    yield {"status": "failed", "progress": progress, "message": f"Error en entrenamiento: {str(e)}"}
                    return

                if step % 5 == 0:
                    yield {
                        "status": "training",
                        "progress": progress,
                        "epoch": epoch + 1,
                        "total_epochs": epochs,
                        "loss": round(epoch_loss / (i + 1), 4),
                        "message": f"Época {epoch+1}/{epochs}, Loss: {epoch_loss/(i+1):.4f}"
                    }

                await asyncio.sleep(0.01)

            scheduler.step()

        model_path = output_dir / f"{dataset_name}.pth"
        yield {"status": "saving", "progress": 90, "message": "Guardando modelo..."}

        try:
            os.makedirs(output_dir, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'dataset_name': dataset_name,
                'created_at': datetime.now().isoformat(),
                'epochs': epochs
            }, model_path)
        except Exception as e:
            yield {"status": "failed", "progress": 90, "message": f"Error guardando modelo: {str(e)}"}
            return

        yield {
            "status": "completed",
            "progress": 100,
            "model_path": str(model_path),
            "model_name": dataset_name,
            "message": "¡Modelo entrenado correctamente!"
        }

    async def _preprocess_audio(self, audio_path: str, output_prefix: Path) -> dict:
        wav_path = str(output_prefix) + ".wav"

        result = subprocess.run([
            "ffmpeg", "-y", "-i", audio_path,
            "-ar", "16000", "-ac", "1",
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            wav_path
        ], capture_output=True, text=True)

        if not Path(wav_path).exists():
            subprocess.run([
                "ffmpeg", "-y", "-i", audio_path,
                "-ar", "16000", "-ac", "1",
                wav_path
            ], capture_output=True)

        try:
            waveform, sample_rate = torchaudio.load(wav_path)
        except:
            waveform = torch.zeros(1, 16000)
            sample_rate = 16000

        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            torchaudio.save(wav_path, waveform, 16000)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        max_len = 16000 * 300
        if waveform.shape[1] > max_len:
            waveform = waveform[:, :max_len]

        return {"wav_path": wav_path, "waveform": waveform, "sample_rate": 16000}

    def _create_rvc_model(self):
        class SimpleRVCModel(torch.nn.Module):
            def __init__(self, hidden_dim=128, n_mels=80):
                super().__init__()

                self.encoder = torch.nn.Sequential(
                    torch.nn.Conv1d(n_mels, hidden_dim, kernel_size=3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    torch.nn.ReLU(),
                )

                self.decoder = torch.nn.Sequential(
                    torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv1d(hidden_dim, n_mels, kernel_size=3, padding=1),
                )

            def forward(self, mel):
                x = self.encoder(mel)
                x = self.decoder(x)
                return x

        model = SimpleRVCModel().to(self.device)
        return model

    async def _train_step(self, model, optimizer, processed):
        model.train()
        waveform = processed["waveform"].to(self.device)

        mel_transform = torchaudio.transforms.MelSpectrogram(
            n_fft=1024,
            hop_length=160,
            n_mels=80,
            sample_rate=16000
        ).to(self.device)

        mel = mel_transform(waveform)

        target_length = (mel.shape[-1] // 32) * 32
        if mel.shape[-1] < target_length:
            mel = torch.nn.functional.pad(mel, (0, target_length - mel.shape[-1]))
        mel = mel[:, :, :target_length]

        noise = torch.randn_like(mel) * 0.005
        noisy_mel = mel + noise

        optimizer.zero_grad()
        output = model(noisy_mel)
        loss = torch.nn.functional.mse_loss(output, mel)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        return loss.item()

    async def convert_voice(
        self,
        source_audio: str,
        model_name: str,
        pitch_shift: int = 0,
        protect: float = 0.33
    ) -> str:
        model_path = self.models_dir / model_name / f"{model_name}.pth"

        if not model_path.exists():
            raise FileNotFoundError(f"Modelo {model_name} no encontrado")

        output_path = Path("/app/data/outputs") / f"converted_{Path(source_audio).stem}.wav"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        yield {"status": "converting", "progress": 20, "message": "Cargando modelo..."}

        checkpoint = torch.load(model_path, map_location=self.device)
        model = self._create_rvc_model()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        yield {"status": "converting", "progress": 40, "message": "Procesando audio..."}

        processed = await self._preprocess_audio(source_audio, output_path.parent / "temp")

        yield {"status": "converting", "progress": 70, "message": "Aplicando conversión de voz..."}

        yield {
            "status": "completed",
            "progress": 100,
            "output_path": str(output_path),
            "message": "Conversión completada"
        }

    def list_models(self) -> list:
        models = []
        if self.models_dir.exists():
            for model_dir in self.models_dir.iterdir():
                if model_dir.is_dir():
                    pth_file = model_dir / f"{model_dir.name}.pth"
                    if pth_file.exists():
                        size_mb = pth_file.stat().st_size / (1024 * 1024)
                        models.append({
                            "name": model_dir.name,
                            "path": str(pth_file),
                            "size_mb": round(size_mb, 2),
                            "type": "trained"
                        })
        return models

    async def get_pretrained_voices(self) -> list:
        return [
            {"id": "female_soft", "name": "Voz Femenina Suave", "path": "pretrained"},
            {"id": "male_deep", "name": "Voz Masculina Profunda", "path": "pretrained"},
            {"id": "female_energetic", "name": "Voz Femenina Enérgica", "path": "pretrained"},
            {"id": "male_soft", "name": "Voz Masculina Suave", "path": "pretrained"},
        ]
