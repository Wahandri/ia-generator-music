# Música IA - Generador de Música con Inteligencia Artificial

Sistema local de generación de música IA corriendo en Minisforum UM880 Plus. 100% open-source, sin APIs externas.

## Hardware

- **CPU**: AMD Ryzen 7 8845HS (8 cores, 16 threads)
- **RAM**: 32GB DDR5
- **Storage**: 1TB NVMe SSD
- **OS**: Linux Mint 24

## Stack Tecnológico

```
┌─────────────────────────────────────────┐
│          Minisforum UM880 Plus          │
├─────────────────────────────────────────┤
│                                         │
│  ┌──────────────┐    ┌──────────────┐  │
│  │   Dashboard  │    │  FastAPI     │  │
│  │   (HTML/JS)  │    │  (:8005)     │  │
│  │   (:3010)    │    │              │  │
│  └──────────────┘    └──────┬───────┘  │
│                             │           │
│                  ┌──────────┴────────┐  │
│                  │   Bark + MusicGen  │  │
│                  │   RVC (voice)     │  │
│                  │   Demucs (split)  │  │
│                  └───────────────────┘  │
│                                         │
└─────────────────────────────────────────┘
```

## Servicios

| Servicio | Puerto | Descripción |
|----------|--------|-------------|
| Dashboard | :3010 | Panel web (basic auth) |
| API | :8005 | Endpoints REST |

## Modelos IA

### Bark (Texto a Voz)
Genera audio hablado con voces en español. Ideal para letras de canciones.

```python
# Voces disponibles por estilo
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
```

### MusicGen (Música Instrumental)
Genera música instrumental de fondo. El modelo se descarga (~3.5GB) en primera ejecución.

### RVC (Voice Training)
Permite entrenar un modelo de voz personalizado con 10 canciones. El modelo bad_bunny_voice ya está entrenado (~1MB).

### Demucs (Separación de Audio)
Separa tracks en: vocals, drums, bass, other.

## Endpoints API

### POST /generate
Genera audio con Bark.

```bash
curl -X POST http://localhost:8005/generate \
  -H "Content-Type: application/json" \
  -d '{"lyrics":"Hola mundo","style":"pop","duration":10,"seed":42}'
```

Respuesta:
```json
{"task_id":"gen_abc123","message":"Generación iniciada","status":"processing"}
```

### GET /generate/status/{task_id}
Consulta el estado de una generación.

```bash
curl http://localhost:8005/generate/status/gen_abc123
```

Respuesta:
```json
{"status":"completed","progress":100,"output_path":"/outputs/bark_42.mp3","seed":42,"duration":1.97}
```

### POST /train/rvc
Entrena modelo de voz RVC.

```bash
curl -X POST http://localhost:8005/train/rvc \
  -F "name=mi_voz" \
  -F "files=@cancion1.mp3" \
  -F "files=@cancion2.mp3"
```

### GET /models/rvc
Lista modelos RVC disponibles.

### POST /demucs/separate
Separa audio en tracks.

## Dashboard

Acceso: `http://192.168.1.113:3010`
Usuario: `admin` | Contraseña: `musica2024`

Cuatro pestañas:
1. **Entrenar** - Entrenar modelos de voz RVC
2. **Generar** - Generar audio con Bark (letras → voz)
3. **Reestilar** - Aplicar estilo/música de fondo
4. **Salidas** - Descargar archivos generados

## Estructura de Archivos

```
/home/wahandri/Documentos/musica-ia/
├── api/
│   ├── main.py              # FastAPI
│   ├── requirements.txt     # Dependencias
│   ├── Dockerfile           # Imagen Docker
│   └── services/
│       ├── bark_service.py      # Voz/Texto
│       ├── musicgen_service.py  # Música instrumental
│       ├── rvc_service.py       # Voice training
│       └── demucs_service.py    # Separación audio
├── dashboard/
│   └── index.html          # Panel web
└── data/
    ├── datasets/            # Audios para entrenar
    ├── models/rvc/          # Modelos RVC entrenados
    └── outputs/             # Archivos generados
```

## Docker

```bash
# Ver logs
docker logs -f musica-ia

# Reiniciar
cd /opt/server && docker compose restart musica-ia

# Rebuild
cd /home/wahandri/Documentos/musica-ia/api && docker build -t server-musica-ia .
```

## Uso del Sistema

### 1. Entrenar Modelo de Voz (RVC)

Sube 10 canciones de un artista/estilo. El sistema entrena un modelo para replicar esa voz.

```
Dashboard → Pestaña "Entrenar"
1. Nombre del modelo: "bad_bunny_voice"
2. Subir 10 canciones MP3/WAV
3. Click "Entrenar"
4. Esperar ~10-15 minutos
5. Modelo listo en /data/models/rvc/
```

**Modelo actual**: `bad_bunny_voice.pth` (1MB, 50 epochs)

### 2. Generar Voz con Bark

Bark convierte texto a voz hablada en español. No genera música de fondo.

```
Dashboard → Pestaña "Generar"
1. Escribir letras en el textarea
2. Seleccionar estilo de voz (pop, reggaetón, flamenco, etc.)
3. Opcional: seed para reproducibilidad
4. Click "Generar"
5. Esperar ~1-2 minutos (sin GPU)
6. Descargar MP3
```

**Voces disponibles**:

| Estilo | Voz |
|--------|-----|
| Pop | v2/es_speaker_6 |
| Reggaetón | v2/es_speaker_7 |
| Flamenco | v2/es_speaker_3 |
| Bachata | v2/es_speaker_4 |
| Salsa | v2/es_speaker_5 |
| Rock | v2/es_speaker_9 |
| Cumbia | v2/es_speaker_2 |
| Ranchera | v2/es_speaker_1 |

### 3. Reestilar Audio

Aplica el modelo de voz entrenado a audio existente.

```
Dashboard → Pestaña "Reestilar"
1. Subir archivo MP3/WAV
2. Seleccionar modelo de voz (ej: bad_bunny_voice)
3. Click "Convertir"
4. Esperar ~5 minutos
5. Descargar resultado
```

### 4. Separar Audio (Demucs)

Separa una canción en sus componentes: voz, batería, bajo, otros.

```
Dashboard → Pestaña "Salidas"
1. Click "Separador de音频"
2. Subir canción
3. Seleccionar calidad (htdemucs, v3, v4)
4. Click "Separar"
5. Descargar: vocals.wav, drums.wav, bass.wav, other.wav
```

## Ejemplos de Uso

### Generar Audio de Prueba por API

```bash
# Generar voz con Bark
curl -X POST http://localhost:8005/generate \
  -H "Content-Type: application/json" \
  -d '{
    "lyrics": "Hola, esto es una prueba de Bark",
    "style": "pop",
    "duration": 10,
    "seed": 12345
  }'

# Consultar estado
curl http://localhost:8005/generate/status/gen_abc123

# Descargar archivo generado
curl -O http://localhost:8005/outputs/bark_12345.mp3
```

### Entrenar Modelo RVC

```bash
curl -X POST http://localhost:8005/train/rvc \
  -F "name=mi_voz" \
  -F "files=@cancion1.mp3" \
  -F "files=@cancion2.mp3" \
  -F "files=@cancion3.mp3"
```

## Notas Técnicas

- **Sin GPU CUDA**: Bark/MusicGen usan CPU, generación ~1-2 min por audio
- **MusicGen**: Solo genera música instrumental (sin vocals), actualmente no funciona bien
- **Bark**: Genera voz/habla con letras claras, ideal para cantar/rapear
- **RVC**: Solo procesa voz, no genera audio nuevo
- **Para canción completa**: Bark (voces) + MusicGen (instrumental) → mezcla manual en Audacity/DAW

## Limitaciones Actuales

| Funcionalidad | Estado | Notas |
|---------------|--------|-------|
| Bark (texto → voz) | ✅ Funciona | Genera voz hablada/cantada en español |
| MusicGen (música instrumental) | ❌ No funciona | Solo genera ruido, no música real |
| RVC (voice training) | ✅ Funciona | Modelo Bad Bunny ya entrenado |
| Demucs (separar audio) | ✅ Funciona | Separa en 4 tracks |
| Mezcla voz + música | ❌ No disponible | Requiere software externo |

## Solución Temporal para Canciones Completas

Dado que Bark solo genera voz y MusicGen no funciona, el workflow actual es:

1. **Generar voces** con Bark → archivos MP3 con letra cantada
2. **Crear/descargar instrumental** de otra fuente
3. **Mezclar** en Audacity, GarageBand, o DAW similar
4. **Exportar** canción final

### Alternativas para Instrumental

- **Suno AI** (web): Genera canciones completas con lyrics
- **Udio** (web): Similar a Suno, gratis
- **Stable Audio** (API): Música instrumental local
- **Músicos independientes**: Comprar beats en beatstars.com

## Troubleshooting

### Container no inicia

```bash
docker logs musica-ia
docker compose -f /opt/server/docker-compose.yml restart musica-ia
```

### API responde lento o falla

```bash
docker exec musica-ia ps aux
docker exec musica-ia nvidia-smi  # si hay GPU
```

### Liberar espacio

```bash
# Limpiar outputs vieja
rm /home/wahandri/Documentos/musica-ia/data/outputs/*

# Limpiar cache huggingface
docker exec musica-ia rm -rf /root/.cache/huggingface/
```

### Ver modelos descargados

```bash
docker exec musica-ia ls -la /root/.cache/torch/hub/checkpoints/
```

## Futuras Mejoras

- [ ] Implementar mezcla automático voz + música
- [ ] Soporte CUDA para aceleración GPU
- [ ] Más voces español (Suno AI style)
- [ ] Fine-tuning de MusicGen con estilos latinos
- [ ] Integración con Suno API no oficial

## Contacto

Telegram: @wahandri