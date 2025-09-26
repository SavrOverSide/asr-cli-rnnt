# ASR CLI — GigaAM RNNT wrapper

Готовый к пушу мини‑проект с CLI‑скриптом для распознавания речи на базе `istupakov/onnx-asr` (GigaAM v2 RNNT).
Поддерживает автоконвертацию аудио в WAV 16k mono, VAD, пунктуацию **RUPunct_big**, замену брендов,
спикерную диаризацию (pyannote), чанкование длинных файлов и in‑memory сегментацию.

Скрипт: `recognize_gigaam_rnnt.py` (основан на предоставленном вами файле).

## Возможности
- Автоконвертация входа в WAV 16 kHz mono (через ffmpeg)
- VAD (`--vad`, несовместим с `--chunk-size`)
- Пунктуация (**RUPunct_big**) — `--punct`
- Замена брендов из JSON — `--replace-map brands.json`
- Спикерная диаризация — `--diarize` (нужен `HUGGINGFACE_TOKEN`)
- Разбивка длинных файлов на чанки — `--chunk-size 30.0` (по умолчанию)
- In‑memory сегментация — `--in-memory`
- Вывод в JSON в файл `-o/--output` или в stdout

## Требования
- Python 3.10+
- ffmpeg установлен в системе
- (опционально) NVIDIA GPU + CUDA для ускорения onnxruntime и pyannote
- (для диаризации) переменная окружения `HUGGINGFACE_TOKEN` с токеном Hugging Face

## Установка (локально)
```bash
# 1) Клонируйте ваш репозиторий (или создайте новый пустой на GitHub)
git clone <ВАШ_РЕПОЗИТОРИЙ_URL> asr_cli_rnnt
cd asr_cli_rnnt

# 2) Создайте и активируйте виртуальную среду
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3) Установите зависимости
pip install -r requirements.txt

# 4) Проверка
python recognize_gigaam_rnnt.py -h
```

### Установка системных пакетов
- **Ubuntu/Debian**: `sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1`
- **Windows (winget)**: `winget install Gyan.FFmpeg`
- **macOS (brew)**: `brew install ffmpeg libsndfile`

## Быстрый старт
```bash
# Базовое распознавание одного файла
python recognize_gigaam_rnnt.py input.mp3 -o out.json

# Пунктуация + замена брендов
python recognize_gigaam_rnnt.py input.wav --punct --replace-map brands.json -o out.json

# Только CPU провайдер (если нет GPU)
python recognize_gigaam_rnnt.py input.wav --providers CPUExecutionProvider -o out.json

# Диаризация (нужен токен HF) + таймкоды
export HUGGINGFACE_TOKEN=hf_XXXXXXXXXXXXXXXXXXXXXXXX
python recognize_gigaam_rnnt.py input.wav --diarize --timestamps --punct -o out.json
```

> Примечания:
> - `--vad` **нельзя** использовать вместе с `--chunk-size`.
> - По умолчанию провайдеры: `CUDAExecutionProvider` и `CPUExecutionProvider`. Если GPU нет/не видно, явно укажите `--providers CPUExecutionProvider`.
> - Модель **RUPunct_big** подтянется автоматически через `transformers` при первом запуске с `--punct`.

## Docker
Сборка и запуск в контейнере (CPU):
```bash
# Сборка образа
docker build -t asr-cli .

# Запуск распознавания (маппим аудио и каталог для выхода)
docker run --rm -v $PWD:/work -w /work asr-cli   python recognize_gigaam_rnnt.py samples/test.mp3 --punct -o out.json
```

Для GPU (если установлен nvidia-container-toolkit), смените базовый образ на CUDA‑вариант
или добавьте флаг `--gpus all` при `docker run`, и убедитесь, что внутри стоят `onnxruntime-gpu`.

## Пример brands.json
См. `brands.example.json`. Пример структуры:
```json
{
  "кб": "Красное и Белое",
  "audiototext": "AudioToText"
}
```

## Как запушить в ваш GitHub
```bash
# В корне проекта
git init
git add .
git commit -m "ASR CLI: initial commit"
git branch -M main
git remote add origin git@github.com:SavrOverSide/<REPO_NAME>.git  # или https://...
git push -u origin main
```

## Лицензия
MIT (по желанию — измените при необходимости).
