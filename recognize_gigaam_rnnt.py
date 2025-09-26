#!/usr/bin/env python3
"""
recognize_gigaam_rnnt.py – CLI-обёртка для istupakov/onnx-asr

• Авто-конвертация аудио → WAV 16 kHz mono
• VAD (`--vad`) (не совместимо с `--chunk-size`)
• Пунктуация **RUPunct_big** (`--punct`)
• Замена брендов (`--replace-map brands.json`)
• Спикерная диаризация (`--diarize`, pyannote.audio)
• Разбивка длинных файлов на чанки (`--chunk-size`)
  (не совместимо с `--vad`)
• In-memory сегментация (`--in-memory`)
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import soundfile as sf
import onnx_asr
import onnxruntime as ort
# Для RUPunct
from transformers import pipeline, AutoTokenizer

# Настройка CUDA allocator для PyTorch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("pyannote").setLevel(logging.ERROR)

# Константы для ffmpeg
FFMPEG = shutil.which("ffmpeg")
FFMPEG_ARGS = ["-loglevel", "error", "-y"]
SUPPORTED_WAV = {".wav", ".wave"}
TMP_FILES: List[Path] = []


def run_ffmpeg(inputs: List[str], outputs: List[str]) -> None:
    cmd = [FFMPEG] + FFMPEG_ARGS + inputs + outputs
    subprocess.run(cmd, check=True)


def extract_segment_wave(wav_path: str, start: float, end: float) -> Tuple[np.ndarray, int]:
    cmd = [
        FFMPEG, *FFMPEG_ARGS,
        "-i", wav_path,
        "-ss", str(start),
        "-to", str(end),
        "-f", "wav",
        "-ar", "16000",
        "-ac", "1",
        "pipe:1"
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, check=True)
    data, sr = sf.read(io.BytesIO(proc.stdout), dtype='int16')
    return data, sr


def ensure_wav(path: str | Path) -> str:
    p = Path(path)
    if p.suffix.lower() in SUPPORTED_WAV:
        return str(p)
    if FFMPEG is None:
        sys.exit("[!] ffmpeg не найден, а файл не WAV")
    _, tmp = tempfile.mkstemp(suffix=".wav")
    run_ffmpeg(["-i", str(p), "-ar", "16000", "-ac", "1"], [tmp])
    TMP_FILES.append(Path(tmp))
    return tmp


def cleanup_tmp() -> None:
    for f in TMP_FILES:
        f.unlink(missing_ok=True)


# ------------------------- RUPunct_big helper -------------------------

def get_rupunct_fn() -> Callable[[str], str]:
    """
    Возвращает функцию, которая разбивает текст на подстроки <=512 токенов
    и обрабатывает каждую через **RUPunct_big**, а затем объединяет результат.
    """
    model_id = "RUPunct/RUPunct_big"
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, strip_accents=False, add_prefix_space=True
    )
    classifier = pipeline(
        "ner",
        model=model_id,
        tokenizer=tokenizer,
        aggregation_strategy="first",
        device=0 if torch.cuda.is_available() else -1
    )
    # RUPunct_big основан на Electra-large (512 токенов макс. длина)
    max_words = 450  # оставить запас по токенам

    def _punct(text: str) -> str:
        words = text.split()
        full_tokens = []
        for i in range(0, len(words), max_words):
            segment = " ".join(words[i:i+max_words])
            toks = classifier(segment)
            full_tokens.extend(toks)
        output = []
        for tok in full_tokens:
            word = tok["word"]
            label = tok.get("entity_group", tok.get("entity"))
            if label == "LOWER_PERIOD":
                word += "."
            elif label == "LOWER_COMMA":
                word += ","
            elif label == "LOWER_QUESTION":
                word += "?"
            elif label == "LOWER_EXCLAMATION":
                word += "!"
            output.append(word)
        return " ".join(output)

    return _punct


# ------------------------- Replace map helper -------------------------

def get_replace_fn(json_path: Path | None) -> Callable[[str], str]:
    if not json_path:
        return lambda x: x
    mapping = json.loads(json_path.read_text("utf8"))
    patterns = [
        (re.compile(rf"\b{re.escape(k)}\b", re.IGNORECASE), v)
        for k, v in mapping.items()
    ]

    def _rep(text: str) -> str:
        for pat, repl in patterns:
            text = pat.sub(repl, text)
        return text

    return _rep


# ------------------------- Merge contiguous segments -------------------------

def merge_contiguous(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not segments:
        return []
    merged = [segments[0].copy()]
    for seg in segments[1:]:
        last = merged[-1]
        if seg["speaker"] == last["speaker"]:
            last["end"] = seg["end"]
            last["text"] += " " + seg["text"]
        else:
            merged.append(seg.copy())
    return merged


# ------------------------- Chunking helper -------------------------

def chunk_audio(wav_path: str, chunk_s: float = 30.0) -> List[str]:
    try:
        info = sf.info(wav_path)
        total = info.frames / info.samplerate
    except Exception:
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            return [wav_path]
        proc = subprocess.run([
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", wav_path
        ], stdout=subprocess.PIPE, text=True, check=True)
        total = float(proc.stdout.strip())
    chunks = []
    for i in range(int(total // chunk_s) + 1):
        start = i * chunk_s
        if start >= total:
            break
        out_fd, out_path = tempfile.mkstemp(suffix=".wav")
        os.close(out_fd)
        run_ffmpeg([
            "-i", wav_path,
            "-avoid_negative_ts", "1",
            "-ss", str(start),
            "-t", str(chunk_s)
        ], [out_path])
        TMP_FILES.append(Path(out_path))
        chunks.append(out_path)
    return chunks


# ------------------------- CLI parser -------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GigaAM-v2 recognizer with chunking, in-memory and GPU diarization"
    )
    p.add_argument("audio", nargs='+')
    p.add_argument("-m", "--model", default="gigaam-v2-rnnt")
    p.add_argument("--language", default="auto")
    p.add_argument("--vad", action="store_true",
                   help="VAD (не совместимо с --chunk-size)")
    p.add_argument("--timestamps", action="store_true")
    p.add_argument("--diarize", action="store_true")
    p.add_argument("--punct", action="store_true",
                   help="Поставить пунктуацию методом RUPunct_big")
    p.add_argument("--replace-map", type=Path)
    p.add_argument("--providers", nargs='+',
                   default=["CUDAExecutionProvider","CPUExecutionProvider"])
    p.add_argument("-o", "--output", type=Path)
    p.add_argument("--chunk-size", type=float, default=30.0,
                   help="Длительность чанка в секундах (не совместимо с --vad)")
    p.add_argument("--in-memory", action="store_true",
                   help="Использовать in-memory сегментацию")
    return p


# ------------------------- Main -------------------------

def main() -> None:
    t0 = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args()

    if args.vad and args.chunk_size != 30.0:
        parser.error("Опции --vad и --chunk-size нельзя вместе")

    wavs = [ensure_wav(p) for p in args.audio]
    sess_opts = ort.SessionOptions()
    sess_opts.enable_mem_pattern = False
    sess_opts.enable_cpu_mem_arena = False
    model = onnx_asr.load_model(
        args.model, providers=args.providers, sess_options=sess_opts
    )
    if args.vad and not args.diarize:
        model = model.with_vad(onnx_asr.load_vad(providers=args.providers))
    if args.timestamps and hasattr(model, "with_timestamps"):
        model = model.with_timestamps()

    punct_fn = get_rupunct_fn() if args.punct else (lambda x: x)
    replace_fn = get_replace_fn(args.replace_map)

    pipe = None
    if args.diarize:
        from pyannote.audio import Pipeline
        token = os.getenv("HUGGINGFACE_TOKEN") or sys.exit("[!] HUGGINGFACE_TOKEN не задан")
        pipe = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", use_auth_token=token
        )
        pipe.to(torch.device("cuda"))
        torch.cuda.empty_cache()

    results: Dict[str, Any] = {}
    try:
        for wav_path, orig in zip(wavs, args.audio):
            if args.diarize and pipe:
                diar = pipe(wav_path)
                raw_segments = []
                for turn, _, speaker in diar.itertracks(yield_label=True):
                    if args.in_memory:
                        data, sr = extract_segment_wave(wav_path, turn.start, turn.end)
                        raw = model.recognize_wav([data], [len(data)],
                            language=None if args.language=='auto' else args.language)
                    else:
                        tmpf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                        tmpf.close()
                        TMP_FILES.append(Path(tmpf.name))
                        run_ffmpeg([
                            "-i", wav_path, "-avoid_negative_ts", "1",
                            "-ss", str(turn.start), "-to", str(turn.end)
                        ], [tmpf.name])
                        raw = model.recognize([tmpf.name],
                            language=None if args.language=='auto' else args.language)
                    items = list(raw) if not isinstance(raw, list) else raw
                    txt = " ".join(item.text if hasattr(item, "text") else str(item)
                                     for item in items)
                    raw_segments.append({"speaker": speaker, "start": turn.start,
                                         "end": turn.end, "text": txt})
                merged = merge_contiguous(raw_segments)
                for seg in merged:
                    seg["text"] = replace_fn(punct_fn(seg["text"]))
                results[orig] = merged
            else:
                chunks = chunk_audio(wav_path, args.chunk_size)
                raw_texts = []
                for ch in chunks:
                    raw = model.recognize([ch],
                        language=None if args.language=='auto' else args.language)
                    items = list(raw) if not isinstance(raw, list) else raw
                    raw_texts.append(" ".join(
                        item.text if hasattr(item,'text') else str(item)
                        for item in items))
                full_raw = " ".join(raw_texts)
                results[orig] = replace_fn(punct_fn(full_raw))
    finally:
        cleanup_tmp()

    elapsed = time.perf_counter() - t0
    out = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(out)
        print(f"[✓] Сохранено: {args.output}  ⏱ {elapsed:.2f}s")
    else:
        print(out)
        print(f"⏱ {elapsed:.2f}s")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
