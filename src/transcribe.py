import argparse
import io
import sys
import time
from pathlib import Path

from src.asr.whisper import DEFAULT_MODEL, Transcriber, load_audio


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    parser = argparse.ArgumentParser(description="перевод аудио в текст")
    parser.add_argument("files", nargs="+", help="аудиофайлы (.ogg, .mp3, .wav и другие)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", help="сохранить результат в текстовый файл")
    args = parser.parse_args()

    transcriber = Transcriber(args.model)
    lines = []
    for name in args.files:
        path = Path(name)
        start = time.perf_counter()
        audio = load_audio(path)
        text = transcriber([audio])[0]
        seconds = time.perf_counter() - start
        print(f"{path.name} ({len(audio) / 16000:.1f} с аудио, {seconds:.1f} с обработки)")
        print(text)
        print()
        lines.append(f"{path.name}\t{text}")
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
