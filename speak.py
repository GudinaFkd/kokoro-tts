from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from bs4 import BeautifulSoup
from kokoro import KPipeline


SAMPLE_RATE = 24_000


def read_input(path: Path) -> str:
    """Read plain text or extract readable text from an HTML file."""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise RuntimeError(f"Could not read {path}: {exc}") from exc

    if path.suffix.lower() in {".html", ".htm"}:
        soup = BeautifulSoup(raw, "html.parser")

        for unwanted in soup(["script", "style", "noscript", "svg"]):
            unwanted.decompose()

        raw = soup.get_text(separator="\n")

    # Remove excessive whitespace while keeping paragraph boundaries.
    lines = [" ".join(line.split()) for line in raw.splitlines()]
    text = "\n".join(line for line in lines if line)

    if not text.strip():
        raise ValueError("The input file contains no readable text.")

    return text


def synthesize(
    text: str,
    output_path: Path,
    voice: str,
    speed: float,
    language: str,
) -> None:
    """Generate speech and combine Kokoro's chunks into one WAV file."""
    pipeline = KPipeline(lang_code=language)

    generator = pipeline(
        text,
        voice=voice,
        speed=speed,
        split_pattern=r"\n+",
    )

    chunks: list[np.ndarray] = []

    for index, (_graphemes, _phonemes, audio) in enumerate(generator, start=1):
        print(f"Generating section {index}...")
        chunks.append(np.asarray(audio, dtype=np.float32))

    if not chunks:
        raise RuntimeError("Kokoro did not generate any audio.")

    combined_audio = np.concatenate(chunks)
    sf.write(output_path, combined_audio, SAMPLE_RATE)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read a TXT or HTML file using local Kokoro TTS."
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Input .txt, .html, or .htm file",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("speech.wav"),
        help="Output WAV file; default: speech.wav",
    )

    parser.add_argument(
        "--voice",
        default="af_heart",
        help="Kokoro voice name; default: af_heart",
    )

    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Reading speed; for example 0.9 or 1.2",
    )

    parser.add_argument(
        "--language",
        default="a",
        help="'a' for American English or 'b' for British English",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    if not args.input.is_file():
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        return 1

    if args.speed <= 0:
        print("Error: speed must be greater than zero.", file=sys.stderr)
        return 1

    try:
        text = read_input(args.input)
        synthesize(
            text=text,
            output_path=args.output,
            voice=args.voice,
            speed=args.speed,
            language=args.language,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())