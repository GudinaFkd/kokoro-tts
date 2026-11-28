# Local Text-to-Speech with Kokoro-82M

A command-line reader that turns `.txt` or `.html` files into a single WAV file. It uses
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), a small open-weight TTS model, and runs
entirely offline with no API calls.

I use it to listen to papers, lecture notes and saved articles while I'm doing something else.

## Features

- **HTML cleanup.** BeautifulSoup strips `<script>`, `<style>`, `<noscript>` and `<svg>`, then
  whitespace is collapsed while paragraph breaks are kept, so a saved web page reads like the
  article instead of the page markup.
- **Paragraph-aware chunking.** Text is split on blank lines before synthesis, so the model gets
  natural units. The chunks are joined into one 24 kHz WAV.
- **Configurable voice, speed and accent** (American or British English).
- **Clear errors.** Missing files, empty input and invalid speeds return non-zero exit codes with a
  message instead of a traceback.

## Use

```sh
pip install -r requirements.txt
python speak.py article.html -o article.wav --voice af_heart --speed 1.1
```

| Flag | Default | |
|---|---|---|
| `-o/--output` | `speech.wav` | output path |
| `--voice` | `af_heart` | any Kokoro voice |
| `--speed` | `1.0` | e.g. `0.9`, `1.2` |
| `--language` | `a` | `a` = American, `b` = British English |

The first run downloads the model weights (~330 MB) from Hugging Face.
