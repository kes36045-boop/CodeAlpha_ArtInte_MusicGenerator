# Muse — AI Music Studio

Muse is a local MIDI music generator. Upload MIDI tracks from styles such as classical or jazz, train a small LSTM on their note sequences, and generate a new phrase to preview or export.

## Features

- Upload multiple `.mid` or `.midi` files as your training corpus.
- Parse note events with `mido` and train a next-pitch LSTM with NumPy.
- Control the context window, training epochs, generation length, creativity, and tempo.
- Listen to a synthesized WAV preview and download the composition as MIDI or WAV.
- Keep training and generation on your machine; no pretrained model or external service is used.

The generated MIDI uses equal-length notes. The WAV player/download is a simple synthesized tone preview; use the MIDI in a DAW or notation app for instrument sounds and further editing.

## Run locally

Python 3.10 or newer is recommended. The LSTM uses NumPy and runs locally on the CPU.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload MIDI files you own or are licensed to use. For useful training, include tracks with at least 25 notes when using the default context window. Training is performed locally on the CPU and the uploaded corpus remains in the current Streamlit session.

## Run tests

```powershell
python -m unittest discover -s tests
```
