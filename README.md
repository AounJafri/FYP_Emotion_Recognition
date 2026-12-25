# Multimodal Emotion Recognition (Audio + Text)

A bimodal deep learning Final Year Project (FYP) that combines **speech acoustics** and **spoken text semantics** using an attention-based fusion architecture (`AudioTextFusion`) to classify human emotions into three categories: **Angry**, **Happy**, and **Sad**. It includes an interactive **Gradio** web application for real-time inference and learned modality attention visualization.

---

## Problem Statement

Unimodal emotion recognition systems struggle with ambiguity:

- **Audio-only models** can be misled by background noise, speaker variability, or neutral delivery of emotionally charged words.
- **Text-only models** miss vocal cues such as tone, pitch, sarcasm, and intensity that completely change the meaning of a sentence.

---

## Objective

This project addresses those limitations by building an end-to-end **bimodal Audio–Text Fusion pipeline** that:

1. Extracts both acoustic and linguistic features from raw spoken audio.
2. Dynamically balances both modalities using a **learned attention fusion layer** so the model relies more heavily on whichever modality is more informative for a given utterance.
3. Provides an accessible, interactive web interface (`app.py`) for testing predictions and inspecting model behavior.

---

## System Architecture

The inference and training pipeline processes audio through two parallel branches before fusing them for classification:

| Component                | Technology / Model                    | Role                                                                                                                     |
| :----------------------- | :------------------------------------ | :----------------------------------------------------------------------------------------------------------------------- |
| **Speech Transcription** | OpenAI Whisper (`base`)               | Transcribes raw input audio into text for the linguistic branch.                                                         |
| **Audio Branch**         | 40-band Mel-Spectrogram + AlexNet     | Converts raw waveforms into 40-band Mel-spectrograms and extracts deep acoustic representations.                         |
| **Text Branch**          | RoBERTa Tokenization + RoBERTa-BiLSTM | Tokenizes transcribed speech and captures contextual and sequential semantic features.                                   |
| **Fusion & Classifier**  | `AudioTextFusion` (PyTorch)           | Applies learned modality attention weights across audio and text embeddings to predict **Angry**, **Happy**, or **Sad**. |
| **Web Interface**        | Gradio (`app.py`)                     | Local interactive UI displaying predicted emotion, class probabilities, transcript, and modality attention weights.      |

---

## Project Structure

- `checkpoints/` — Trained PyTorch model weights (e.g., `AudioTextFusion`) — excluded from Git
- `data/` — Raw and preprocessed audio/text datasets — excluded from Git
- `models/` — Model architectures (AlexNet, RoBERTa-BiLSTM, `AudioTextFusion`)
- `results/` — Evaluation metrics, confusion matrices, plots, and experiment outputs
- `scripts/` — Preprocessing, training, evaluation, and utility scripts
- `app.py` — Main Gradio web application entry point
- `requirements.txt` — Python dependencies
- `.gitignore` — Excludes `.venv/`, `__pycache__/`, `checkpoints/`, `data/`, and media files
- `README.md` — Project documentation

> **Note:** Large files (`checkpoints/`, `data/`, `.venv/`, and `__pycache__/`) are intentionally ignored by Git to keep the repository lightweight. Download the trained model weights from the **Releases** tab on GitHub.

---

## Prerequisites

- **Python 3.12** (recommended)
- **Git**
- **FFmpeg** (required by Whisper for decoding various audio formats)
- **Optional:** NVIDIA GPU with CUDA for faster training and inference (runs on CPU as well)

---

## Setup & Installation (Windows / PowerShell)

1. **Clone the repository:** `git clone https://github.com/<your-username>/FYP_Emotion_Recognition.git` `cd FYP_Emotion_Recognition`

2. **Create and activate a virtual environment:** `python -m venv .venv` `.\.venv\Scripts\Activate.ps1` _(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` first.)_

3. **Install dependencies:** `pip install --upgrade pip` `pip install -r requirements.txt`

4. **Download model checkpoints:**
   - Go to the repository's **Releases** page on GitHub.
   - Download the trained `AudioTextFusion` checkpoint asset(s).
   - Place them inside the `checkpoints/` folder in the project root.

---

## How to Run the Project

### Launch the Gradio Web Demo

With your virtual environment activated and checkpoints placed in `checkpoints/`, run:

`python app.py`

Open the local URL printed in your terminal (typically `http://127.0.0.1:7860`) in your browser. From the UI, you can:

1. Upload an audio clip or record speech directly.
2. View the automatic **Whisper** transcription.
3. Inspect the predicted emotion (**Angry**, **Happy**, or **Sad**) and confidence distribution.
4. Examine the **learned modality attention weights** showing how much the model relied on audio vs. text.

### Working with Scripts & Results

- **`scripts/`** — Contains the standalone scripts for dataset preparation (Mel-spectrogram extraction and tokenization), training, and model evaluation. Run them from the project root so relative paths to `data/`, `models/`, and `checkpoints/` resolve correctly.
- **`models/`** — Houses the modular PyTorch definitions for the audio encoder, text encoder, and attention fusion layers.
- **`results/`** — Stores generated evaluation artifacts such as classification reports, loss/accuracy curves, and confusion matrices.

---

## Reproducibility Notes

- Ensure `data/` follows the directory layout expected by the scripts in `scripts/` if you plan to retrain from scratch.
- Because the app integrates **Whisper `base`** and **RoBERTa**, the first run will automatically download their pretrained weights via Hugging Face / Whisper caches if they are not already present locally.

---

## Author

**Aoun Jafri** B.E. Software Engineering — Final Year Project (November 2026)

- Focus Areas: Deep Learning, Multimodal AI, Audio-Text Fusion, PyTorch
- Check the repository **Releases** section for pretrained checkpoints.

---

## License

This project is intended for academic and portfolio demonstration purposes. Add an explicit license (such as MIT) if you plan to allow open-source reuse. Dataset usage remains subject to the licenses of the respective source corpora.
