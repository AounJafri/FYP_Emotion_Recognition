"""Local Gradio interface for the Audio + Text Emotion Recognition System.

Place this file in the project root (next to models/, scripts/, checkpoints/).
Run from the activated project virtual environment with: python app.py
"""

from pathlib import Path
import html
import traceback

import gradio as gr

from scripts.inference_engine import EmotionInferenceEngine


PROJECT_ROOT = Path(__file__).resolve().parent
APP_TITLE = "Moodsignal | Emotion Intelligence"
MAX_UPLOAD_MB = 100

# Load the neural models once when the app starts, not for every interaction.
print("\n[MoodSignal] Initializing inference engine. First launch may take a moment...\n")
ENGINE = EmotionInferenceEngine()
print("\n[MoodSignal] Ready. Open the local Gradio URL shown below.\n")


EMOTION_STYLE = {
    "Angry": ("😡", "#FF5A6A"),
    "Happy": ("😊", "#FFC145"),
    "Sad": ("😢", "#5E8BFF"),
}

LOGO_SVG = """<svg width="38" height="38" viewBox="0 0 38 38" aria-hidden="true">
<rect x="4" y="14" width="7" height="16" rx="3.5" fill="#FF5A6A"/>
<rect x="15.5" y="5" width="7" height="28" rx="3.5" fill="#FFC145"/>
<rect x="27" y="11" width="7" height="20" rx="3.5" fill="#5E8BFF"/></svg>"""


CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=DM+Sans:wght@400;500;600&display=swap');

:root {
  --bg: #120E1C;
  --panel: #1B1528;
  --panel2: #241C36;
  --line: #382C55;
  --tx: #EFEAFB;
  --mute: #9C92B5;
  --vio: #9B7BFF;
  --aud: #3DD6C6;
  --txt: #FF7AC6;
}

/* Re-point Gradio's own dark-mode variables so native components match. */
.dark {
  --body-background-fill: #120E1C !important;
  --background-fill-primary: #1B1528 !important;
  --background-fill-secondary: #241C36 !important;
  --block-background-fill: #1B1528 !important;
  --input-background-fill: #241C36 !important;
  --border-color-primary: #382C55 !important;
  --block-border-color: #382C55 !important;
  --body-text-color: #EFEAFB !important;
  --block-label-text-color: #9C92B5 !important;
  --block-title-text-color: #EFEAFB !important;
  --color-accent: #9B7BFF !important;
}

body, .gradio-container {
  background: radial-gradient(1200px 500px at 85% -10%, #2A1B4D 0%, transparent 60%), var(--bg) !important;
  color: var(--tx) !important;
  font-family: 'DM Sans', sans-serif !important;
}
.gradio-container { 
  width: 100% !important; 
  margin: 0 !important; 
  padding: 20px 24px !important; 
}
footer:not(.footer-note) { display: none !important; }

/* Header */
#top-row { align-items: center !important; margin-bottom: 12px; }
.brand { display: flex; gap: 14px; align-items: center; }
.brand-name { font: 800 30px/1 'Bricolage Grotesque', sans-serif; letter-spacing: -.02em; color: var(--tx); }
.brand-sub { color: var(--mute); font-size: 14px; margin-top: 5px; }
#clear-btn { max-width: 190px; margin-left: auto; }
#clear-btn button, button#clear-btn {
  min-height: 42px; background: transparent !important; color: var(--tx) !important;
  border: 1px solid var(--line) !important; border-radius: 999px !important; font-weight: 600 !important;
}
#clear-btn button:hover, button#clear-btn:hover { border-color: #FF5A6A !important; color: #FF8A96 !important; }

/* Panels */
.panel {
  background: var(--panel) !important; border: 1px solid var(--line) !important;
  border-radius: 24px !important; padding: 20px !important; min-width: 0 !important;
}
.step { display: flex; gap: 12px; align-items: center; margin: 2px 0 4px; }
.num {
  width: 28px; height: 28px; border-radius: 9px; background: var(--panel2); border: 1px solid var(--line);
  display: grid; place-items: center; font: 700 14px 'Bricolage Grotesque', sans-serif; color: var(--vio); flex: none;
}
.step-t { font: 700 17px 'Bricolage Grotesque', sans-serif; color: var(--tx); }
.step-h { color: var(--mute); font-size: 13px; }
.helper { margin: 6px 0 0; color: var(--mute); font-size: 12px; line-height: 1.6; }

.panel textarea, .panel input { border-radius: 12px !important; }
.panel textarea:focus { border-color: var(--vio) !important; box-shadow: 0 0 0 3px #9B7BFF33 !important; }
.panel .audio-container { border-radius: 14px !important; }

/* Buttons */
#transcribe-btn, #predict-btn { width: 100%; }
#transcribe-btn button, button#transcribe-btn {
  min-height: 44px; background: var(--panel2) !important; color: var(--tx) !important;
  border: 1px solid var(--line) !important; border-radius: 12px !important; font-weight: 600 !important;
}
#predict-btn button, button#predict-btn {
  min-height: 52px; background: var(--vio) !important; color: #140E26 !important; border: none !important;
  border-radius: 14px !important; font: 700 16px 'Bricolage Grotesque', sans-serif !important;
}
#predict-btn button:hover, button#predict-btn:hover { filter: brightness(1.1); }

/* Status badge (the Markdown component, styled as a pill) */
#status { min-height: 0; }
#status p, #status {
  display: inline-block; margin: 0; padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 600;
  background: var(--panel2); border: 1px solid var(--line); color: var(--mute) !important;
}
#status-wrap { display: flex; justify-content: flex-end; }

/* Results */
#result-card { width: 100%; min-width: 0; overflow-wrap: anywhere; color: var(--tx); }
.idle-wrap { min-height: 400px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; gap: 8px; }
.wave { display: flex; align-items: center; gap: 6px; height: 56px; margin-bottom: 18px; }
.wave b { width: 6px; border-radius: 3px; background: linear-gradient(#FF5A6A, #FFC145 50%, #5E8BFF); opacity: .35; }
.idle-t { font: 700 22px 'Bricolage Grotesque', sans-serif; color: var(--tx); }
.idle-h { color: var(--mute); max-width: 320px; font-size: 14px; line-height: 1.6; }

.hero { display: flex; align-items: center; gap: 22px; margin-bottom: 6px; }
.ring { position: relative; width: 132px; height: 132px; flex: none; filter: drop-shadow(0 0 10px var(--c)); }
.ring svg { transform: rotate(-90deg); width: 100%; height: 100%; }
.ring circle { fill: none; stroke-width: 9; }
.ring .bg { stroke: var(--panel2); }
.ring .fg { stroke: var(--c); stroke-linecap: round; stroke-dasharray: var(--C); stroke-dashoffset: var(--C);
  animation: ring-fill 1.1s .1s cubic-bezier(.2,.8,.2,1) forwards; }
@keyframes ring-fill { to { stroke-dashoffset: var(--off); } }
.emoji { position: absolute; inset: 0; display: grid; place-items: center; font-size: 54px; }
.lab { font: 800 46px/1 'Bricolage Grotesque', sans-serif; letter-spacing: -.02em; color: var(--c); }
.conf { color: var(--mute); margin-top: 8px; }
.conf b { color: var(--tx); font: 700 22px 'Bricolage Grotesque', sans-serif; }
.sec { font: 700 14px 'Bricolage Grotesque', sans-serif; color: var(--mute); margin: 20px 0 10px; }
.prow { display: grid; grid-template-columns: 96px minmax(0, 1fr) 62px; gap: 12px; align-items: center; margin-bottom: 9px; font-size: 14px; }
.prow em { font-style: normal; text-align: right; color: var(--mute); font-variant-numeric: tabular-nums; }
.ptrack { height: 9px; border-radius: 9px; background: var(--panel2); overflow: hidden; }
.pfill { height: 100%; border-radius: 9px; }
.split { display: flex; height: 36px; gap: 3px; }
.split div { display: grid; place-items: center; font: 700 14px 'Bricolage Grotesque', sans-serif; color: #0F0A1C; min-width: 46px; }
.sa { background: var(--aud); border-radius: 12px 4px 4px 12px; }
.st { background: var(--txt); border-radius: 4px 12px 12px 4px; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 20px; margin-top: 10px; font-size: 13px; color: var(--mute); }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 7px; }
.da { background: var(--aud); } .dt { background: var(--txt); }
.disclaimer { margin: 16px 0 0; color: var(--mute); font-size: 11px; line-height: 1.6; }

.footer-note { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; padding: 16px 0 6px; margin-top: 16px;
  border-top: 1px solid var(--line); color: var(--mute); font-size: 11px; }

@media (max-width: 760px) {
  .gradio-container { padding: 12px !important; }
  .hero { flex-direction: column; align-items: flex-start; }
  .prow { grid-template-columns: 80px minmax(0, 1fr) 54px; gap: 8px; }
}
@media (prefers-reduced-motion: reduce) {
  .ring .fg { animation: none; stroke-dashoffset: var(--off); }
}
"""

FORCE_DARK_JS = "() => { document.body.classList.add('dark'); }"


def _step(number, title, hint):
    return (
        f'<div class="step"><span class="num">{number}</span><div>'
        f'<div class="step-t">{html.escape(title)}</div><div class="step-h">{html.escape(hint)}</div>'
        f'</div></div>'
    )


def _empty_result():
    bars = "".join(
        f'<b style="height:{h}px"></b>'
        for h in [14, 26, 18, 38, 22, 46, 30, 16, 40, 24, 34, 12, 28, 20, 36, 16, 26, 14]
    )
    return f"""<div id="result-card"><div class="idle-wrap">
      <div class="wave">{bars}</div>
      <div class="idle-t">Awaiting analysis</div>
      <div class="idle-h">Add audio, check the transcript, then press Analyze emotion.</div>
    </div></div>"""


def _render_result(result):
    emotion = str(result.get("emotion", "Unknown"))
    confidence = max(0.0, min(1.0, float(result.get("confidence", 0.0))))
    probabilities = result.get("probabilities", {})
    weights = result.get("modality_weights", {})
    emotion_safe = html.escape(emotion)
    icon, color = EMOTION_STYLE.get(emotion, ("🎧", "#9B7BFF"))

    circumference = 2 * 3.14159 * 54
    offset = circumference * (1 - confidence)

    probability_rows = []
    for label in ("Angry", "Happy", "Sad"):
        value = max(0.0, min(1.0, float(probabilities.get(label, 0.0))))
        l_icon, l_color = EMOTION_STYLE[label]
        probability_rows.append(
            f'<div class="prow"><span>{l_icon} {html.escape(label)}</span>'
            f'<div class="ptrack"><div class="pfill" style="width:{value * 100:.4f}%;background:{l_color}"></div></div>'
            f'<em>{value * 100:.2f}%</em></div>'
        )

    audio_weight = max(0.0, min(1.0, float(weights.get("audio", 0.0))))
    text_weight = max(0.0, min(1.0, float(weights.get("text", 0.0))))
    total = (audio_weight + text_weight) or 1.0
    audio_share = audio_weight / total * 100
    text_share = text_weight / total * 100

    return f"""<div id="result-card"><div style="--c:{color}">
      <div class="hero">
        <div class="ring"><svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="54" class="bg"/>
          <circle cx="60" cy="60" r="54" class="fg" style="--C:{circumference:.1f};--off:{offset:.1f}"/></svg>
          <span class="emoji">{icon}</span></div>
        <div><div class="lab">{emotion_safe}</div>
          <div class="conf"><b>{confidence * 100:.2f}%</b> confidence</div></div>
      </div>
      <div class="sec">Class probabilities</div>
      {''.join(probability_rows)}
      <div class="sec">Learned modality weights</div>
      <div class="split">
        <div class="sa" style="flex:{audio_share:.4f} 1 0">{audio_weight * 100:.1f}%</div>
        <div class="st" style="flex:{text_share:.4f} 1 0">{text_weight * 100:.1f}%</div>
      </div>
      <div class="legend"><span><i class="da"></i>Audio tone (AlexNet)</span><span><i class="dt"></i>Transcript (RoBERTa)</span></div>
      <p class="disclaimer">Probabilities and confidence are model outputs, not guarantees of correctness. Modality weights describe the fusion layer's learned weighting; they are not causal explanations of emotion.</p>
    </div></div>"""


def _choose_audio(upload_path, microphone_path):
    """Prefer a newly recorded clip; otherwise use the uploaded file."""
    return microphone_path or upload_path


def transcribe_audio(upload_path, microphone_path):
    audio_path = _choose_audio(upload_path, microphone_path)
    if not audio_path:
        return "", "Choose an audio file or record a clip first."
    try:
        transcript = ENGINE.transcribe(audio_path)
        return transcript, "Transcript ready. Review or edit it before prediction."
    except Exception as exc:
        print("[MoodSignal] Transcription error:\n", traceback.format_exc())
        return "", f"Transcription failed: {exc}"


def predict_emotion(upload_path, microphone_path, transcript):
    audio_path = _choose_audio(upload_path, microphone_path)
    if not audio_path:
        return _empty_result(), "Please upload an audio file or record a clip first."
    if not transcript or not transcript.strip():
        return _empty_result(), "Add a transcript or use ‘Transcribe audio’ first."
    try:
        result = ENGINE.predict(audio_path, transcript)
        return _render_result(result), "Analysis complete. You can edit the transcript and run it again."
    except Exception as exc:
        print("[MoodSignal] Prediction error:\n", traceback.format_exc())
        return _empty_result(), f"Prediction failed: {exc}"


def clear_session():
    return None, None, "", _empty_result(), "Session cleared. Add a new audio clip when ready."


with gr.Blocks(title=APP_TITLE, theme=gr.themes.Base(), css=CSS, js=FORCE_DARK_JS) as demo:
    # Header: brand on the left, Clear session always visible at the top right.
    with gr.Row(elem_id="top-row"):
        gr.HTML(
            f'<div class="brand">{LOGO_SVG}<div><div class="brand-name">MoodSignal</div>'
            f'<div class="brand-sub">Emotion from how it sounds and what it says</div></div></div>'
        )
        clear_btn = gr.Button("Clear session", elem_id="clear-btn", size="sm")

    with gr.Row(equal_height=False):
        # Left column: inputs
        with gr.Column(scale=6, min_width=0, elem_classes=["panel"]):
            gr.HTML(_step(1, "Add audio", "Upload a file or record with your microphone."))
            with gr.Tabs():
                with gr.Tab("Upload a file"):
                    upload_audio = gr.Audio(
                        label="Upload audio",
                        sources=["upload"],
                        type="filepath",
                        format="wav",
                        interactive=True,
                    )
                with gr.Tab("Record with microphone"):
                    microphone_audio = gr.Audio(
                        label="Record audio",
                        sources=["microphone"],
                        type="filepath",
                        format="wav",
                        interactive=True,
                    )
            gr.HTML('<p class="helper">If both are filled, the recorded clip is used. Allow microphone access in your browser to record.</p>')

            gr.HTML(_step(2, "Check the transcript", "Transcribe automatically, then correct any mistakes."))
            transcribe_btn = gr.Button("Transcribe audio", elem_id="transcribe-btn")
            transcript_input = gr.Textbox(
                label="Transcript text",
                placeholder="Click ‘Transcribe audio’ to generate a transcript, or type one here…",
                lines=4,
                max_lines=8,
                show_copy_button=True,
            )
            predict_btn = gr.Button("Analyze emotion", elem_id="predict-btn")

        # Right column: results
        with gr.Column(scale=5, min_width=0, elem_classes=["panel"]):
            gr.HTML(_step(3, "Readout", "Prediction, confidence and fusion weights."))
            result_html = gr.HTML(value=_empty_result())
            with gr.Row(elem_id="status-wrap"):
                status = gr.Markdown("Ready when you are — add an audio clip to begin.", elem_id="status")

    gr.HTML(
        '<footer class="footer-note"><span>MOODSIGNAL / RESEARCH PROTOTYPE</span>'
        '<span>ANGRY · HAPPY · SAD</span><span>NOT A CLINICAL ASSESSMENT</span></footer>'
    )

    transcribe_btn.click(
        fn=transcribe_audio,
        inputs=[upload_audio, microphone_audio],
        outputs=[transcript_input, status],
    )
    predict_btn.click(
        fn=predict_emotion,
        inputs=[upload_audio, microphone_audio, transcript_input],
        outputs=[result_html, status],
    )
    clear_btn.click(
        fn=clear_session,
        inputs=[],
        outputs=[upload_audio, microphone_audio, transcript_input, result_html, status],
    )


if __name__ == "__main__":
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7861,
        inbrowser=True,
        share=False,
    )