import re
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

IEMOCAP_ROOT = Path(
    r"C:\Users\jafri\Downloads\IEMOCAP_full_release_withoutVideos\IEMOCAP_full_release"
)

OUTPUT_DIR = Path("data")

TARGET_LABELS = {
    "Anger": "Angry",
    "Happiness": "Happy",
    "Excited": "Happy",
    "Sadness": "Sad",
}

LABEL_TO_IDX = {"Angry": 0, "Happy": 1, "Sad": 2}

# Session-level split
TRAIN_SESSIONS = {"Session3", "Session4", "Session5"}
VAL_SESSIONS = {"Session1"}
TEST_SESSIONS = {"Session2"}


# ============================================================
# 2. HELPER PARSERS (TIMESTAMPS & TRANSCRIPTS)
# ============================================================


def parse_transcripts(transcript_file):
  """Parses dialogue transcript file to map utterance_id -> text string and timestamps."""
  utterance_meta = {}
  if not transcript_file.exists():
    return utterance_meta

  with open(transcript_file, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
      line = line.strip()
      # Match pattern: Ses01F_impro01_F000 [006.2900-008.2357]: Text transcript...
      match = re.match(
          r"^([A-Za-z0-9_]+)\s+\[(\d+\.\d+)-(\d+\.\d+)\]:\s*(.*)$", line
      )
      if match:
        utt_id, start_t, end_t, text = match.groups()
        utterance_meta[utt_id] = {
            "start_time": float(start_t),
            "end_time": float(end_t),
            "text_transcript": text.strip(),
        }
  return utterance_meta


def find_evaluator_files(dialog_dir):
  categorical_dir = dialog_dir / "EmoEvaluation" / "Categorical"
  if not categorical_dir.exists():
    return []
  return list(categorical_dir.glob("*_e*_cat.txt"))


def parse_annotation_line(line):
  line = line.strip()
  if not line or line.startswith("#"):
    return None
  parts = line.split(maxsplit=1)
  if len(parts) < 2:
    return None
  utterance_id = parts[0]
  annotation_text = parts[1]
  emotions = re.findall(r":([A-Za-z]+)", annotation_text)
  return utterance_id, emotions


def get_target_emotion(emotions):
  if len(emotions) != 1:
    return None
  return TARGET_LABELS.get(emotions[0])


def collect_dialogue_annotations(dialog_dir, dialogue_name):
  evaluator_files = find_evaluator_files(dialog_dir)
  matching_files = [
      f for f in evaluator_files if f.name.startswith(dialogue_name + "_e")
  ]
  annotations = defaultdict(list)

  for evaluator_file in matching_files:
    with open(evaluator_file, "r", encoding="utf-8") as f:
      for line in f:
        parsed = parse_annotation_line(line)
        if parsed is None:
          continue
        utterance_id, emotions = parsed
        target = get_target_emotion(emotions)
        annotations[utterance_id].append(target)

  return annotations, matching_files


def get_split(session):
  if session in TRAIN_SESSIONS:
    return "train"
  if session in VAL_SESSIONS:
    return "validation"
  if session in TEST_SESSIONS:
    return "test"
  raise ValueError(f"Session {session} has no split assignment.")


# ============================================================
# 3. MAIN MANIFEST GENERATOR
# ============================================================


def main():
  selected_rows = []
  dialogues_processed = 0

  print("=" * 70)
  print("IEMOCAP MANIFEST GENERATION (ENHANCED)")
  print("=" * 70)

  for session_number in range(1, 6):
    session = f"Session{session_number}"
    session_dir = IEMOCAP_ROOT / session / "dialog"
    wav_dir = session_dir / "wav"

    if not wav_dir.exists():
      raise FileNotFoundError(f"WAV directory not found:\n{wav_dir}")

    split = get_split(session)
    wav_files = sorted(wav_dir.glob("*.wav"))

    for wav_file in wav_files:
      dialogue_name = wav_file.stem

      # Parse transcript file for timestamps and text
      transcript_file = (
          session_dir / "transcriptions" / f"{dialogue_name}.txt"
      )
      transcript_data = parse_transcripts(transcript_file)

      annotations, evaluator_files = collect_dialogue_annotations(
          session_dir, dialogue_name
      )
      dialogues_processed += 1

      if len(evaluator_files) != 3:
        raise ValueError(
            f"{dialogue_name} has {len(evaluator_files)} evaluator files"
            " instead of 3."
        )

      for utterance_id, labels in annotations.items():
        if len(labels) != 3:
          continue

        # Strict 3/3 consensus check
        if (
            labels[0] is None
            or labels[0] != labels[1]
            or labels[1] != labels[2]
        ):
          continue

        label = labels[0]

        speaker_match = re.match(r"(Ses\d+[FM])_", utterance_id)
        if not speaker_match:
          raise ValueError(f"Could not determine speaker for {utterance_id}")
        speaker = speaker_match.group(1)

        # Extract timestamps and text
        meta = transcript_data.get(utterance_id, {})
        start_time = meta.get("start_time", None)
        end_time = meta.get("end_time", None)
        text_transcript = meta.get("text_transcript", "")

        selected_rows.append({
            "utterance_id": utterance_id,
            "session": session,
            "speaker_id": speaker,
            "dialogue": dialogue_name,
            "label": label,
            "label_idx": LABEL_TO_IDX[label],
            "split": split,
            "start_time": start_time,
            "end_time": end_time,
            "text_transcript": text_transcript,
            "audio_source_path": str(wav_file.resolve()),
        })

  # DataFrame Construction
  df = pd.DataFrame(selected_rows)
  df = df.sort_values(["split", "session", "dialogue", "utterance_id"]).reset_index(
      drop=True
  )

  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  manifest_file = OUTPUT_DIR / "iemocap_manifest.csv"
  df.to_csv(manifest_file, index=False)

  print(f"\nManifest successfully created with {len(df)} rows!")
  print(f"Saved to: {manifest_file.resolve()}\n")

  # Verification Checks
  print("=" * 70)
  print("VERIFICATION CHECKS")
  print("=" * 70)
  print(f"Total Rows: {len(df)}")
  print("\nSplit Distribution:\n", df["split"].value_counts())
  print(
      "\nSplit x Label:\n",
      pd.crosstab(df["split"], df["label"])[["Angry", "Happy", "Sad"]],
  )

  # Check missing timestamps
  missing_ts = df["start_time"].isna().sum()
  if missing_ts == 0:
    print("\nPASS: All utterances have start/end timestamps!")
  else:
    print(f"\nFAIL: {missing_ts} utterances are missing timestamps!")


if __name__ == "__main__":
  main()