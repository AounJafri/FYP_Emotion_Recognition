
from pathlib import Path
from collections import Counter, defaultdict
import re
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

IEMOCAP_ROOT = Path(
    r"C:\Users\jafri\Downloads\IEMOCAP_full_release_withoutVideos\IEMOCAP_full_release"
)

TARGET_LABELS = {
    "Anger": "Angry",
    "Happiness": "Happy",
    "Excited": "Happy",
    "Sadness": "Sad",
}


# ============================================================
# 2. FIND EVALUATOR FILES
# ============================================================

def find_evaluator_files(dialog_dir):
    """
    Find all categorical evaluator files.
    Evaluator IDs are discovered dynamically.
    """

    categorical_dir = dialog_dir / "EmoEvaluation" / "Categorical"

    if not categorical_dir.exists():
        return []

    return list(categorical_dir.glob("*_e*_cat.txt"))


# ============================================================
# 3. PARSE ANNOTATION LINE
# ============================================================

def parse_annotation_line(line):
    """
    Parse an IEMOCAP categorical annotation line.

    Example:

    Ses01F_impro01_F012 :Anger; ()

    Returns:

    ("Ses01F_impro01_F012", ["Anger"])

    Multi-label example:

    Ses01F_impro01_F005 :Frustration; :Anger; ()

    Returns:

    ("Ses01F_impro01_F005", ["Frustration", "Anger"])
    """

    line = line.strip()

    if not line or line.startswith("#"):
        return None

    # Get utterance ID before the first whitespace
    parts = line.split(maxsplit=1)

    if len(parts) < 2:
        return None

    utterance_id = parts[0]

    # IMPORTANT:
    # Search the ORIGINAL line/annotation portion for :Emotion
    annotation_text = parts[1]

    emotions = re.findall(
        r":([A-Za-z]+)",
        annotation_text
    )

    return utterance_id, emotions


# ============================================================
# 4. CONVERT TO TARGET EMOTION
# ============================================================

def get_target_emotion(emotions):
    """
    Accept only annotations containing exactly ONE emotion
    and that emotion must be one of our target emotions.

    Mapping:

    Anger      -> Angry
    Happiness  -> Happy
    Excited    -> Happy
    Sadness    -> Sad

    Multi-label annotations are rejected.
    """

    if len(emotions) != 1:
        return None

    emotion = emotions[0]

    return TARGET_LABELS.get(emotion)


# ============================================================
# 5. COLLECT ANNOTATIONS FOR ONE DIALOGUE
# ============================================================

def collect_dialogue_annotations(dialog_dir, dialogue_name):

    evaluator_files = find_evaluator_files(dialog_dir)

    matching_files = [
        f
        for f in evaluator_files
        if f.name.startswith(dialogue_name + "_e")
    ]

    annotations = defaultdict(list)

    for evaluator_file in matching_files:

        with open(
            evaluator_file,
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                parsed = parse_annotation_line(line)

                if parsed is None:
                    continue

                utterance_id, emotions = parsed

                target = get_target_emotion(emotions)

                annotations[utterance_id].append(target)

    return annotations, matching_files


# ============================================================
# 6. MAIN VERIFICATION
# ============================================================

def main():

    selected_rows = []

    session_summary = Counter()
    speaker_summary = Counter()
    class_summary = Counter()

    session_class_summary = Counter()
    speaker_class_summary = Counter()

    dialogue_summary = Counter()

    dialogues_processed = 0
    dialogues_with_wrong_evaluator_count = 0

    # Diagnostic counters
    total_utterances_seen = 0
    utterances_with_3_annotations = 0
    unanimous_target_count = 0

    print("=" * 70)
    print("IEMOCAP SELECTED SAMPLE VERIFICATION")
    print("=" * 70)

    # ========================================================
    # PROCESS SESSIONS
    # ========================================================

    for session_number in range(1, 6):

        session_name = f"Session{session_number}"
        session_dir = IEMOCAP_ROOT / session_name / "dialog"
        wav_dir = session_dir / "wav"

        if not wav_dir.exists():

            print(
                f"\nWARNING: WAV directory not found:\n"
                f"{wav_dir}"
            )

            continue

        wav_files = sorted(wav_dir.glob("*.wav"))

        for wav_file in wav_files:

            dialogue_name = wav_file.stem

            annotations, evaluator_files = (
                collect_dialogue_annotations(
                    session_dir,
                    dialogue_name
                )
            )

            dialogues_processed += 1

            # ------------------------------------------------
            # Verify exactly 3 evaluator files
            # ------------------------------------------------

            if len(evaluator_files) != 3:

                dialogues_with_wrong_evaluator_count += 1

                print(
                    f"WARNING: {dialogue_name} has "
                    f"{len(evaluator_files)} evaluator files:"
                )

                for file in evaluator_files:
                    print(f"    {file.name}")

            # ------------------------------------------------
            # Process utterances
            # ------------------------------------------------

            for utterance_id, labels in annotations.items():

                total_utterances_seen += 1

                # We require all three evaluator labels.
                if len(labels) != 3:
                    continue

                utterances_with_3_annotations += 1

                # ------------------------------------------------
                # Strict 3/3 consensus
                # ------------------------------------------------

                if (
                    labels[0] is not None
                    and labels[0] == labels[1]
                    and labels[1] == labels[2]
                ):

                    final_label = labels[0]

                    unanimous_target_count += 1

                else:
                    continue

                # ------------------------------------------------
                # Extract speaker
                # ------------------------------------------------

                speaker_match = re.match(
                    r"(Ses\d+[FM])_",
                    utterance_id
                )

                if not speaker_match:

                    print(
                        f"WARNING: Could not determine speaker "
                        f"for {utterance_id}"
                    )

                    continue

                speaker = speaker_match.group(1)

                # ------------------------------------------------
                # Store selected sample
                # ------------------------------------------------

                selected_rows.append(
                    {
                        "session": session_name,
                        "speaker": speaker,
                        "dialogue": dialogue_name,
                        "utterance_id": utterance_id,
                        "label": final_label,
                    }
                )

                # ------------------------------------------------
                # Update statistics
                # ------------------------------------------------

                session_summary[session_name] += 1
                speaker_summary[speaker] += 1
                class_summary[final_label] += 1

                session_class_summary[
                    (session_name, final_label)
                ] += 1

                speaker_class_summary[
                    (speaker, final_label)
                ] += 1

                dialogue_summary[dialogue_name] += 1

    # ============================================================
    # 7. DATAFRAME
    # ============================================================

    df = pd.DataFrame(
        selected_rows,
        columns=[
            "session",
            "speaker",
            "dialogue",
            "utterance_id",
            "label",
        ],
    )

    # ============================================================
    # 8. OVERALL RESULTS
    # ============================================================

    print("\n")
    print("=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)

    print(f"Dialogues processed              : {dialogues_processed}")
    print(f"Utterances examined              : {total_utterances_seen}")
    print(
        f"Utterances with 3 annotations    : "
        f"{utterances_with_3_annotations}"
    )
    print(
        f"Strict 3/3 target samples        : "
        f"{unanimous_target_count}"
    )

    print(
        f"Dialogues with evaluator count != 3 : "
        f"{dialogues_with_wrong_evaluator_count}"
    )

    # ============================================================
    # 9. CLASS DISTRIBUTION
    # ============================================================

    print("\n")
    print("=" * 70)
    print("CLASS DISTRIBUTION")
    print("=" * 70)

    total_selected = len(df)

    for label in ["Angry", "Happy", "Sad"]:

        count = class_summary[label]

        percentage = (
            count / total_selected * 100
            if total_selected > 0
            else 0
        )

        print(
            f"{label:8s}: {count:4d} "
            f"({percentage:5.1f}%)"
        )

    # ============================================================
    # 10. SESSION DISTRIBUTION
    # ============================================================

    print("\n")
    print("=" * 70)
    print("SESSION DISTRIBUTION")
    print("=" * 70)

    sessions = [
        "Session1",
        "Session2",
        "Session3",
        "Session4",
        "Session5",
    ]

    for session in sessions:

        print(
            f"{session:10s}: "
            f"{session_summary[session]:4d}"
        )

    # ============================================================
    # 11. SESSION × CLASS
    # ============================================================

    print("\n")
    print("=" * 70)
    print("SESSION × CLASS")
    print("=" * 70)

    session_class_table = pd.DataFrame(
        {
            "Angry": [
                session_class_summary[(s, "Angry")]
                for s in sessions
            ],
            "Happy": [
                session_class_summary[(s, "Happy")]
                for s in sessions
            ],
            "Sad": [
                session_class_summary[(s, "Sad")]
                for s in sessions
            ],
        },
        index=sessions,
    )

    print(session_class_table)

    # ============================================================
    # 12. SPEAKER DISTRIBUTION
    # ============================================================

    print("\n")
    print("=" * 70)
    print("SPEAKER DISTRIBUTION")
    print("=" * 70)

    for speaker in sorted(speaker_summary):

        print(
            f"{speaker:8s}: "
            f"{speaker_summary[speaker]:4d}"
        )

    # ============================================================
    # 13. SPEAKER × CLASS
    # ============================================================

    print("\n")
    print("=" * 70)
    print("SPEAKER × CLASS")
    print("=" * 70)

    speakers = sorted(speaker_summary)

    speaker_class_table = pd.DataFrame(
        {
            "Angry": [
                speaker_class_summary[(s, "Angry")]
                for s in speakers
            ],
            "Happy": [
                speaker_class_summary[(s, "Happy")]
                for s in speakers
            ],
            "Sad": [
                speaker_class_summary[(s, "Sad")]
                for s in speakers
            ],
        },
        index=speakers,
    )

    print(speaker_class_table)

    # ============================================================
    # 14. DIALOGUE STATISTICS
    # ============================================================

    print("\n")
    print("=" * 70)
    print("DIALOGUE STATISTICS")
    print("=" * 70)

    if len(dialogue_summary) > 0:

        counts = list(dialogue_summary.values())

        print(
            f"Dialogues containing selected samples : "
            f"{len(counts)}"
        )

        print(
            f"Minimum samples in dialogue            : "
            f"{min(counts)}"
        )

        print(
            f"Maximum samples in dialogue            : "
            f"{max(counts)}"
        )

        print(
            f"Average samples in dialogue            : "
            f"{sum(counts) / len(counts):.2f}"
        )

    else:

        print("No selected samples found.")

    # ============================================================
    # 15. BASIC SANITY CHECK
    # ============================================================

    print("\n")
    print("=" * 70)
    print("SANITY CHECK")
    print("=" * 70)

    if len(df) == 1769:

        print("PASS: Selected sample count = 1769")

    else:

        print(
            f"WARNING: Expected 1769 samples, "
            f"but found {len(df)}"
        )

    # Check that only our three classes exist.
    if len(df) > 0:

        unexpected = set(df["label"].unique()) - {
            "Angry",
            "Happy",
            "Sad",
        }

        if not unexpected:

            print("PASS: Only Angry / Happy / Sad are present.")

        else:

            print(
                f"WARNING: Unexpected labels found: "
                f"{unexpected}"
            )

    # ============================================================
    # 16. SAVE CSV
    # ============================================================

    output_file = Path(
        "selected_samples_verification.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("\n")
    print("=" * 70)
    print("OUTPUT")
    print("=" * 70)

    print(
        f"Verification CSV saved to:\n"
        f"{output_file.resolve()}"
    )

    print("\nVerification complete.")


if __name__ == "__main__":
    main()

