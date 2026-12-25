from pathlib import Path
from collections import Counter, defaultdict
import re


# ============================================================
# CONFIGURATION
# ============================================================

# CHANGE THIS to the location of your IEMOCAP dataset.
IEMOCAP_ROOT = Path(r"C:\Users\jafri\Downloads\IEMOCAP_full_release_withoutVideos\IEMOCAP_full_release")

TARGET_LABELS = {
    "Anger": "Angry",
    "Happiness": "Happy",
    "Excited": "Happy",
    "Sadness": "Sad",
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_evaluator_files(dialogue_dir):
    """
    Find all categorical evaluator files for one dialogue.

    Example:
        Ses01F_impro01_e2_cat.txt
        Ses01F_impro01_e3_cat.txt
        Ses01F_impro01_e4_cat.txt

    Evaluator IDs are intentionally NOT hard-coded.
    """
    categorical_dir = dialogue_dir / "EmoEvaluation" / "Categorical"

    if not categorical_dir.exists():
        return []

    return sorted(categorical_dir.glob("*_e*_cat.txt"))


def extract_emotion(annotation):
    """
    Extract emotion names from an annotation line.

    Example:
        :Anger; ()
        -> ["Anger"]

        :Frustration; :Anger; ()
        -> ["Frustration", "Anger"]
    """
    emotions = re.findall(
        r":([A-Za-z]+)",
        annotation
    )

    return emotions


def read_annotations(annotation_file):
    """
    Read one evaluator's categorical annotation file.

    Returns:
        {
            "Ses01F_impro01_F012": ["Anger"],
            ...
        }
    """
    annotations = {}

    with annotation_file.open(
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        for line in f:
            line = line.strip()

            if not line:
                continue

            # Expected structure:
            # Ses01F_impro01_F012 :Anger; ()
            parts = line.split(None, 1)

            if len(parts) != 2:
                continue

            utterance_id = parts[0]
            annotation = parts[1]

            emotions = extract_emotion(annotation)

            if emotions:
                annotations[utterance_id] = emotions

    return annotations


def get_target_emotion(emotions):
    """
    Return the final target emotion only when the annotation
    contains exactly one of our three target emotions.

    Multi-label annotations are NOT treated as valid target labels.
    """
    if len(emotions) != 1:
        return None

    emotion = emotions[0]

    return TARGET_LABELS.get(emotion)


def parse_transcript(transcript_file):
    """
    Parse utterance IDs and timestamps from a transcript.

    Example:
        Ses01F_impro01_F000 [006.2901-008.2357]: Excuse me.

    Returns:
        {
            "Ses01F_impro01_F000": {
                "start": 6.2901,
                "end": 8.2357,
                "text": "Excuse me."
            }
        }
    """

    utterances = {}

    pattern = re.compile(
        r"^(\S+)\s+\[(\d+\.\d+)-(\d+\.\d+)\]:\s*(.*)$"
    )

    with transcript_file.open(
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        for line in f:
            line = line.strip()

            if not line:
                continue

            match = pattern.match(line)

            if not match:
                continue

            utterance_id = match.group(1)
            start = float(match.group(2))
            end = float(match.group(3))
            text = match.group(4)

            utterances[utterance_id] = {
                "start": start,
                "end": end,
                "text": text,
            }

    return utterances


# ============================================================
# MAIN INSPECTION
# ============================================================

def main():

    print("=" * 70)
    print("IEMOCAP DATASET INSPECTION")
    print("=" * 70)

    if not IEMOCAP_ROOT.exists():
        print("\nERROR:")
        print(f"IEMOCAP directory does not exist:\n{IEMOCAP_ROOT}")
        print("\nPlease update IEMOCAP_ROOT at the top of this script.")
        return

    print(f"\nIEMOCAP root:\n{IEMOCAP_ROOT}")

    # --------------------------------------------------------
    # Dataset-level counters
    # --------------------------------------------------------

    total_dialogues = 0
    total_audio_files = 0
    total_transcripts = 0
    total_evaluator_files = 0

    dialogues_with_three_evaluators = 0
    dialogues_with_other_evaluator_counts = Counter()

    all_utterance_ids = set()

    # Annotation statistics
    all_annotation_labels = Counter()
    excited_annotations = 0

    # Consensus statistics
    unanimous_counts = Counter()
    majority_counts = Counter()

    unanimous_samples = []
    majority_samples = []

    # Missing / mismatch statistics
    missing_transcripts = []
    missing_annotations = []

    # --------------------------------------------------------
    # Scan Sessions 1-5
    # --------------------------------------------------------

    for session_number in range(1, 6):

        session_dir = IEMOCAP_ROOT / f"Session{session_number}" / "dialog"

        if not session_dir.exists():
            print(f"\nWARNING: Session{session_number} not found:")
            print(session_dir)
            continue

        wav_dir = session_dir / "wav"
        transcript_dir = session_dir / "transcriptions"

        print(f"\nScanning Session {session_number}...")

        wav_files = sorted(wav_dir.glob("*.wav"))

        print(f"  Audio dialogue files: {len(wav_files)}")

        total_audio_files += len(wav_files)

        for wav_file in wav_files:

            dialogue_id = wav_file.stem

            total_dialogues += 1

            # ------------------------------------------------
            # Transcript
            # ------------------------------------------------

            transcript_file = transcript_dir / f"{dialogue_id}.txt"

            if transcript_file.exists():
                total_transcripts += 1
                transcript_data = parse_transcript(transcript_file)
            else:
                missing_transcripts.append(
                    f"Session{session_number}/{dialogue_id}"
                )
                transcript_data = {}

            # ------------------------------------------------
            # Evaluator files
            # ------------------------------------------------

            evaluator_files = find_evaluator_files(session_dir)

            # IMPORTANT:
            # The glob above finds all evaluator files in the
            # dialogue directory. We now keep only files for
            # this particular dialogue.

            evaluator_files = [
                f for f in evaluator_files
                if f.name.startswith(dialogue_id + "_e")
            ]

            evaluator_count = len(evaluator_files)

            total_evaluator_files += evaluator_count

            if evaluator_count == 3:
                dialogues_with_three_evaluators += 1
            else:
                dialogues_with_other_evaluator_counts[evaluator_count] += 1

            if evaluator_count == 0:
                continue

            # ------------------------------------------------
            # Read evaluator annotations
            # ------------------------------------------------

            evaluator_annotations = []

            for evaluator_file in evaluator_files:

                annotations = read_annotations(evaluator_file)

                evaluator_annotations.append(annotations)

                for emotions in annotations.values():

                    for emotion in emotions:
                        all_annotation_labels[emotion] += 1

                        if emotion == "Excited":
                            excited_annotations += 1

            # ------------------------------------------------
            # Collect all utterances appearing in annotations
            # ------------------------------------------------

            utterance_ids = set()

            for annotations in evaluator_annotations:
                utterance_ids.update(annotations.keys())

            all_utterance_ids.update(utterance_ids)

            # ------------------------------------------------
            # Evaluate consensus
            # ------------------------------------------------

            for utterance_id in utterance_ids:

                votes = []

                for annotations in evaluator_annotations:

                    if utterance_id not in annotations:
                        continue

                    emotions = annotations[utterance_id]

                    target_emotion = get_target_emotion(emotions)

                    votes.append(target_emotion)

                # We specifically need all THREE evaluators
                # to have a valid target label for 3/3 consensus.
                if len(evaluator_annotations) == 3:

                    complete_votes = []

                    for annotations in evaluator_annotations:

                        if utterance_id not in annotations:
                            complete_votes = []
                            break

                        target = get_target_emotion(
                            annotations[utterance_id]
                        )

                        if target is None:
                            complete_votes = []
                            break

                        complete_votes.append(target)

                    # ----------------------------------------
                    # 3/3 UNANIMOUS
                    # ----------------------------------------

                    if (
                        len(complete_votes) == 3
                        and len(set(complete_votes)) == 1
                    ):

                        emotion = complete_votes[0]

                        unanimous_counts[emotion] += 1

                        unanimous_samples.append(
                            (
                                utterance_id,
                                emotion
                            )
                        )

                    # ----------------------------------------
                    # 2/3 MAJORITY
                    # ----------------------------------------

                    if len(complete_votes) == 3:

                        vote_counts = Counter(complete_votes)

                        emotion, count = vote_counts.most_common(1)[0]

                        if count >= 2:

                            majority_counts[emotion] += 1

                            majority_samples.append(
                                (
                                    utterance_id,
                                    emotion
                                )
                            )

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n")
    print("=" * 70)
    print("DATASET STRUCTURE")
    print("=" * 70)

    print(f"Total dialogue WAV files:       {total_audio_files}")
    print(f"Total transcripts found:        {total_transcripts}")
    print(f"Total evaluator files found:    {total_evaluator_files}")

    print("\nEvaluator distribution per dialogue:")

    print(
        f"  Dialogues with exactly 3 evaluators: "
        f"{dialogues_with_three_evaluators}"
    )

    for count, number in sorted(
        dialogues_with_other_evaluator_counts.items()
    ):
        print(
            f"  Dialogues with {count} evaluators: "
            f"{number}"
        )

    # --------------------------------------------------------
    # Annotation labels
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("ANNOTATION LABEL COUNTS")
    print("=" * 70)

    for label, count in all_annotation_labels.most_common():

        print(
            f"{label:<20} {count}"
        )

    print(
        f"\nExcited annotations: {excited_annotations}"
    )

    # --------------------------------------------------------
    # 3/3 results
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("3/3 UNANIMOUS TARGET EMOTION")
    print("=" * 70)

    unanimous_total = sum(unanimous_counts.values())

    for emotion in ["Angry", "Happy", "Sad"]:
        print(
            f"{emotion:<10} {unanimous_counts[emotion]}"
        )

    print(
        f"TOTAL      {unanimous_total}"
    )

    # --------------------------------------------------------
    # 2/3 results
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("2/3 MAJORITY TARGET EMOTION")
    print("=" * 70)

    majority_total = sum(majority_counts.values())

    for emotion in ["Angry", "Happy", "Sad"]:
        print(
            f"{emotion:<10} {majority_counts[emotion]}"
        )

    print(
        f"TOTAL      {majority_total}"
    )

    # --------------------------------------------------------
    # Comparison
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("COMPARISON")
    print("=" * 70)

    print(
        f"3/3 unanimous samples: {unanimous_total}"
    )

    print(
        f"2/3 majority samples:  {majority_total}"
    )

    if majority_total > 0:

        difference = majority_total - unanimous_total

        print(
            f"Additional samples obtained by using majority: "
            f"{difference}"
        )

    # --------------------------------------------------------
    # Missing files
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("FILE CHECK")
    print("=" * 70)

    print(
        f"Dialogues missing transcripts: "
        f"{len(missing_transcripts)}"
    )

    if missing_transcripts:

        for item in missing_transcripts[:10]:
            print(f"  {item}")

        if len(missing_transcripts) > 10:
            print(
                f"  ... and "
                f"{len(missing_transcripts) - 10} more"
            )

    print("\nInspection complete.")


if __name__ == "__main__":
    main()