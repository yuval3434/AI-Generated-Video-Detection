"""Run the voice check on one video or audio file.  Usage: python scripts/test_voice.py path/to/file [--model NAME]"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

from detectors.voice_detector import DEFAULT_MODEL, MODELS, VoiceDetector  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=MODELS)
    parser.add_argument("--chunk-sec", type=float, help="default: the best length for the model")
    args = parser.parse_args()

    detector = VoiceDetector(args.model, args.chunk_sec)
    print(f"Device: {detector.device}")
    result = detector.predict(args.path)
    result["per_chunk"] = [round(p, 4) for p in result["per_chunk"]]
    print(json.dumps(result, indent=2))
    if result["prob"] is None:
        print("No speech found (no audio track, or only silence).")


if __name__ == "__main__":
    main()
