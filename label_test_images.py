import argparse
import csv
import os
import sys
from pathlib import Path

from predict import predict

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def iter_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_from_score(score: float, threshold: float = 0.5) -> str:
    return "screen" if score >= threshold else "real"


def main() -> int:
    parser = argparse.ArgumentParser(description="Label images in a folder using the trained classifier")
    parser.add_argument("folder", nargs="?", default="test", help="Folder containing images to label")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for real vs screen")
    parser.add_argument("--output", help="Optional CSV file to save the results")
    args = parser.parse_args()

    folder = Path(args.folder).resolve()
    if not folder.exists():
        print(f"Folder not found: {folder}", file=sys.stderr)
        return 1

    images = iter_images(folder)
    if not images:
        print(f"No image files found in {folder}", file=sys.stderr)
        return 1

    results = []
    for image_path in images:
        try:
            score = predict(str(image_path))
        except Exception as exc:
            print(f"{image_path} -> ERROR: {exc}", file=sys.stderr)
            continue

        label = label_from_score(score, threshold=args.threshold)
        print(f"{image_path} | score={score:.4f} | label={label}")
        results.append((str(image_path), float(score), label))

    if args.output:
        output_path = Path(args.output).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "score", "label"])
            writer.writerows(results)
        print(f"Saved results to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
