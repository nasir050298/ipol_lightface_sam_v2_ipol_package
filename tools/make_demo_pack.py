"""Create a small IPOL demo dataset from an existing aligned test pack.

This script copies a small number of pairs and their images into:
  data/images/
  data/demo_pairs.txt

Usage example (Windows):
  python tools/make_demo_pack.py ^
    --ann F:\face_recognition_project\test\aligned_test_pack\lfw_ann.txt ^
    --img_dir F:\face_recognition_project\test\aligned_test_pack\lfw_112x112 ^
    --out_images data\images ^
    --out_pairs data\demo_pairs.txt ^
    --max_pairs 200

Notes:
  - Keep max_pairs small for IPOL (<20s runtime). 200 pairs is usually safe.
  - The annotation file is expected to have: label img1 img2 per line.
  - This script uses only the basename of img paths (common in aligned packs),
    but you can switch to full relative paths if your pack differs.
"""

from __future__ import annotations
import argparse
import os
import shutil

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", type=str, required=True, help="annotation txt (label img1 img2)")
    ap.add_argument("--img_dir", type=str, required=True, help="folder containing aligned images")
    ap.add_argument("--out_images", type=str, required=True, help="output images folder")
    ap.add_argument("--out_pairs", type=str, required=True, help="output pairs txt")
    ap.add_argument("--max_pairs", type=int, default=200, help="max pairs to copy")
    return ap.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.out_images, exist_ok=True)

    copied = set()
    out_lines = []
    n = 0

    with open(args.ann, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            y, p1, p2 = parts
            try:
                y = int(y)
            except:
                continue

            # Most aligned packs store pairs as filenames; use basename for safety
            f1 = os.path.basename(p1)
            f2 = os.path.basename(p2)

            src1 = os.path.join(args.img_dir, f1)
            src2 = os.path.join(args.img_dir, f2)
            if not (os.path.isfile(src1) and os.path.isfile(src2)):
                continue

            dst1 = os.path.join(args.out_images, f1)
            dst2 = os.path.join(args.out_images, f2)

            if f1 not in copied:
                shutil.copy2(src1, dst1)
                copied.add(f1)
            if f2 not in copied:
                shutil.copy2(src2, dst2)
                copied.add(f2)

            out_lines.append(f"{y} {f1} {f2}\n")
            n += 1
            if n >= args.max_pairs:
                break

    with open(args.out_pairs, "w", encoding="utf-8") as f:
        f.writelines(out_lines)

    print(f"Wrote pairs: {args.out_pairs} (pairs={n})")
    print(f"Copied images: {args.out_images} (unique_images={len(copied)})")

if __name__ == "__main__":
    main()
