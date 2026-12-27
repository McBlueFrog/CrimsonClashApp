import sys
import cv2
from pathlib import Path

REF_WIDTH = 1080

def normalize_image(img_path, ref_w=REF_WIDTH):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    h, w = img.shape[:2]
    scale = ref_w / w
    new_h = int(h * scale)
    return cv2.resize(img, (ref_w, new_h), interpolation=cv2.INTER_AREA)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python normalize.py <image1> [image2 ...] [--out DIR]")
        sys.exit(1)

    args = sys.argv[1:]
    out_dir = Path("./normalized")
    if "--out" in args:
        idx = args.index("--out")
        out_dir = Path(args[idx + 1])
        args = args[:idx] + args[idx + 2:]

    out_dir.mkdir(parents=True, exist_ok=True)

    for p in args:
        img_path = Path(p)
        if not img_path.exists():
            print(f"[skip] not found: {img_path}")
            continue
        try:
            norm = normalize_image(img_path)
            out_path = out_dir / f"{img_path.stem}_norm.png"
            cv2.imwrite(str(out_path), norm)
            print(f"[ok] {img_path} -> {out_path} ({norm.shape[1]}x{norm.shape[0]})")
        except Exception as e:
            print(f"[fail] {img_path}: {e}")