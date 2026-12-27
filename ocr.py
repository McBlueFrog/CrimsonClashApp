import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
import csv
import sys
import json

from paddleocr import TextRecognition

REF_WIDTH = 1080
TEMPLATE_THRESHOLD = 0.75
MULTILINE_HEIGHT = 40
LINE_MIN_GAP = 3
LINE_MIN_HEIGHT = 8

TEMPLATES = {
    "main_stats": "templates/main_stats.png",
    "extended_stats": "templates/extended_stats.png",
    "visages": "templates/visages.png",
    "engravings": "templates/engravings.png",
    "insights": "templates/insights.png",
    "buddy": "templates/buddy.png",
}

ANCHOR_ROIS = {
    "main_stats": {
        "anchor_pos": (726, 367),
        "offsets": {
            "Power Level": (66, -248, 132, -232),
            "Physical Attack": (223, -107, 274, -91),
            "Defense": (223, -86, 275, -66),
            "Affinity": (220, -60, 275, -41),
            "Elemental Attack": (218, -35, 279, -17),
            "Elemental Critical Damage": (213, -9, 278, 7),
            "Element Percentage": (212, 13, 279, 34),
            "Insights": (290, 53, 317, 77),
            "Character Level": (50, -176, 136, -153),
        },
    },
    "extended_stats": {
        "anchor_pos": (769, 80),
        "offsets": {
            "Physical Attack": (-82, -1, -17, 21),
            "Affinity": (-81, 32, -17, 49),
            "Defense": (172, 0, 229, 20),
            "Health": (172, 30, 231, 49),
            "Stamina": (-79, 62, -15, 81),
            "Elemental Attack": (-79, 95, -18, 112),
            "Elemental Critical Damage": (173, 94, 227, 112),
            "Physical Critical Damage": (-79, 123, -16, 142),
            "Damage Reduction": (-82, 194, -19, 214),
            "Fire Percentage": (166, 192, 227, 211),
            "Water Percentage": (-81, 225, -17, 240),
            "Thunder Percentage": (164, 226, 226, 243),
            "Ice Percentage": (-83, 254, -18, 277),
            "Dragon Percentage": (165, 251, 229, 277),
            "Ultimate Charge Rate": (-86, 283, -15, 307),
            "Recovery Percentage": (163, 285, 229, 305),
        },
    },
    "visages": {
        "anchor_pos": (666, 306),
        "offsets": {
            "Core Visage": (-457, -43, -281, -4),
            "Visage Power Level": (62, -250, 117, -230),
        },
    },
    "engravings": {
        "anchor_pos": (342, 71),
        "offsets": {
            "Engraving Power Level": (-194, 286, -144, 303),
            "Level": (-239, 230, -131, 260),
            "Engraving Percentage": (-138, 258, -87, 283),
        },
    },
    "buddy": {
        "anchor_pos": (712, 107),
        "offsets": {
            "Buddy Name": (46, -49, 189, -21),
            "Buddy Power Level": (186, -21, 234, -1),
        },
    },
    "equipment": {
        "anchor_pos": (667, 307),
        "offsets": {
            "Equipment Power Level": (63, -251, 129, -233),
        },
    },
    "insights": {
        "anchor_pos": (150, 31),
        "offsets": {
            "Insight level": (88, 225, 132, 255),
            "Activated insights": (235, 15, 368, 36),
        },
    },
}


def normalize_image(img_path, ref_w=REF_WIDTH):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    h, w = img.shape[:2]
    scale = ref_w / w
    new_h = int(h * scale)
    return cv2.resize(img, (ref_w, new_h), interpolation=cv2.INTER_AREA)


def classify_image(img_bgr, templates=TEMPLATES, threshold=TEMPLATE_THRESHOLD):
    best_name = "unknown"
    best_score = 0.0
    best_loc = None
    for name, tpl_path in templates.items():
        tpl = cv2.imread(tpl_path, cv2.IMREAD_COLOR)
        if tpl is None:
            continue
        result = cv2.matchTemplate(img_bgr, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val > best_score:
            best_score = max_val
            best_name = name
            best_loc = max_loc
    if best_score < threshold:
        return "unknown", best_score, None
    return best_name, best_score, best_loc


def resolve_rois(anchor_pos, offsets):
    ax, ay = anchor_pos
    return {
        name: (ax + ox1, ay + oy1, ax + ox2, ay + oy2)
        for name, (ox1, oy1, ox2, oy2) in offsets.items()
    }


def make_rec_only_ocr():
    return TextRecognition(model_name="PP-OCRv6_medium_rec")


def split_lines(roi, min_gap=LINE_MIN_GAP, min_height=LINE_MIN_HEIGHT):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    bg = np.median(gray)
    ink = (gray < bg - 30).astype(np.uint8)
    row_sum = ink.sum(axis=1)

    bands = []
    in_line = False
    start = 0
    gap = 0
    for y, v in enumerate(row_sum):
        if v > 0:
            if not in_line:
                in_line = True
                start = y
            gap = 0
        else:
            if in_line:
                gap += 1
                if gap >= min_gap:
                    end = y - gap + 1
                    if end - start >= min_height:
                        bands.append((start, end))
                    in_line = False
                    gap = 0
    if in_line:
        end = len(row_sum)
        if end - start >= min_height:
            bands.append((start, end))
    return bands


def recognize_single_line(rec_model, roi):
    if roi is None or roi.size == 0:
        return ""
    if roi.ndim == 2:
        roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
    roi = cv2.copyMakeBorder(roi, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    results = rec_model.predict(roi)
    texts = []
    for res in results:
        if isinstance(res, dict):
            texts.append(res.get("rec_text", ""))
    return "".join(texts).strip()


def ocr_roi(rec_model, roi):
    if roi is None or roi.size == 0:
        return ""
    if roi.shape[0] > MULTILINE_HEIGHT:
        bands = split_lines(roi)
        if len(bands) > 1:
            parts = []
            for ys, ye in bands:
                part = recognize_single_line(rec_model, roi[ys:ye, :])
                if part:
                    parts.append(part)
            return " | ".join(parts)
    return recognize_single_line(rec_model, roi)


def extract_fields(img, rois, rec_model):
    out = {}
    h, w = img.shape[:2]
    for field_name, (x1, y1, x2, y2) in rois.items():
        x1 = max(0, min(x1, w))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h))
        y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            out[field_name] = ""
            continue
        roi = img[y1:y2, x1:x2]
        out[field_name] = ocr_roi(rec_model, roi)
    return out


@dataclass
class PlayerData:
    player_name: str = ""
    rounds: list = field(default_factory=list)
    categories: dict = field(default_factory=dict)

    def add_category(self, category: str, fields: dict):
        if category not in self.categories:
            self.categories[category] = {}
        self.categories[category].update(fields)


def process_image(img_path, player: PlayerData, rec_model):
    img = normalize_image(img_path)
    category, _, anchor_pos = classify_image(img)
    if category == "unknown" or anchor_pos is None:
        return player
    layout = ANCHOR_ROIS.get(category)
    if not layout or not layout["offsets"]:
        return player
    rois = resolve_rois(anchor_pos, layout["offsets"])
    fields = extract_fields(img, rois, rec_model)
    player.add_category(category, fields)
    return player


def to_json_str(players):
    return json.dumps([
        {
            "player_name": p.player_name,
            "rounds": p.rounds,
            "categories": p.categories,
        }
        for p in players
    ], indent=2, ensure_ascii=False)


def write_json(players, path="output.json"):
    Path(path).write_text(to_json_str(players), encoding="utf-8")


def print_csv_per_category(players):
    writer = csv.writer(sys.stdout, delimiter=",", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["player_name", "rounds", "category", "field", "value"])
    for p in players:
        rounds_str = ";".join(str(r) for r in p.rounds)
        for cat, fields in p.categories.items():
            for k, v in fields.items():
                writer.writerow([p.player_name, rounds_str, cat, k, v])


if __name__ == "__main__":
    rec_model = make_rec_only_ocr()
    examples_dir = Path("./examples")
    results = []

    for img_path in sorted(examples_dir.iterdir()):
        if img_path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            continue
        player = PlayerData(player_name=img_path.stem, rounds=[1, 3, 4])
        try:
            process_image(img_path, player, rec_model)
        except Exception as e:
            print(f"[{img_path.name}] failed: {e}")
        results.append(player)

    print_csv_per_category(results)
    write_json(results)