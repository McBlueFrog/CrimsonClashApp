import cv2
import sys
from pathlib import Path

REF_WIDTH = 1080


def normalize_image(img, ref_w=REF_WIDTH):
    h, w = img.shape[:2]
    scale = ref_w / w
    new_h = int(h * scale)
    return cv2.resize(img, (ref_w, new_h), interpolation=cv2.INTER_AREA)


class ROISelector:
    def __init__(self, img, category_name):
        self.img = img
        self.category_name = category_name
        self.anchor = None          # (x1, y1, x2, y2) of the anchor
        self.regions = []           # list of (name, (x1, y1, x2, y2))
        self.drawing = False
        self.start = None
        self.current = None
        self.pending_rect = None
        self.window = f"ROI selector - {category_name}"

    def mouse_cb(self, event, x, y, flags, param):
        if self.pending_rect is not None:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.current = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x1, y1 = self.start
            x2, y2 = self.current
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if x2 - x1 > 3 and y2 - y1 > 3:
                self.pending_rect = (x1, y1, x2, y2)

    def run(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self.mouse_cb)

        print("Instructions:")
        print("  - First, drag a rectangle around the ANCHOR element")
        print("  - Then drag rectangles around each ROI field")
        print("  - 'z' = undo last region, 'a' = redo anchor, 's' = save & quit, ESC = quit")

        while True:
            display = self.img.copy()

            # Draw anchor in red
            if self.anchor is not None:
                ax1, ay1, ax2, ay2 = self.anchor
                cv2.rectangle(display, (ax1, ay1), (ax2, ay2), (0, 0, 255), 2)
                cv2.putText(display, "ANCHOR", (ax1, max(ay1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # Draw committed regions in green
            for name, (x1, y1, x2, y2) in self.regions:
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display, name, (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            # Draw in-progress rectangle in orange
            if self.drawing and self.start and self.current:
                cv2.rectangle(display, self.start, self.current, (0, 200, 255), 2)

            cv2.imshow(self.window, display)

            if self.pending_rect is not None:
                rect = self.pending_rect
                self.pending_rect = None

                if self.anchor is None:
                    self.anchor = rect
                    print(f"  anchor set -> {rect}")
                else:
                    name = input(f"Name for region {rect} (empty = cancel): ").strip()
                    if name:
                        self.regions.append((name, rect))
                        print(f"  added: {name} -> {rect}")
                continue

            key = cv2.waitKey(30) & 0xFF
            if key == 27:      # ESC
                break
            if key == ord('z'):
                if self.regions:
                    removed = self.regions.pop()
                    print(f"  removed region: {removed[0]}")
                elif self.anchor is not None:
                    self.anchor = None
                    print("  anchor cleared")
            if key == ord('a'):
                self.anchor = None
                print("  anchor cleared - draw a new one")
            if key == ord('s'):
                break

        cv2.destroyWindow(self.window)
        return self.anchor, self.regions


def main():
    if len(sys.argv) < 2:
        print("Usage: python roi_tool.py <image> [category_name]")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    category = sys.argv[2] if len(sys.argv) > 2 else img_path.stem

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Could not read {img_path}")
        sys.exit(1)

    img = normalize_image(img)
    print(f"Loaded normalized image: {img.shape[1]}x{img.shape[0]}")

    selector = ROISelector(img, category)
    anchor, regions = selector.run()

    if anchor is None:
        print("No anchor selected - nothing to output.")
        sys.exit(0)

    ax, ay = anchor[0], anchor[1]

    print("\n" + "=" * 60)
    print(f'# Anchor for "{category}" (top-left corner on normalized 1080-wide image):')
    print(f'#   anchor box = {anchor}, anchor top-left = ({ax}, {ay})')
    print()
    print(f'    "{category}": {{')
    print(f'        "anchor_pos": ({ax}, {ay}),')
    print(f'        "offsets": {{')
    for name, (x1, y1, x2, y2) in regions:
        print(f'            "{name}": ({x1 - ax}, {y1 - ay}, {x2 - ax}, {y2 - ay}),')
    print("        },")
    print("    },")
    print("=" * 60)


if __name__ == "__main__":
    main()