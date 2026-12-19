"""Drawing helpers for the app and the notebook."""
import numpy as np
import cv2

SEG_COLORS = np.array([[0, 0, 0], [255, 140, 0], [0, 120, 255]], dtype=np.uint8)   # bg / spikelets / rachis


def draw_boxes(rgb, boxes, scores=None, color=(255, 50, 50), crop_box=None):
    out = np.ascontiguousarray(rgb.copy())
    t = max(2, round(max(out.shape[:2]) / 300))
    for k, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, t)
        if scores is not None:
            cv2.putText(out, f'{scores[k]:.2f}', (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * t, color, max(1, t // 2), cv2.LINE_AA)
    if crop_box is not None:                       # the region CropRipe gave to the classifier
        x1, y1, x2, y2 = map(int, crop_box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (40, 200, 40), t + 1)
    return out


def overlay_mask(rgb, mask, alpha=0.5):
    out = rgb.astype(np.float32).copy()
    k = mask > 0
    out[k] = (1 - alpha) * out[k] + alpha * SEG_COLORS[mask[k]]
    return out.astype(np.uint8)
