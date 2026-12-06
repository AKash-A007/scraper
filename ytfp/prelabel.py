"""Stage 7b - PRE-LABEL (model-assisted labelling): run a detector and ship its boxes with the batch,
so annotators CORRECT boxes instead of drawing every one from scratch (typically several times faster).

Outputs per frame: YOLO txt (class cx cy w h, normalised) + Label Studio 'predictions' JSON.
Use a model fine-tuned on your own classes once the first batches are annotated - that's the flywheel."""
import logging

log = logging.getLogger("prelabel")


class PreLabeler:
    def __init__(self, cfg):
        from ultralytics import YOLO  # lazy import
        p = cfg["prelabel"]
        self.model = YOLO(p["model"])
        self.conf, self.classes = p["conf"], p["classes"]
        self.device = None if p["device"] == "auto" else p["device"]
        self.names = self.model.names  # {id: name}
        log.info("pre-labeller %s loaded (%d classes)", p["model"], len(self.names))

    def __call__(self, img):
        """-> list of {cls, name, conf, cx, cy, w, h} (normalised 0-1)"""
        r = self.model.predict(img, conf=self.conf, classes=self.classes, device=self.device, verbose=False)[0]
        out = []
        for b in r.boxes:
            cx, cy, w, h = (float(v) for v in b.xywhn[0].tolist())
            c = int(b.cls[0])
            out.append({"cls": c, "name": self.names[c], "conf": round(float(b.conf[0]), 4),
                        "cx": cx, "cy": cy, "w": w, "h": h})
        return out


def to_yolo_txt(boxes):
    return "".join(f"{b['cls']} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}\n" for b in boxes)


def to_labelstudio_prediction(boxes, model_name, from_name="label", to_name="image"):
    res = []
    for i, b in enumerate(boxes):
        res.append({
            "id": f"p{i}", "from_name": from_name, "to_name": to_name, "type": "rectanglelabels",
            "score": b["conf"],
            "value": {"x": (b["cx"] - b["w"] / 2) * 100, "y": (b["cy"] - b["h"] / 2) * 100,
                      "width": b["w"] * 100, "height": b["h"] * 100, "rotation": 0,
                      "rectanglelabels": [b["name"]]},
        })
    score = sum(b["conf"] for b in boxes) / len(boxes) if boxes else 0
    return {"model_version": model_name, "score": score, "result": res}
