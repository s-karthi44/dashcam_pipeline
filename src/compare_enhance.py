"""Raw vs enhanced detection on the same video (does enhancement help YOLO?).

Runs the pipeline across enhancement modes and prints a comparison table:
person detections, mean person confidence, unique person track IDs, FPS.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .pipeline import run
from .utils.io import load_config


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="data/interim/compare")
    p.add_argument("--config", default=None)
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default=None)
    p.add_argument("--modes", nargs="+", default=["none", "classical_fast", "classical", "hatre"])
    a = p.parse_args()

    cfg = load_config(a.config)
    det_cfg = cfg.get("detection", {})
    trk_cfg = cfg.get("tracking", {})

    rows = []
    for mode in a.modes:
        out = Path(a.out) / mode
        s = run(
            video=a.video,
            out=out,
            enhance=mode,
            weights=det_cfg.get("weights", "models/detector/yolov8n.pt"),
            conf=det_cfg.get("confidence", 0.25),
            imgsz=a.imgsz,
            classes=det_cfg.get("classes"),
            stride=a.stride,
            max_frames=a.max_frames,
            save_video=False,
            device=a.device,
            tracker_type=trk_cfg.get("type", "bytetrack"),
            learned_checkpoint=cfg.get("enhancement", {}).get("learned_checkpoint"),
            learned_fallback=bool(cfg.get("enhancement", {}).get("learned_fallback", True)),
        )
        d = pd.read_csv(out / "detections.csv")
        per = d[d["class"] == "person"]
        rows.append(
            {
                "enhance": mode,
                "person_dets": len(per),
                "person_mean_conf": round(float(per["confidence"].mean()), 3) if len(per) else 0.0,
                "all_dets": len(d),
                "person_track_ids": s["unique_track_ids"].get("person", 0),
                "pipeline_fps": s["pipeline_fps"],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
