"""usage: train.py DATASET NAME [key=value ...]   extra pairs override the defaults below."""
import ast, sys
from pathlib import Path
import torch
from ultralytics import YOLO

args = dict(model="yolo11s.pt", epochs=60, imgsz=640, batch=16, device="mps" if torch.backends.mps.is_available() else None, patience=20, cos_lr=True,
            close_mosaic=10, degrees=10, hsv_h=0.02, mixup=0.1, workers=4, seed=0)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    try: args[k] = ast.literal_eval(v)
    except (ValueError, SyntaxError): args[k] = v
YOLO(args.pop("model")).train(data=str(Path(sys.argv[1]) / "data.yaml"), project=str(Path("runs").resolve()), name=sys.argv[2], exist_ok=True, **args)
