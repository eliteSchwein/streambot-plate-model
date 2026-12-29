import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SETS = ROOT / "data" / "sets"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
BASE_MODEL = MODELS / "base.onnx"
GERMAN_CROPS = RAW / "eu-crops"
CREDITS = ROOT / "credits" / "commons.csv"


def backend() -> Path:
  """The checkout of streambot-local-backend, which has the quantization and the model in use."""
  path = Path(os.environ.get("STREAMBOT_BACKEND", Path.home() / "RustroverProjects/streambot-local-backend"))
  if not (path / "packaging/quantize-xdna-models.py").is_file():
    raise SystemExit(f"{path} is no checkout of streambot-local-backend; set STREAMBOT_BACKEND")
  return path
