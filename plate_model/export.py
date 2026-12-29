import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import torch

from .dataset import TrainingPictures
from .download import read_set
from .network import PlateNetwork
from .paths import BASE_MODEL, MODELS, ROOT, RUNS, backend

CALIBRATION_PICTURES = 32


def calibration(folder: Path) -> None:
  """Pictures like in the training: the quantization needs the range of values that real pictures cause."""
  shutil.rmtree(folder, ignore_errors=True)
  folder.mkdir(parents=True)
  pictures = TrainingPictures(read_set("train"))
  for index in range(CALIBRATION_PICTURES):
    cv2.imwrite(str(folder / f"{index:03}.jpg"), pictures.sample(1_000_000_007 + index)[0], [cv2.IMWRITE_JPEG_QUALITY, 95])


def export(name: str) -> tuple[Path, Path]:
  """The complete model, and the one with 8 bits for XDNA1 made by the script of the backend."""
  weights = RUNS / name / "best.pt"
  if not weights.exists():
    raise SystemExit(f"{weights} does not exist, train first")
  network = PlateNetwork(BASE_MODEL)
  network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
  complete, small = MODELS / name / "plate_640.onnx", MODELS / name / "plate_640_xdna_xint8.onnx"
  network.save(BASE_MODEL, complete)
  folder = ROOT / "data" / "calibration"
  calibration(folder)
  script = backend() / "packaging/quantize-xdna-models.py"
  print("quantizing for XDNA1, this takes some minutes", flush=True)
  command = [sys.executable, str(script), "plate", str(complete), str(folder), str(small), "XINT8_ADAQUANT"]
  with (MODELS / name / "quantize.log").open("w") as log:
    if subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=MODELS / name, check=False).returncode:
      raise SystemExit(f"the quantization failed, see {log.name}")
  return complete, small
