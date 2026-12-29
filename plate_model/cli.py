import argparse
from pathlib import Path


def main() -> None:
  parser = argparse.ArgumentParser(prog="plate-model", description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  prepare = commands.add_parser("prepare", help="load the pictures and the model to start from")
  prepare.add_argument("--small", action="store_true", help="a few hundred pictures, only to try everything out")
  prepare.add_argument("--german-cars", type=int, default=0, metavar="N",
                       help="also N pictures of cars in Germany from Wikimedia Commons, about 40 per minute")
  training = commands.add_parser("train", help="continue the training of the model in use")
  training.add_argument("--name", default="plates")
  training.add_argument("--epochs", type=int, default=40)
  training.add_argument("--batch", type=int, default=32)
  training.add_argument("--rate", type=float, default=1e-4)
  training.add_argument("--workers", type=int, default=12)
  training.add_argument("--resume", action="store_true")
  training.add_argument("--threshold", type=float, default=0.5)
  exporting = commands.add_parser("export", help="write the ONNX files, also the one for XDNA1")
  exporting.add_argument("--name", default="plates")
  compare = commands.add_parser("compare", help="measure ONNX files on the test pictures")
  compare.add_argument("models", nargs="*", type=Path, help="default: the model of the backend and the new one")
  compare.add_argument("--name", default="plates")
  compare.add_argument("--threshold", type=float, default=0.5)
  compare.add_argument("--limit", type=int, default=1500, help="number of pictures")
  preview = commands.add_parser("preview", help="save training pictures with their boxes to look at")
  preview.add_argument("--output", type=Path, default=Path("runs/preview.jpg"))
  options = parser.parse_args()

  # Imported late: `--help` must not wait for PyTorch.
  match options.command:
    case "prepare":
      from .download import prepare as run
      run(options.small, options.german_cars)
    case "train":
      from .train import train
      best = train(
        options.name, options.epochs, options.batch, options.rate, options.workers, options.resume, options.threshold)
      print(f"best weights: {best}")
    case "export":
      from .export import export
      for path in export(options.name):
        print(path)
    case "compare":
      _compare(options.models, options.name, options.threshold, options.limit)
    case "preview":
      _preview(options.output)


def _compare(models: list[Path], name: str, threshold: float, limit: int) -> None:
  import random

  from .download import read_set
  from .evaluate import german_pictures, load, measure, predict_onnx, show
  from .paths import MODELS, backend

  models = models or [backend() / "meta/webcam/plate_640_xdna_xint8.onnx", MODELS / name / "plate_640_xdna_xint8.onnx"]
  entries = read_set("test")
  random.Random(1).shuffle(entries)
  sets = {
    "normal pictures": load(entries[:limit]),
    "dark pictures with noise": load(entries[:limit], True),
    "German plates put into other pictures": german_pictures(entries[:limit]),
  }
  for title, pictures in sets.items():
    print(f"{title} ({len(pictures)})")
    for model in models:
      print(show(f"  {model.parent.name}/{model.name}", measure(pictures, predict_onnx(model, pictures), threshold)), flush=True)


def _preview(output: Path) -> None:
  import cv2
  import numpy as np

  from .dataset import TrainingPictures
  from .download import read_set

  pictures, tiles = TrainingPictures(read_set("train")), []
  for index in range(20):
    canvas, plates, ignored = pictures.sample(index)
    canvas = canvas.copy()
    for boxes, color in ((plates, (0, 255, 0)), (ignored, (0, 0, 255))):
      for box in boxes.astype(int).tolist():
        cv2.rectangle(canvas, box[:2], box[2:], color, 3)
    tiles.append(cv2.resize(canvas, (384, 384)))
  output.parent.mkdir(parents=True, exist_ok=True)
  cv2.imwrite(str(output), np.vstack([np.hstack(tiles[row:row + 5]) for row in range(0, 20, 5)]))
  print(output)


if __name__ == "__main__":
  main()
