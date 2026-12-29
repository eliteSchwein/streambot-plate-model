"""Measures models on pictures they were not trained with, with the numbers that matter for the blur: how many plates
are found, and how often something else is blurred."""
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import torch

from .dataset import letterbox, move, tensor
from .network import cells, decode, flatten
from .synthetic import paste_plate, real_crops

LOWEST = 0.05
MATCH = 0.4
WIDTHS = ((0, 30), (30, 80), (80, 200), (200, 641))


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  """The IoU of every box in `a` with every box in `b`."""
  low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
  shared = np.clip(high - low, 0, None).prod(-1)
  size = lambda boxes: np.clip(boxes[:, 2:4] - boxes[:, :2], 0, None).prod(-1)  # noqa: E731
  return shared / np.maximum(size(a)[:, None] + size(b)[None] - shared, 1e-9)


def suppress(found: np.ndarray, limit: float = 0.45) -> np.ndarray:
  found = found[found[:, 4].argsort()[::-1]]
  kept: list[int] = []
  for index in range(min(len(found), 300)):
    if not kept or overlap(found[index:index + 1], found[kept]).max() <= limit:
      kept.append(index)
  return found[kept]


def boxes_of(outputs: list[torch.Tensor], size: int = 640) -> list[np.ndarray]:
  """(x1, y1, x2, y2, score) of every picture in the batch."""
  distances, scores = flatten(outputs)
  boxes = decode(distances, *cells(size, scores.device))
  found = torch.cat((boxes, scores.float().sigmoid()[..., None]), -1)
  return [suppress(one[one[:, 4] >= LOWEST].cpu().numpy()) for one in found]


class Picture:
  """A picture as the model gets it, with its plates moved along."""

  def __init__(self, entry: dict, dark: bool) -> None:
    image = cv2.imread(entry["image"])
    canvas, ratio, x, y = letterbox(image)
    if dark:
      grain = np.random.default_rng(len(entry["image"]) + image.shape[1]).normal(0, 9, (320, 320, 3)).astype(np.float32)
      canvas = np.clip(canvas * 0.45 + cv2.resize(grain, (640, 640)), 0, 255).astype(np.uint8)
    self.canvas, self.ratio, self.x, self.y = canvas, ratio, x, y
    self.plates, self.ignored = move(entry["plates"], ratio, x, y), move(entry["ignored"], ratio, x, y)


def load(entries: list[dict], dark: bool = False) -> list[Picture]:
  with ThreadPoolExecutor(8) as pool:
    return list(pool.map(lambda entry: Picture(entry, dark), entries))


def german_pictures(entries: list[dict]) -> list[Picture]:
  """Pictures without plates, with a photo of a German plate that the training does not use."""
  crops = real_crops(test=True)
  pictures = load([entry for entry in entries if not entry["plates"] and not entry["ignored"]])
  for index, picture in enumerate(pictures):
    choice = random.Random(index)
    width = math.exp(choice.uniform(math.log(24), math.log(560)))
    area = picture.canvas[picture.y:640 - picture.y, picture.x:640 - picture.x]
    box = paste_plate(area, width, choice, choice.choice(crops))
    if box:
      picture.plates = np.array([box], np.float32) + np.array([picture.x, picture.y] * 2, np.float32)
  return [picture for picture in pictures if len(picture.plates)]


@torch.no_grad()
def predict_torch(network: torch.nn.Module, pictures: list[Picture], batch: int = 32) -> list[np.ndarray]:
  device = next(network.parameters()).device
  results = []
  for start in range(0, len(pictures), batch):
    images = torch.stack([tensor(picture.canvas) for picture in pictures[start:start + batch]])
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
      results += boxes_of(network(images.to(device).float() / 255))
  return results


def wrongly_found(network: torch.nn.Module, entries: list[dict], threshold: float = 0.3) -> list[dict]:
  """The pictures without plates in which the model sees one, in normal or in dark light."""
  hard = []
  for start in range(0, len(entries), 512):
    part = entries[start:start + 512]
    normal, dark = (predict_torch(network, load(part, light)) for light in (False, True))
    hard += [entry for entry, *found in zip(part, normal, dark, strict=True)
             if any(len(boxes) and boxes[:, 4].max() >= threshold for boxes in found)]
  return hard


def predict_onnx(path: Path, pictures: list[Picture]) -> list[np.ndarray]:
  """The complete model and the ones for the NPU, which end before the boxes."""
  options = onnxruntime.SessionOptions()
  options.intra_op_num_threads, options.log_severity_level = 2, 3
  session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
  name = session.get_inputs()[0].name

  def run(picture: Picture) -> np.ndarray:
    outputs = session.run(None, {name: (tensor(picture.canvas)[None].numpy() / 255).astype(np.float32)})
    if len(outputs) == 1:
      rows = outputs[0].reshape(-1, 7)
      return rows[rows[:, 6] >= LOWEST][:, [1, 2, 3, 4, 6]]
    return boxes_of([torch.from_numpy(value) for value in outputs])[0]

  with ThreadPoolExecutor(8) as pool:
    return list(pool.map(run, pictures))


def measure(pictures: list[Picture], results: list[np.ndarray], threshold: float) -> dict[str, float]:
  hits: list[tuple[float, bool]] = []
  sizes: list[tuple[float, bool]] = []
  empty = false_in_empty = 0
  for picture, found in zip(pictures, results, strict=True):
    found = found[found[:, 4].argsort()[::-1]]
    taken = np.zeros(len(picture.plates), bool)
    shares = overlap(found, picture.plates) if len(picture.plates) else np.zeros((len(found), 0))
    skipped = overlap(found, picture.ignored).max(1) > 0.1 if len(picture.ignored) and len(found) else None
    for index, box in enumerate(found):
      free = np.where(taken, 0, shares[index]) if shares.shape[1] else np.zeros(1)
      if free.max() >= MATCH:
        taken[free.argmax()] = True
        hits.append((box[4], True))
      elif skipped is None or not skipped[index]:
        hits.append((box[4], False))
    sure = overlap(picture.plates, found[found[:, 4] >= threshold]) if len(picture.plates) else np.zeros((0, 0))
    for index, plate in enumerate(picture.plates):
      sizes.append((plate[2] - plate[0], sure.shape[1] > 0 and sure[index].max() >= MATCH))
    if not len(picture.plates) and not len(picture.ignored):
      empty += 1
      false_in_empty += int((found[:, 4] >= threshold).sum())
  hits.sort(key=lambda hit: -hit[0])
  right = np.cumsum([hit[1] for hit in hits]) if hits else np.zeros(1)
  precision = right / np.arange(1, len(right) + 1)
  recall = right / max(len(sizes), 1)
  best = np.maximum.accumulate(precision[::-1])[::-1]
  ap = float(np.sum(np.diff(recall, prepend=0) * best))
  widths, found_plates = np.array([size[0] for size in sizes]), np.array([size[1] for size in sizes])
  report = {"ap": ap, "found": float(found_plates.mean()) if len(sizes) else 0.0, "false": false_in_empty / max(empty, 1)}
  for low, high in WIDTHS:
    inside = (widths >= low) & (widths < high)
    report[f"{low}-{high - high % 10}px"] = float(found_plates[inside].mean()) if inside.any() else float("nan")
  return report


def show(name: str, report: dict[str, float]) -> str:
  parts = [f"AP {report['ap']:.3f}", f"found {report['found']:.1%}", f"false hits per empty picture {report['false']:.3f}"]
  parts += [f"{key} {value:.0%}" for key, value in report.items() if key.endswith("px") and value == value]
  return f"{name}: " + " | ".join(parts)
