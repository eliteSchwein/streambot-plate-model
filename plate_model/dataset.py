"""Turns the pictures into what the webcam filter sees: square parts of a picture, often dark, noisy or blurred."""
import math
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .synthetic import paste_plate

SIZE = 640
FILL = 114
SMALLEST, LARGEST = 8, 600
MIN_CONTRAST = 4


def letterbox(image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
  """The same input as `resized_tile` in the backend."""
  height, width = image.shape[:2]
  ratio = min(SIZE / width, SIZE / height)
  new = (max(1, round(width * ratio)), max(1, round(height * ratio)))
  left, top = (SIZE - new[0]) // 2, (SIZE - new[1]) // 2
  canvas = np.full((SIZE, SIZE, 3), FILL, np.uint8)
  canvas[top:top + new[1], left:left + new[0]] = cv2.resize(image, new, interpolation=cv2.INTER_LINEAR)
  return canvas, ratio, left, top


def tensor(canvas: np.ndarray) -> torch.Tensor:
  return torch.from_numpy(canvas[:, :, ::-1].transpose(2, 0, 1).copy())


def move(boxes: list[list[float]], ratio: float, x: float, y: float) -> np.ndarray:
  return np.array(boxes, np.float32).reshape(-1, 4) * ratio + np.array([x, y, x, y], np.float32)


def _crop(image: np.ndarray, plates: list[list[float]], choice: random.Random) -> tuple[np.ndarray, int, int]:
  """A part of the picture in which one of the plates has a random size, from far away to very close."""
  height, width = image.shape[:2]
  longest = max(height, width)
  if plates and choice.random() < 0.85:
    x1, y1, x2, y2 = choice.choice(plates)
    wanted = math.exp(choice.uniform(math.log(SMALLEST), math.log(LARGEST)))
    # Enlarging a tiny plate a lot only teaches blurry pixels.
    side = int(np.clip(SIZE * (x2 - x1) / wanted, max(96, (x2 - x1) * 1.05, SIZE * 0.35), longest))
    if choice.random() < 0.1:
      center = (choice.uniform(x1, x2), choice.uniform(y1, y2))
      left, top = center[0] - side * choice.choice([0, 1, 0.5]), center[1] - side / 2
    else:
      left = choice.uniform(min(x2 - side, x1), max(x2 - side, x1))
      top = choice.uniform(min(y2 - side, y1), max(y2 - side, y1))
  else:
    side = int(longest * choice.uniform(0.35, 1))
    left, top = choice.uniform(0, max(0, width - side)), choice.uniform(0, max(0, height - side))
  left = int(np.clip(left, 0, max(0, width - side)))
  top = int(np.clip(top, 0, max(0, height - side)))
  return image[top:top + side, left:left + side], left, top


def _camera(image: np.ndarray, choice: random.Random, noise: np.random.Generator) -> np.ndarray:
  """Light, movement, noise and compression of a webcam."""
  if choice.random() < 0.15:
    length = choice.randint(3, 11)
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2] = 1 / length
    turn = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), choice.uniform(0, 180), 1)
    kernel = cv2.warpAffine(kernel, turn, (length, length))
    image = cv2.filter2D(image, -1, kernel / max(kernel.sum(), 1e-6))
  elif choice.random() < 0.15:
    image = cv2.GaussianBlur(image, (0, 0), choice.uniform(0.5, 1.8))
  values = image.astype(np.float32)
  if choice.random() < 0.05:
    values[:] = values.mean(-1, keepdims=True)
  dark = choice.random() < 0.3
  gain = choice.uniform(0.15, 0.6) if dark else choice.uniform(0.6, 1.35)
  values *= gain * np.array([choice.uniform(0.88, 1.12) for _ in range(3)], np.float32)
  if dark or choice.random() < 0.25:
    # The grain of a small sensor is larger than one pixel.
    grain = noise.normal(0, choice.uniform(2, 14), (SIZE // 2, SIZE // 2, 3)).astype(np.float32)
    values += cv2.resize(grain, (image.shape[1], image.shape[0]))
  image = np.clip(values, 0, 255).astype(np.uint8)
  if choice.random() < 0.4:
    quality = [cv2.IMWRITE_JPEG_QUALITY, choice.randint(30, 85)]
    image = cv2.imdecode(cv2.imencode(".jpg", image, quality)[1], cv2.IMREAD_COLOR)
  return image


def _visible(canvas: np.ndarray, box: np.ndarray) -> bool:
  """Whether the box still shows anything, apart from noise."""
  x1, y1, x2, y2 = (max(0, int(value)) for value in box)
  part = cv2.cvtColor(canvas[y1:y2 + 1, x1:x2 + 1], cv2.COLOR_BGR2GRAY)
  return part.size > 0 and float(cv2.resize(part, (24, 6), interpolation=cv2.INTER_AREA).std()) >= MIN_CONTRAST


class TrainingPictures(Dataset):
  """One epoch has as many pictures as the list. A third of them show no plate, half of these from `hard`: the ones in
  which the model wrongly saw a plate."""

  def __init__(self, entries: list[dict], synthetic: float = 0.3) -> None:
    self.with_plates = [entry for entry in entries if entry["plates"]]
    self.empty = [entry for entry in entries if not entry["plates"] and not entry["ignored"]]
    self.count, self.synthetic, self.epoch = len(entries), synthetic, 0
    self.hard: list[dict] = []

  def __len__(self) -> int:
    return self.count

  def sample(self, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The picture, its plates and the areas that say nothing."""
    choice, noise = random.Random(seed), np.random.default_rng(seed)
    source = self.empty if self.empty and choice.random() < 0.4 else self.with_plates
    if source is self.empty and self.hard and choice.random() < 0.5:
      source = self.hard
    entry = choice.choice(source)
    image = cv2.imread(entry["image"])
    part, left, top = _crop(image, entry["plates"], choice)
    canvas, ratio, x, y = letterbox(part)
    shift = (x - left * ratio, y - top * ratio)
    plates, ignored = [], [*move(entry["ignored"], ratio, *shift)]
    area = (x, y, x + part.shape[1] * ratio, y + part.shape[0] * ratio)
    for box in move(entry["plates"], ratio, *shift):
      seen = np.array([max(box[0], area[0]), max(box[1], area[1]), min(box[2], area[2]), min(box[3], area[3])])
      size = np.clip(seen[2:] - seen[:2], 0, None)
      share = size.prod() / max((box[2:] - box[:2]).prod(), 1e-6)
      if share <= 0:
        continue
      clear = share >= 0.35 and size[0] >= 7 and size[1] >= 3
      (plates if clear else ignored).append(seen)
    if choice.random() < self.synthetic:
      width = math.exp(choice.uniform(math.log(24), math.log(LARGEST)))
      before = canvas.copy()
      bottom, right = y + round(part.shape[0] * ratio), x + round(part.shape[1] * ratio)
      box = paste_plate(canvas[y:bottom, x:right], width, choice)
      box = box and [box[0] + x, box[1] + y, box[2] + x, box[3] + y]
      covers = box and any(
        min(box[2], other[2]) > max(box[0], other[0]) and min(box[3], other[3]) > max(box[1], other[1])
        for other in [*plates, *ignored]
      )
      if covers:
        canvas = before
      elif box:
        plates.append(np.array(box))
    canvas = _camera(canvas, choice, noise)
    # The border is added after the camera, so it always has the same color.
    inside = np.zeros((SIZE, SIZE), bool)
    inside[y:y + max(1, round(part.shape[0] * ratio)), x:x + max(1, round(part.shape[1] * ratio))] = True
    canvas[~inside] = FILL
    # A plate that nobody can see would teach the model to find plates in every dark corner.
    ignored += [box for box in plates if not _visible(canvas, box)]
    plates = [box for box in plates if _visible(canvas, box)]
    empty = np.zeros((0, 4), np.float32)
    return (canvas, np.array(plates, np.float32) if plates else empty, np.array(ignored, np.float32) if ignored else empty)

  def __getitem__(self, index: int):
    canvas, plates, ignored = self.sample(self.epoch * self.count + index)
    return tensor(canvas), torch.from_numpy(plates), torch.from_numpy(ignored)


def collate(batch):
  images, plates, ignored = zip(*batch, strict=True)
  return torch.stack(images), list(plates), list(ignored)
