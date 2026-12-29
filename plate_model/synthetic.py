"""Draws European license plates. They fill the gaps of the real pictures: very large ones and all countries."""
import functools
import math
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .paths import GERMAN_CROPS

COUNTRIES = ["D"] * 12 + ["F", "I", "E", "NL", "B", "A", "PL", "CZ", "P", "L", "DK", "S", "FIN", "SK", "H", "RO", "HR"]
LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"
WHITE, YELLOW = (238, 238, 235), (245, 200, 30)


def _text(choice: random.Random, country: str) -> list[str]:
  letters = lambda count: "".join(choice.choices(LETTERS, k=count))  # noqa: E731
  digits = lambda count: "".join(choice.choices("0123456789", k=count))  # noqa: E731
  if country == "D":
    return [letters(choice.randint(1, 3)), f"{letters(choice.randint(1, 2))} {digits(choice.randint(1, 4))}"]
  return choice.choice([
    [letters(choice.randint(1, 3)), f"{letters(choice.randint(1, 2))} {digits(choice.randint(1, 4))}"],
    [f"{letters(2)}-{digits(3)}", letters(2)],
    [digits(4), letters(3)],
    [f"{letters(2)} {digits(3)}", letters(2)],
    [letters(3), digits(choice.randint(3, 5))],
    [digits(2), f"{letters(2)} {digits(2)}"],
  ])


def _write(image: Image.Image, box: tuple[int, int, int, int], text: str, color: tuple[int, int, int]) -> None:
  """Fills the box like the narrow fonts on plates do."""
  font = ImageFont.load_default(120)
  left, top, right, bottom = font.getbbox(text)
  stencil = Image.new("L", (int(right - left) + 8, int(bottom - top) + 8), 0)
  ImageDraw.Draw(stencil).text((4 - left, 4 - top), text, 255, font, stroke_width=3)
  stencil = stencil.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS)
  image.paste(color, box[:2], stencil)


@functools.cache
def real_crops(test: bool = False) -> list[np.ndarray]:
  """Photos of real plates, most of them German. Every fifth one is only used to measure."""
  files = sorted(path for path in GERMAN_CROPS.rglob("*") if path.suffix.lower() in (".jpg", ".jpeg", ".png"))
  crops = []
  for index, path in enumerate(files):
    if (index % 5 == 0) != test:
      continue
    crop = cv2.imread(str(path))
    crops.append(cv2.resize(crop, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
                 if (ratio := 1040 / crop.shape[1]) < 1 else crop)
  return crops


def draw_plate(choice: random.Random) -> np.ndarray:
  """A plate from the front, BGR, 4 pixels per centimeter times ten: 1040x220 or 680x400."""
  country = choice.choice(COUNTRIES)
  two_lines = choice.random() < 0.2
  width, height = (680, 400) if two_lines else (1040, 220)
  background = YELLOW if country != "D" and choice.random() < 0.25 else WHITE
  image = Image.new("RGB", (width, height), background)
  draw = ImageDraw.Draw(image)
  start = 24
  if choice.random() < 0.85:
    strip = 84
    draw.rectangle((0, 0, strip, height), (0, 51, 153))
    for index in range(12):
      angle = index * math.pi / 6
      x, y = strip / 2 + 26 * math.sin(angle), height * 0.3 + 26 * math.cos(angle)
      draw.ellipse((x - 4, y - 4, x + 4, y + 4), (255, 204, 0))
    _write(image, (strip // 2 - 11 * len(country), int(height * 0.62), strip // 2 + 11 * len(country), int(height * 0.85)),
           country, (240, 240, 240))
    start += strip
  color = choice.choice([(20, 20, 20)] * 8 + [(150, 25, 30), (20, 90, 40)])
  parts = _text(choice, country)
  if two_lines:
    _write(image, (start + 20, 30, width - 60, 185), parts[0], color)
    _write(image, (start - 60 if start > 90 else start, 215, width - 40, 370), parts[1], color)
  else:
    middle = start + int((width - start) * (0.2 + 0.5 * len(parts[0]) / len("".join(parts))))
    _write(image, (start, 34, middle - 45, height - 34), parts[0], color)
    _write(image, (middle + 45, 34, width - 24, height - 34), parts[1], color)
    if country == "D" or choice.random() < 0.3:
      for y, seal in ((70, (40, 130, 60)), (150, (170, 170, 180))):
        draw.ellipse((middle - 30, y - 30, middle + 30, y + 30), seal)
  draw.rectangle((0, 0, width - 1, height - 1), outline=(25, 25, 25), width=8)
  return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def paste_plate(
  image: np.ndarray, width: float, choice: random.Random, plate: np.ndarray | None = None,
) -> list[float] | None:
  """Puts a plate of about this width in the picture, seen from an angle: a photo of a real one, a drawn one, or
  `plate`. Returns its box."""
  if plate is None:
    crops = real_crops()
    plate = choice.choice(crops) if crops and choice.random() < 0.5 else draw_plate(choice)
  height, full = plate.shape[:2]
  scale = width / full
  rows, columns = image.shape[:2]
  corners = np.array([[-full, -height], [full, -height], [full, height], [-full, height]], np.float32) / 2 * scale
  turn, tilt = choice.gauss(0, 0.35), choice.gauss(0, 0.2)
  roll = choice.gauss(0, 0.12)
  distance = 4 * width
  points = []
  for x, y in corners:
    depth = 1 + (x * math.sin(turn) + y * math.sin(tilt)) / distance
    x, y = x * math.cos(turn) / depth, y * math.cos(tilt) / depth
    points.append((x * math.cos(roll) - y * math.sin(roll), x * math.sin(roll) + y * math.cos(roll)))
  points = np.array(points, np.float32)
  low, high = points.min(0), points.max(0)
  size = high - low
  if size[0] > columns * 0.95 or size[1] > rows * 0.95:
    return None
  offset = np.array([choice.uniform(0, columns - size[0]), choice.uniform(0, rows - size[1])], np.float32)
  points += offset - low
  source = np.array([[0, 0], [full, 0], [full, height], [0, height]], np.float32)
  # Smaller first, or the text becomes noise.
  if scale < 1:
    small = cv2.resize(plate, None, fx=max(scale, 0.02), fy=max(scale, 0.02), interpolation=cv2.INTER_AREA)
    source *= np.array([small.shape[1] / full, small.shape[0] / height], np.float32)
    plate = small
  matrix = cv2.getPerspectiveTransform(source, points)
  # The light of the place, so the plate does not glow.
  x1, y1, x2, y2 = (*points.min(0), *points.max(0))
  around = image[int(y1):int(y2) + 1, int(x1):int(x2) + 1]
  light = np.clip(around.mean() / 120 * choice.uniform(0.7, 1.4), 0.25, 1.15)
  plate = np.clip(plate * light, 0, 255).astype(np.uint8)
  warped = cv2.warpPerspective(plate, matrix, (columns, rows), flags=cv2.INTER_LINEAR)
  mask = cv2.warpPerspective(np.full(plate.shape[:2], 255, np.uint8), matrix, (columns, rows))[..., None] / 255
  image[:] = (image * (1 - mask) + warped * mask).astype(np.uint8)
  return [float(x1), float(y1), float(x2), float(y2)]
