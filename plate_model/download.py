"""Fetches the pictures and writes one list per set: data/sets/{train,val,test}.jsonl.

Every line is {"image": path, "source": name, "plates": [[x1, y1, x2, y2], ...], "ignored": [...]} in pixels."""
import csv
import io
import json
import random
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

import cv2
import numpy as np

from .paths import BASE_MODEL, RAW, SETS

BASE_URL = (
  "https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-640-license-plates-end2end.onnx"
)
UC3M_URL = "https://zenodo.org/api/records/17152029/files/UC3M-LP.zip/content"
OPEN_IMAGES = "https://storage.googleapis.com/openimages"
OPEN_IMAGES_PICTURES = "https://open-images-dataset.s3.amazonaws.com"
OPEN_IMAGES_BOXES = {
  "train": f"{OPEN_IMAGES}/v6/oidv6-train-annotations-bbox.csv",
  "val": f"{OPEN_IMAGES}/v5/validation-annotations-bbox.csv",
  "test": f"{OPEN_IMAGES}/v5/test-annotations-bbox.csv",
}
LONGEST = 1920
# With the growing pauses in between about a minute.
ATTEMPTS = 6
FOLDERS = {"train": "train", "val": "validation", "test": "test"}
PLATE = "/m/01jfm_"
# What a webcam sees and the old model took for plates: faces, shirts, posters, books, keyboards.
DISTRACTIONS = {"/m/0dzct", "/m/01n4qj", "/m/01n5jq", "/m/0bt_c3", "/m/01m2v"}
# A plate on these can be missing in the labels, so they are no safe pictures without plates.
VEHICLES = {"/m/0k4j", "/m/07yv9", "/m/01prls", "/m/01bjv", "/m/07r04", "/m/04_sv", "/m/0h2r6", "/m/0pg52", "/m/012n7d"}


def fetch(url: str, target: Path) -> Path:
  if not target.exists():
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"downloading {target.name}")
    urllib.request.urlretrieve(url, partial)
    partial.rename(target)
  return target


def load_picture(url: str, target: Path) -> bool:
  """False when the server does not have the picture. Other errors are tried again, a short outage must not cost
  thousands of pictures, and raised in the end."""
  for attempt in range(ATTEMPTS):
    try:
      with urllib.request.urlopen(url, timeout=20) as response:
        data = response.read()
      partial = target.with_suffix(".part")
      partial.write_bytes(data)
      partial.rename(target)
      return True
    except urllib.error.HTTPError as error:
      if error.code in (403, 404):
        return False
      problem: Exception = error
    except (OSError, HTTPException) as error:
      problem = error
    time.sleep(2**attempt)
  raise ConnectionError(f"{url}: {problem}")


def open_images_labels(name: str) -> tuple[dict[str, list[list[float]]], list[str]]:
  """The plates of every picture that has some, and the pictures with distractions but without vehicles. The list for
  the training has 2.3 GB, so it is read while it is downloaded, and only the result is kept."""
  cache = RAW / f"open-images-{name}.json"
  if cache.exists():
    data = json.loads(cache.read_text())
    return data["plates"], data["empty"]
  plates: dict[str, list[list[float]]] = defaultdict(list)
  distracting, excluded = set(), set()
  print(f"reading the Open Images labels ({name})")
  with urllib.request.urlopen(OPEN_IMAGES_BOXES[name], timeout=60) as response:
    for row in csv.DictReader(io.TextIOWrapper(response, "utf-8")):
      image, label = row["ImageID"], row["LabelName"]
      if label == PLATE:
        plates[image].append([float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax", "IsGroupOf")])
      elif label in DISTRACTIONS:
        distracting.add(image)
      elif label in VEHICLES:
        excluded.add(image)
  empty = sorted(distracting - excluded - plates.keys())
  RAW.mkdir(parents=True, exist_ok=True)
  cache.write_text(json.dumps({"plates": plates, "empty": empty}))
  return plates, empty


def open_images(name: str, plate_pictures: int, empty_pictures: int) -> list[dict]:
  plates, empty = open_images_labels(name)
  choice = random.Random(1)
  with_plates = sorted(plates)
  choice.shuffle(with_plates)
  choice.shuffle(empty)
  wanted = with_plates[:plate_pictures] + empty[:empty_pictures]
  folder = RAW / "open-images" / name
  folder.mkdir(parents=True, exist_ok=True)

  failed: list[str] = []

  def load(image: str) -> dict | None:
    path = folder / f"{image}.jpg"
    try:
      if not path.exists() and not load_picture(f"{OPEN_IMAGES_PICTURES}/{FOLDERS[name]}/{image}.jpg", path):
        return None
    except ConnectionError as error:
      failed.append(str(error))
      return None
    picture = cv2.imread(str(path))
    if picture is None:
      path.unlink()
      failed.append(f"{path.name} is damaged")
      return None
    height, width = picture.shape[:2]
    entry = {"image": str(path), "source": "open-images", "plates": [], "ignored": []}
    for x1, y1, x2, y2, group in plates.get(image, []):
      entry["ignored" if group else "plates"].append([x1 * width, y1 * height, x2 * width, y2 * height])
    return entry

  print(f"loading {len(wanted)} Open Images pictures ({name})", flush=True)
  entries = []
  with ThreadPoolExecutor(48) as pool:
    for index, entry in enumerate(pool.map(load, wanted), 1):
      if entry:
        entries.append(entry)
      if index % 1000 == 0:
        print(f"  {index} of {len(wanted)}, {len(failed)} failed", flush=True)
  gone = len(wanted) - len(entries) - len(failed)
  print(f"  {len(entries)} loaded, {gone} no longer exist, {len(failed)} failed", flush=True)
  if failed:
    raise SystemExit(f"{len(failed)} pictures are missing, for example {failed[0]}\nrun `prepare` again, it loads only those")
  return entries


def uc3m() -> dict[str, list[dict]]:
  """1975 pictures of Spanish plates, with the split of its authors."""
  folder = RAW / "UC3M-LP"
  if not folder.exists():
    partial = RAW / "UC3M-LP.part"
    with zipfile.ZipFile(fetch(UC3M_URL, RAW / "UC3M-LP.zip")) as archive:
      archive.extractall(partial)
    partial.rename(folder)
  # `imagePath` in the labels names another picture; the right one has the name of the label file.
  labels = sorted(path for path in folder.rglob("*.json") if path.with_suffix(".jpg").exists())
  smaller = RAW / "uc3m-smaller"

  def convert(path: Path) -> tuple[str, dict]:
    name = "test" if path.parent.name == "test" else "train"
    label, target = json.loads(path.read_text()), smaller / name / f"{path.stem}.jpg"
    size = np.array([label["imageWidth"], label["imageHeight"]])
    ratio = min(1, LONGEST / size.max())
    if not target.exists():
      # 20 megapixels would slow down the training, and the model only sees 640 pixels.
      picture = cv2.imread(str(path.with_suffix(".jpg")), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
      if picture.shape[:2] != (size[1], size[0]):
        raise SystemExit(f"{path} does not belong to its picture")
      target.parent.mkdir(parents=True, exist_ok=True)
      cv2.imwrite(str(target), cv2.resize(picture, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA))
    boxes = []
    for plate in label["lps"]:
      corners = np.array(plate["poly_coord"], float) * ratio
      boxes.append([*corners.min(0).tolist(), *corners.max(0).tolist()])
    return name, {"image": str(target), "source": "uc3m", "plates": boxes, "ignored": []}

  print(f"converting {len(labels)} pictures of UC3M-LP")
  sets: dict[str, list[dict]] = {"train": [], "test": []}
  with ThreadPoolExecutor(8) as pool:
    for name, entry in pool.map(convert, labels):
      sets[name].append(entry)
  return sets


def prepare(small: bool = False) -> None:
  """`small` loads a few hundred pictures to try the training out."""
  fetch(BASE_URL, BASE_MODEL)
  if small:
    counts = {"val": (300, 300)}
    spanish: dict[str, list[dict]] = {}
  else:
    counts = {"train": (12000, 8000), "val": (800, 800), "test": (1500, 1500)}
    spanish = uc3m()
  sets = {name: open_images(name, *count) + spanish.get(name, []) for name, count in counts.items()}
  if small:
    # Only to see that everything works: the training sees none of the pictures it is measured with.
    entries = sets["val"]
    random.Random(1).shuffle(entries)
    sets = {"train": entries[150:], "val": entries[:150], "test": entries[:150]}
  SETS.mkdir(parents=True, exist_ok=True)
  for name, entries in sets.items():
    (SETS / f"{name}.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    plates = sum(len(entry["plates"]) for entry in entries)
    print(f"{name}: {len(entries)} pictures, {plates} plates, {sum(not e['plates'] for e in entries)} without a plate")


def read_set(name: str) -> list[dict]:
  path = SETS / f"{name}.jsonl"
  if not path.exists():
    raise SystemExit("no pictures yet, run `plate-model prepare` first")
  return [json.loads(line) for line in path.read_text().splitlines()]
