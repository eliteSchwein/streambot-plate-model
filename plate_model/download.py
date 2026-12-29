"""Fetches the pictures and writes one list per set: data/sets/{train,val,test}.jsonl.

Every line is {"image": path, "source": name, "plates": [[x1, y1, x2, y2], ...], "ignored": [...]} in pixels."""
import csv
import hashlib
import html
import io
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

import cv2
import numpy as np

from .paths import BASE_MODEL, CREDITS, GERMAN_CROPS, RAW, SETS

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
GERMAN_CROPS_URL = "https://zenodo.org/api/records/3967850/files/eu-license-plates-0.0.1.zip/content"
COMMONS = "https://commons.wikimedia.org/w/api.php"
# Licenses that only ask for the name of the author. `credits/commons.csv` lists all pictures.
COMMONS_SEARCHES = (
  'deepcat:"License plates of Germany" haslicense:attribution filetype:bitmap',
  'deepcat:"Automobiles in Germany" haslicense:unrestricted filetype:bitmap',
  'deepcat:"Automobiles in Germany" haslicense:attribution filetype:bitmap',
)
FREE_LICENSE = re.compile(r"(CC0.*|Public domain|CC BY \d\.\d( \w\w)?)")
# The confidence of the model to start from: it is right with nearly all of these.
SURE = 0.6
AGENT = {"User-Agent": "streambot-plate-model/0.1 (training pictures)"}
# Seconds between two pictures; Wikimedia blocks faster downloads.
COMMONS_PAUSE = 1.5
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


class TooManyRequests(Exception):
  def __init__(self, seconds: int) -> None:
    super().__init__(f"the server asks for a pause of {seconds} seconds")


def load_picture(url: str, target: Path) -> bool:
  """False when the server does not have the picture. Other errors are tried again, a short outage must not cost
  thousands of pictures, and raised in the end."""
  for attempt in range(ATTEMPTS):
    try:
      with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=20) as response:
        data = response.read()
      partial = target.with_suffix(".part")
      partial.write_bytes(data)
      partial.rename(target)
      return True
    except urllib.error.HTTPError as error:
      if error.code in (403, 404):
        return False
      if error.code == 429:
        # The server wants fewer requests: stop, and do not try again before the time it asks for.
        raise TooManyRequests(int(error.headers.get("Retry-After") or 600)) from error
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


def german_crops() -> None:
  """Photos of single plates, most of them German. `synthetic.py` puts them into other pictures."""
  if GERMAN_CROPS.exists():
    return
  partial = RAW / "eu-crops.part"
  with zipfile.ZipFile(fetch(GERMAN_CROPS_URL, RAW / "eu-crops.zip")) as archive:
    archive.extractall(partial)
  partial.rename(GERMAN_CROPS)


def _commons_files(count: int) -> list[dict]:
  """Title, address of a smaller version, author and license."""
  cache = RAW / "commons.json"
  if cache.exists():
    return json.loads(cache.read_text())[:count]
  files: dict[str, dict] = {}
  for number, search in enumerate(COMMONS_SEARCHES, 1):
    following: dict = {}
    while len(files) < count * number // len(COMMONS_SEARCHES):
      query = {
        "action": "query", "format": "json", "generator": "search", "gsrsearch": search, "gsrnamespace": 6, "gsrlimit": 50,
        # Sorted by title, whole museums come first, with cars without plates.
        "gsrsort": "random",
        "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 1280,
        "iiextmetadatafilter": "LicenseShortName|Artist", **following,
      }
      target = RAW / "commons-page.json"
      if not load_picture(f"{COMMONS}?{urllib.parse.urlencode(query)}", target):
        raise SystemExit("Wikimedia Commons refuses the search")
      page = json.loads(target.read_text())
      for file in page.get("query", {}).get("pages", {}).values():
        info = file.get("imageinfo", [{}])[0]
        details = {key: value["value"] for key, value in info.get("extmetadata", {}).items()}
        if "thumburl" in info and FREE_LICENSE.fullmatch(details.get("LicenseShortName", "")):
          author = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", "", details.get("Artist", "unknown")))).strip()
          files[file["title"]] = {
            "title": file["title"], "url": info["thumburl"], "page": info["descriptionurl"], "author": author,
            "license": details["LicenseShortName"]}
      following = page.get("continue", {})
      print(f"  search {number}: {len(files)} pictures", flush=True)
      if not following:
        break
      time.sleep(0.5)
  (RAW / "commons-page.json").unlink(missing_ok=True)
  cache.write_text(json.dumps(list(files.values())))
  return list(files.values())


def german_cars(count: int) -> list[dict]:
  """Pictures of cars in Germany. They have no labels, so the model to start from marks the plates: sure ones are
  trained, uncertain ones ignored, and pictures without a sure one are left out."""
  from .evaluate import Picture, predict_onnx

  files, folder = _commons_files(count), RAW / "commons"
  folder.mkdir(parents=True, exist_ok=True)

  print(f"loading {len(files)} pictures of cars in Germany, one after the other", flush=True)
  entries = []
  for file in files:
    path = folder / f"{hashlib.sha1(file['title'].encode()).hexdigest()[:16]}.jpg"
    if not path.exists():
      time.sleep(COMMONS_PAUSE)
      try:
        if not load_picture(file["url"], path):
          continue
      except TooManyRequests as error:
        print(f"  {error}; going on with the {len(entries)} pictures so far, run `prepare` again later for more")
        break
    if cv2.imread(str(path)) is not None:
      entries.append({"image": str(path), "source": "commons", "plates": [], "ignored": [], "file": file})
  pictures = [Picture(entry, False) for entry in entries]
  used = []
  for entry, picture, found in zip(entries, pictures, predict_onnx(BASE_MODEL, pictures), strict=True):
    for x1, y1, x2, y2, score in found.tolist():
      box = [(x1 - picture.x) / picture.ratio, (y1 - picture.y) / picture.ratio,
             (x2 - picture.x) / picture.ratio, (y2 - picture.y) / picture.ratio]
      entry["plates" if score >= SURE else "ignored"].append(box)
    if entry["plates"]:
      used.append(entry)
  CREDITS.parent.mkdir(exist_ok=True)
  with CREDITS.open("w", newline="") as output:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["page", "author", "license"])
    writer.writerows(sorted([entry["file"][key] for key in ("page", "author", "license")] for entry in used))
  for entry in used:
    del entry["file"]
  print(f"  {len(used)} with a plate", flush=True)
  return used


def prepare(small: bool = False, cars: int = 0) -> None:
  """`small` loads a few hundred pictures to try the training out, `cars` adds pictures of cars in Germany."""
  fetch(BASE_URL, BASE_MODEL)
  german_crops()
  if small:
    counts = {"val": (300, 300)}
    more: dict[str, list[dict]] = {}
  else:
    counts = {"train": (12000, 8000), "val": (800, 800), "test": (1500, 1500)}
    more = uc3m()
    if cars:
      more["train"] += german_cars(cars)
  sets = {name: open_images(name, *count) + more.get(name, []) for name, count in counts.items()}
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
