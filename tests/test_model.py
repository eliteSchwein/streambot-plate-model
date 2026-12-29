import random
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import pytest
import torch

from plate_model.dataset import TrainingPictures, letterbox
from plate_model.evaluate import Picture, measure, suppress
from plate_model.loss import detection_loss
from plate_model.network import OUTPUTS, STEPS, PlateNetwork, cells, decode, flatten
from plate_model.paths import BASE_MODEL
from plate_model.synthetic import draw_plate, paste_plate

needs_model = pytest.mark.skipif(not BASE_MODEL.exists(), reason="run `plate-model prepare --small` first")


def outputs_for(boxes: torch.Tensor, score: float) -> list[torch.Tensor]:
  """What a perfect model returns: every cell inside a box knows its edges."""
  result = []
  for stride in (8, 16, 32):
    count = 640 // stride
    centers = cells(640)[0][cells(640)[1][:, 0] == stride]
    distances = torch.full((count * count, 4, STEPS), -20.0)
    scores = torch.full((count * count,), -8.0)
    for box in boxes:
      edges = torch.cat((centers - box[:2], box[2:] - centers), -1) / stride
      inside = (edges.amin(-1) > 0) & (edges.amax(-1) < STEPS - 1)
      for cell in inside.nonzero()[:, 0]:
        low = edges[cell].long()
        share = edges[cell] - low
        distances[cell, range(4), low] = (1 - share).clamp(1e-9).log()
        distances[cell, range(4), low + 1] = share.clamp(1e-9).log()
        scores[cell] = score
    result.append(distances.flatten(1).T.reshape(1, 4 * STEPS, count, count))
    result.append(scores.reshape(1, 1, count, count))
  return result


def test_boxes_survive_the_way_through_the_outputs():
  box = torch.tensor([[100.0, 200.0, 220.0, 236.0]])
  distances, scores = flatten(outputs_for(box, 4.0))
  boxes = decode(distances, *cells(640))[0][scores[0] > 0]
  assert len(boxes) > 3
  assert torch.allclose(boxes, box.expand_as(boxes), atol=0.1)


def test_loss_prefers_right_answers_and_skips_ignored_areas():
  box, nothing = torch.tensor([[100.0, 200.0, 220.0, 236.0]]), torch.zeros((0, 4))
  right, _ = detection_loss(outputs_for(box, 4.0), [box], [nothing], 640)
  wrong, _ = detection_loss(outputs_for(box + 60, 4.0), [box], [nothing], 640)
  assert right < wrong / 3
  false_hit, _ = detection_loss(outputs_for(box, 4.0), [nothing], [nothing], 640)
  ignored, _ = detection_loss(outputs_for(box, 4.0), [nothing], [box], 640)
  assert ignored < false_hit / 10


def test_loss_trains_a_plate_smaller_than_a_cell():
  tiny = torch.tensor([[101.0, 201.0, 103.0, 203.0]])
  outputs = [value.requires_grad_() for value in outputs_for(torch.zeros((0, 4)), 0.0)]
  loss, _ = detection_loss(outputs, [tiny], [torch.zeros((0, 4))], 640)
  loss.backward()
  assert loss.isfinite() and outputs[0].grad.abs().sum() > 0


def test_synthetic_plates_are_where_their_box_is():
  choice = random.Random(3)
  assert draw_plate(choice).shape[2] == 3
  for width in (30, 150, 500):
    image = np.full((640, 640, 3), 90, np.uint8)
    box = paste_plate(image, width, choice)
    if box is None:
      continue
    changed = np.argwhere((image != 90).any(-1))
    assert np.abs(changed.min(0)[::-1] - box[:2]).max() <= 2
    assert np.abs(changed.max(0)[::-1] - box[2:]).max() <= 2


def test_training_pictures_keep_boxes_inside(tmp_path: Path):
  path = tmp_path / "picture.jpg"
  image = np.full((700, 1000, 3), 120, np.uint8)
  image[300:330, 400:520] = 230
  cv2.putText(image, "AB 123", (402, 324), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
  cv2.imwrite(str(path), image)
  entries = [
    {"image": str(path), "source": "test", "plates": [[400, 300, 520, 330]], "ignored": []},
    {"image": str(path), "source": "test", "plates": [], "ignored": []},
  ]
  pictures = TrainingPictures(entries)
  seen = 0
  for seed in range(60):
    canvas, plates, ignored = pictures.sample(seed)
    assert canvas.shape == (640, 640, 3)
    for boxes in (plates, ignored):
      assert boxes.shape[1] == 4 and (boxes >= -1).all() and (boxes <= 641).all()
    seen += len(plates)
  assert seen > 20


def test_measure_counts_found_and_false_hits(tmp_path: Path):
  path = tmp_path / "picture.png"
  cv2.imwrite(str(path), np.zeros((640, 640, 3), np.uint8))
  entry = {"image": str(path), "source": "test", "ignored": []}
  pictures = [Picture({**entry, "plates": [[10, 10, 110, 40]]}, False), Picture({**entry, "plates": []}, False)]
  hit, false = np.array([[10, 10, 108, 40, 0.9]]), np.array([[300, 300, 400, 330, 0.6]])
  report = measure(pictures, [hit, false], 0.5)
  assert report["found"] == 1 and report["false"] == 1 and report["ap"] == pytest.approx(1)
  assert measure(pictures, [hit[:0], false], 0.7)["found"] == 0


def test_suppress_keeps_the_surest_box():
  found = np.array([[0, 0, 100, 30, 0.6], [2, 0, 101, 30, 0.9], [300, 0, 400, 30, 0.5]])
  assert suppress(found)[:, 4].tolist() == [0.9, 0.5]


def test_letterbox_is_centered():
  canvas, ratio, x, y = letterbox(np.zeros((360, 1280, 3), np.uint8))
  assert canvas.shape == (640, 640, 3) and (ratio, x, y) == (0.5, 0, 230)


@needs_model
def test_network_calculates_the_same_as_the_onnx_file(tmp_path: Path):
  import onnx
  part = tmp_path / "part.onnx"
  onnx.utils.extract_model(str(BASE_MODEL), str(part), ["images"], OUTPUTS)
  images = np.random.default_rng(1).random((1, 3, 640, 640), np.float32)
  expected = onnxruntime.InferenceSession(str(part), providers=["CPUExecutionProvider"]).run(None, {"images": images})
  network = PlateNetwork(BASE_MODEL).eval()
  with torch.no_grad():
    for value, wanted in zip(network(torch.from_numpy(images)), expected, strict=True):
      assert np.abs(value.numpy() - wanted).max() < 0.01


@needs_model
def test_saving_changes_only_the_weights(tmp_path: Path):
  import onnx
  network = PlateNetwork(BASE_MODEL)
  with torch.no_grad():
    for weight in network.parameters():
      weight.mul_(1.01)
  network.save(BASE_MODEL, tmp_path / "new.onnx")
  old, new = onnx.load(str(BASE_MODEL)), onnx.load(str(tmp_path / "new.onnx"))
  assert [node.SerializeToString() for node in old.graph.node] == [node.SerializeToString() for node in new.graph.node]
  assert [tensor.dims for tensor in old.graph.initializer] == [tensor.dims for tensor in new.graph.initializer]
  again = PlateNetwork(tmp_path / "new.onnx")
  assert all(torch.equal(a, b) for a, b in zip(network.parameters(), again.parameters(), strict=True))


class Answer:
  def __init__(self, data: bytes) -> None:
    self.data = data

  def __enter__(self):
    return self

  def __exit__(self, *_):
    return None

  def read(self) -> bytes:
    return self.data


def test_an_outage_is_tried_again_and_a_missing_picture_is_not(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  from urllib.error import HTTPError, URLError

  from plate_model import download

  answers: list = []

  def urlopen(*_, **__):
    answer = answers.pop(0)
    if isinstance(answer, Exception):
      raise answer
    return Answer(answer)

  monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
  monkeypatch.setattr(download.time, "sleep", lambda _: None)
  target = tmp_path / "picture.jpg"
  answers += [URLError("no name resolution"), TimeoutError(), b"picture"]
  assert download.load_picture("http://server/picture", target) and target.read_bytes() == b"picture"
  answers += [HTTPError("url", 404, "", None, None)]
  assert not download.load_picture("http://server/picture", tmp_path / "gone.jpg") and not answers
  answers += [HTTPError("url", 429, "", {"Retry-After": "600"}, None)]
  with pytest.raises(download.TooManyRequests, match="600"):
    download.load_picture("http://server/picture", tmp_path / "later.jpg")
  answers += [URLError("no name resolution")] * download.ATTEMPTS
  with pytest.raises(ConnectionError):
    download.load_picture("http://server/picture", tmp_path / "failed.jpg")
  assert [path.name for path in tmp_path.iterdir()] == ["picture.jpg"]


def test_an_invisible_plate_is_not_trained():
  from plate_model.dataset import _visible

  choice = random.Random(2)
  image = np.full((640, 640, 3), 90, np.uint8)
  box = np.array(paste_plate(image, 200, choice))
  assert _visible(image, box)
  noise = np.random.default_rng(1).normal(0, 3, image.shape)
  assert not _visible(np.clip(image * 0.02 + noise, 0, 255).astype(np.uint8), box)


def test_pictures_with_false_hits_are_shown_more_often(tmp_path: Path):
  from plate_model.dataset import TrainingPictures

  entries = []
  for index in range(20):
    # The brightness tells which picture was used.
    cv2.imwrite(str(tmp_path / f"{index}.png"), np.full((640, 640, 3), 200 if index == 0 else 40, np.uint8))
    entries.append({"image": str(tmp_path / f"{index}.png"), "plates": [], "ignored": []})
  pictures = TrainingPictures(entries, synthetic=0)
  pictures.with_plates = pictures.empty
  seen = lambda: sum(pictures.sample(seed)[0].max() > 180 for seed in range(100))  # noqa: E731
  before = seen()
  pictures.hard = entries[:1]
  assert seen() > before + 5
