import copy
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import TrainingPictures, collate
from .download import read_set
from .evaluate import load, measure, predict_torch, show, wrongly_found
from .loss import detection_loss
from .network import PlateNetwork
from .paths import BASE_MODEL, RUNS

# Rounds after which the pictures with false hits are searched again.
HARD_EVERY = 8


class Average:
  """The slow average of the weights is steadier than the last step."""

  def __init__(self, network: torch.nn.Module) -> None:
    self.network, self.steps = copy.deepcopy(network).eval().requires_grad_(False), 0

  @torch.no_grad()
  def update(self, network: torch.nn.Module) -> None:
    self.steps += 1
    share = 0.9995 * (1 - math.exp(-self.steps / 500))
    for slow, weight in zip(self.network.parameters(), network.parameters(), strict=True):
      slow.lerp_(weight, 1 - share)


def quality(report: dict[str, float]) -> float:
  """Found plates count, false hits cost: ten of them in a hundred pictures as much as 5 % of the plates."""
  return report["ap"] + report["found"] - 0.5 * report["false"]


def train(name: str, epochs: int, batch: int, rate: float, workers: int, resume: bool, threshold: float) -> Path:
  if not torch.cuda.is_available():
    raise SystemExit("the training needs an NVIDIA GPU")
  folder = RUNS / name
  last, best = folder / "last.pt", folder / "best.pt"
  if folder.exists() and not resume:
    raise SystemExit(f"{folder} exists already; use --resume or another --name")
  folder.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(1)
  torch.backends.cudnn.benchmark = True
  network = PlateNetwork(BASE_MODEL).cuda().to(memory_format=torch.channels_last)
  average = Average(network)
  weights = [weight for weight in network.parameters() if weight.ndim > 1]
  others = [weight for weight in network.parameters() if weight.ndim <= 1]
  optimizer = torch.optim.AdamW(
    [{"params": weights, "weight_decay": 5e-4}, {"params": others, "weight_decay": 0}], rate, fused=True)
  pictures = TrainingPictures(read_set("train"))
  loader = DataLoader(
    pictures, batch, num_workers=workers, collate_fn=collate, pin_memory=True, drop_last=True, prefetch_factor=4)
  if not len(loader):
    raise SystemExit("fewer pictures than one batch")
  steps = epochs * len(loader)
  warmup = min(500, max(1, steps // 10))
  schedule = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda step: min(1, (step + 1) / warmup) * (0.02 + 0.98 * (1 + math.cos(math.pi * min(1, step / steps))) / 2))
  checks = load(read_set("val"))
  start, record = 0, -math.inf
  if resume and last.exists():
    state = torch.load(last, weights_only=True)
    network.load_state_dict(state["network"])
    average.network.load_state_dict(state["average"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    start, record, average.steps = state["epoch"], state["record"], state["steps"]
  else:
    report = measure(checks, predict_torch(average.network, checks), threshold)
    print(show("before the training", report), flush=True)
  for epoch in range(start, epochs):
    pictures.epoch = epoch
    if epoch % HARD_EVERY == 0 or not pictures.hard:
      pictures.hard = wrongly_found(average.network, pictures.empty)
      print(f"  {len(pictures.hard)} of {len(pictures.empty)} pictures without a plate cause false hits", flush=True)
    began, total = time.monotonic(), torch.zeros(3, device="cuda")
    for images, plates, ignored in loader:
      images = images.cuda(non_blocking=True).to(memory_format=torch.channels_last).float() / 255
      with torch.autocast("cuda", torch.bfloat16):
        outputs = network(images)
      loss, parts = detection_loss(outputs, [box.cuda() for box in plates], [box.cuda() for box in ignored], images.shape[-1])
      if not loss.isfinite():
        raise SystemExit("the loss is not finite, use a lower --rate")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(network.parameters(), 10)
      optimizer.step()
      schedule.step()
      average.update(network)
      total += parts
    box, score, step = (total / len(loader)).tolist()
    report = measure(checks, predict_torch(average.network, checks), threshold)
    duration = time.monotonic() - began
    left = duration * (epochs - epoch - 1) / 60
    print(f"{epoch + 1}/{epochs} loss: box {box:.3f} score {score:.3f} edges {step:.3f} | {duration:.0f} s, {left:.0f} min left")
    print(show("  now", report), flush=True)
    with (folder / "log.jsonl").open("a") as log:
      log.write(json.dumps({"epoch": epoch + 1, "box": box, "score": score, "edges": step, **report}) + "\n")
    if quality(report) > record:
      record = quality(report)
      torch.save(average.network.state_dict(), best)
    state = {
      "network": network.state_dict(), "average": average.network.state_dict(), "optimizer": optimizer.state_dict(),
      "schedule": schedule.state_dict(), "epoch": epoch + 1, "record": record, "steps": average.steps}
    # A crash while writing must not cost the whole run.
    torch.save(state, last.with_suffix(".part"))
    os.replace(last.with_suffix(".part"), last)
  return best
