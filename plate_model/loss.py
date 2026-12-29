"""The YOLO loss with task aligned assignment: every plate trains the cells that already find it best."""
import math

import torch
import torch.nn.functional as F

from .network import STEPS, cells, decode, flatten

CANDIDATES = 10
BOX_WEIGHT, SCORE_WEIGHT, STEP_WEIGHT = 7.5, 0.5, 1.5


def ciou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  eps = 1e-7
  size_a, size_b = (a[..., 2:] - a[..., :2]).clamp(eps), (b[..., 2:] - b[..., :2]).clamp(eps)
  shared = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(0).prod(-1)
  iou = shared / (size_a.prod(-1) + size_b.prod(-1) - shared + eps)
  hull = torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])
  distance = ((a[..., :2] + a[..., 2:] - b[..., :2] - b[..., 2:]) ** 2).sum(-1) / 4
  aspect = 4 / math.pi**2 * (torch.atan(size_a[..., 0] / size_a[..., 1]) - torch.atan(size_b[..., 0] / size_b[..., 1])) ** 2
  with torch.no_grad():
    weight = aspect / (1 - iou + aspect + eps)
  return iou - distance / ((hull**2).sum(-1) + eps) - weight * aspect


def _inside(centers: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
  """(boxes, cells)"""
  return torch.cat((centers[None] - boxes[:, None, :2], boxes[:, None, 2:] - centers[None]), -1).amin(-1) > 0


@torch.no_grad()
def assign(scores: torch.Tensor, boxes: torch.Tensor, plates: torch.Tensor, centers: torch.Tensor):
  """For one picture: the cells that are trained, their plate and their target score."""
  overlap = ciou(plates[:, None], boxes[None]).clamp(0)
  inside = _inside(centers, plates)
  # Small plates can lie between the centers of all cells.
  nearest = torch.cdist((plates[:, :2] + plates[:, 2:]) / 2, centers).argmin(1)
  inside[torch.arange(len(plates), device=plates.device), nearest] = True
  metric = scores.sigmoid()[None].sqrt() * overlap**6 * inside
  chosen = torch.zeros_like(inside)
  chosen.scatter_(1, metric.topk(CANDIDATES, 1).indices, True)
  chosen[torch.arange(len(plates), device=plates.device), nearest] = True
  chosen &= inside
  # A cell belongs to the plate it overlaps most.
  best = torch.where(chosen, overlap, -1).argmax(0)
  mask = chosen.any(0)
  chosen &= F.one_hot(best, len(plates)).T.bool()
  # Never zero, or a plate that no cell finds yet would not be trained at all.
  metric = (metric + 1e-9) * chosen
  reached = (overlap * chosen).amax(1, keepdim=True).clamp(0.1)
  target = metric / metric.amax(1, keepdim=True).clamp(1e-9) * reached
  return mask, best[mask], target.amax(0)


def detection_loss(outputs: list[torch.Tensor], plates: list[torch.Tensor], ignored: list[torch.Tensor], size: int):
  """`plates` and `ignored` hold the boxes of each picture in pixels. Returns the loss and its three parts."""
  distances, scores = flatten(outputs)
  distances, scores = distances.float(), scores.float()
  centers, strides = cells(size, scores.device)
  boxes = decode(distances, centers, strides)
  targets, weights = torch.zeros_like(scores), torch.ones_like(scores)
  box_loss, step_loss = scores.new_zeros(()), scores.new_zeros(())
  for index, (truth, skip) in enumerate(zip(plates, ignored, strict=True)):
    if len(skip):
      weights[index][_inside(centers, skip).any(0)] = 0
    if not len(truth):
      continue
    mask, matched, target = assign(scores[index], boxes[index], truth, centers)
    targets[index], weights[index][mask] = target, 1
    goal, weight = truth[matched], target[mask]
    box_loss = box_loss + ((1 - ciou(boxes[index][mask], goal)) * weight).sum()
    edges = torch.cat((centers[mask] - goal[:, :2], goal[:, 2:] - centers[mask]), -1) / strides[mask]
    edges = edges.clamp(0, STEPS - 1.01)
    low = edges.long()
    logits = distances[index][mask].flatten(0, 1)
    share = (edges - low).flatten()
    steps = F.cross_entropy(logits, low.flatten(), reduction="none") * (1 - share)
    steps = steps + F.cross_entropy(logits, low.flatten() + 1, reduction="none") * share
    step_loss = step_loss + (steps.view(-1, 4).mean(-1) * weight).sum()
  total = targets.sum().clamp(1)
  score_loss = (F.binary_cross_entropy_with_logits(scores, targets, reduction="none") * weights).sum() / total
  parts = torch.stack((box_loss / total * BOX_WEIGHT, score_loss * SCORE_WEIGHT, step_loss / total * STEP_WEIGHT))
  return parts.sum(), parts.detach()
