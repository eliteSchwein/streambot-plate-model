"""The plate model of the backend as a trainable PyTorch module, read from its ONNX file.

The structure is kept exactly: AMD's compiler is known to run it completely on the XDNA1 NPU. After the training only
the weights are written back into the same ONNX file."""
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import helper, numpy_helper
from torch import nn

STRIDES = (8, 16, 32)
STEPS = 16
# Per stride the distances to the four edges and the score, before the sigmoid.
OUTPUTS = [
  f"/model/model.22/{head}.{scale}/{head}.{scale}.2/Conv_output_0" for scale in range(3) for head in ("cv2", "cv3")
]


def _symmetric(pads: list[int]) -> tuple[int, int]:
  if pads[:2] != pads[2:]:
    raise ValueError(f"asymmetric padding {pads}")
  return pads[0], pads[1]


class PlateNetwork(nn.Module):
  def __init__(self, path: Path) -> None:
    super().__init__()
    graph = onnx.load(str(path)).graph
    self.input = graph.input[0].name
    producers = {output: node for node in graph.node for output in node.output}
    needed: set[int] = set()
    pending = list(OUTPUTS)
    while pending:
      node = producers.get(pending.pop())
      if node is not None and id(node) not in needed:
        needed.add(id(node))
        pending += node.input
    self.nodes = [node for node in graph.node if id(node) in needed]
    constants = {tensor.name: numpy_helper.to_array(tensor) for tensor in graph.initializer}
    self.weights = nn.ParameterDict()
    self.names: dict[str, str] = {}
    self.constants: dict[str, np.ndarray] = {}
    for node in self.nodes:
      for index, name in enumerate(node.input):
        if name not in constants:
          continue
        if node.op_type == "Conv" and index > 0:
          key = name.replace(".", "_").replace("/", "_")
          self.names[key] = name
          self.weights[key] = nn.Parameter(torch.from_numpy(constants[name].copy()))
        else:
          self.constants[name] = constants[name]
    self.keys = {name: key for key, name in self.names.items()}
    # Values are dropped after their last use, or the training would keep all of them.
    self.last_use = {name: index for index, node in enumerate(self.nodes) for name in node.input}

  def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
    values = {self.input: images}
    for index, node in enumerate(self.nodes):
      results = self._run(node, values)
      values.update(zip(node.output, results, strict=False))
      for name in node.input:
        if self.last_use.get(name) == index and name not in OUTPUTS:
          values.pop(name, None)
    return [values[name] for name in OUTPUTS]

  def _run(self, node: onnx.NodeProto, values: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    attributes = {item.name: helper.get_attribute_value(item) for item in node.attribute}
    inputs = [
      self.weights[self.keys[name]] if name in self.keys else values.get(name) for name in node.input
    ]

    def constant(position: int) -> list[int]:
      return self.constants[node.input[position]].tolist()

    x = inputs[0]
    match node.op_type:
      case "Conv":
        bias = inputs[2] if len(inputs) > 2 else None
        padding = _symmetric(attributes.get("pads", [0, 0, 0, 0]))
        return [F.conv2d(x, inputs[1], bias, attributes.get("strides", 1), padding, 1, attributes.get("group", 1))]
      case "Sigmoid":
        return [x.sigmoid()]
      case "Mul":
        return [x * inputs[1]]
      case "Add":
        return [x + inputs[1]]
      case "Concat":
        return [torch.cat(inputs, attributes["axis"])]
      case "Split":
        sizes = constant(1)
        return list(x.split(sizes, attributes.get("axis", 0)))
      case "Slice":
        starts, ends, axes = constant(1), constant(2), constant(3)
        steps = constant(4) if len(node.input) > 4 else [1] * len(axes)
        for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
          index = [slice(None)] * x.ndim
          index[axis] = slice(start, end, step)
          x = x[tuple(index)]
        return [x]
      case "MaxPool" | "AveragePool":
        pads = _symmetric(attributes.get("pads", [0, 0, 0, 0]))
        kernel, strides = attributes["kernel_shape"], attributes["strides"]
        if attributes.get("ceil_mode", 0):
          raise ValueError("pooling with ceil_mode is not supported")
        if node.op_type == "MaxPool":
          return [F.max_pool2d(x, kernel, strides, pads)]
        return [F.avg_pool2d(x, kernel, strides, pads, count_include_pad=bool(attributes.get("count_include_pad", 0)))]
      case "Resize":
        return [F.interpolate(x, scale_factor=2, mode="nearest")]
      case other:
        raise ValueError(f"{other} is not supported")

  def save(self, base: Path, output: Path) -> None:
    """The base model with the current weights."""
    model = onnx.load(str(base))
    for tensor in model.graph.initializer:
      if tensor.name in self.keys:
        weights = self.weights[self.keys[tensor.name]].detach().float().cpu().numpy()
        tensor.CopyFrom(numpy_helper.from_array(weights, tensor.name))
    onnx.checker.check_model(model)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output))


def cells(size: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
  """The center of every cell in pixels and its stride."""
  centers, strides = [], []
  for stride in STRIDES:
    line = (torch.arange(size // stride, device=device) + 0.5) * stride
    y, x = torch.meshgrid(line, line, indexing="ij")
    centers.append(torch.stack((x, y), -1).view(-1, 2))
    strides.append(torch.full((len(centers[-1]), 1), float(stride), device=device))
  return torch.cat(centers), torch.cat(strides)


def flatten(outputs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
  """Distances (batch, cells, 4, steps) and scores (batch, cells), both before their softmax or sigmoid."""
  distances = torch.cat([value.flatten(2) for value in outputs[::2]], 2)
  scores = torch.cat([value.flatten(2) for value in outputs[1::2]], 2)
  return distances.transpose(1, 2).unflatten(2, (4, STEPS)), scores[:, 0]


def decode(distances: torch.Tensor, centers: torch.Tensor, strides: torch.Tensor) -> torch.Tensor:
  """Boxes (x1, y1, x2, y2) in pixels, the same calculation as `yolo_plates` in the backend."""
  steps = torch.arange(STEPS, device=distances.device, dtype=torch.float32)
  edges = (distances.float().softmax(-1) @ steps) * strides
  return torch.cat((centers - edges[..., :2], centers + edges[..., 2:]), -1)
