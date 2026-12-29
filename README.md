# Streambot plate model

Trains the license plate detector of the [Streambot webcam filter](https://github.com/eliteSchwein/streambot-local-backend) for European plates and the AMD XDNA1 NPU (Ryzen 7040/8040).

The training continues from the model in use, `yolo-v9-t-640-license-plates-end2end`. Its structure is proven to run completely on the XDNA1 NPU, so only the weights change. The backend needs no changes for a new model.

**The trained model is in [`weights`](weights/README.md)**, with its results, limits and sources.

The goals: fewer false hits in webcam pictures (faces, shirts, posters, dark and noisy rooms), and plates that are found from far away up to very close.

## What you need

- Linux with an NVIDIA GPU (developed with an RTX 4090) and [uv](https://docs.astral.sh/uv/)
- about 20 GB of disk space
- a checkout of `streambot-local-backend` in `~/RustroverProjects`, or its path in `STREAMBOT_BACKEND`; its script makes the 8-bit model

## Try it out

A few hundred pictures and three short rounds show that everything works. The result is of no use.

```sh
uv sync
uv run plate-model prepare --small
uv run plate-model train --name test --epochs 3 --batch 16
```

## Train

```sh
uv run plate-model prepare                 # once: loads about 20000 pictures
uv run plate-model preview                 # optional: runs/preview.jpg shows training pictures with their boxes
uv run plate-model train --name eu1        # shows the time left after each round; go on after a stop with --resume
uv run plate-model export --name eu1       # models/eu1/plate_640_xdna_xint8.onnx, takes about 7 minutes
uv run plate-model compare --name eu1      # the model in use and the new one, on pictures neither was trained with here
```

`compare` shows for normal pictures, dark pictures and German plates put into other pictures how many plates are found, by their width in the 640 pixel input, and how many false hits there are per picture without a plate. Take a new model only if it is better in all three. The old model may have seen some of the test pictures in its own training, which is unknown.

`prepare --german-cars 1000` also loads pictures of cars in Germany from Wikimedia Commons, slowly because the server blocks fast downloads. They have no labels: the model to start from marks the plates, and `credits/commons.csv` lists the authors, who must be named when a model trained with them is published.

If the GPU runs out of memory, for example next to a game or a local language model, use `--batch 16 --rate 5e-5`.

## Use it on the laptop

1. Copy `models/eu1/plate_640_xdna_xint8.onnx` over `meta/webcam/plate_640_xdna_xint8.onnx` in the backend.
2. Run `bash scripts/test_xdna.sh` there. The attempt `plates` must report `0 convolutions on the CPU`, and the NPU and CPU must find the test plate with about the same confidence.
3. Try it with the real camera and "Show detections".

The confidence from which a plate counts is `XDNA1_PLATE_THRESHOLD` in `src/webcam/blur/detectors.rs`; `--threshold` of `train` and `compare` should be the same.

## Add your own pictures

Every line in `data/sets/train.jsonl` is one picture, with boxes as left, top, right, bottom in pixels:

```json
{"image": "/path/picture.jpg", "source": "own", "plates": [[410, 520, 590, 560]], "ignored": []}
```

The most useful ones are pictures of your own webcam in which something was wrongly taken for a plate, with `"plates": []`. `prepare` writes the file again, so keep a copy of your lines. The pictures are not part of this repository.

## Pictures and licenses

| Source | Used for | License |
| --- | --- | --- |
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | plates of all countries; faces, shirts, posters, books and keyboards as pictures without plates | boxes CC BY 4.0, pictures listed as CC BY 2.0 |
| [UC3M-LP](https://github.com/ramajoballester/UC3M-LP) ([Zenodo](https://zenodo.org/records/17152029)) | Spanish plates | CC BY 4.0 |
| [EU License Plates Images](https://zenodo.org/records/3967850) | photos of 53 plates, 51 of them German, put into other pictures; every fifth one is only used to measure | CC BY 4.0 |
| [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Automobiles_in_Germany) | only with `--german-cars`: cars in Germany | CC0, public domain or CC BY |
| drawn by `synthetic.py` | plates of Germany and other EU countries, also very large ones | - |
| [open-image-models](https://github.com/ankandrew/open-image-models) | the model the training starts from | MIT |

Name these sources when you publish a model.

## Development

```sh
uv run pytest
uv run ruff check .
```

| File | Content |
| --- | --- |
| `network.py` | reads the ONNX file into PyTorch and writes the weights back |
| `download.py` | pictures and the lists in `data/sets` |
| `dataset.py`, `synthetic.py` | training pictures: size, light, noise, drawn plates |
| `loss.py`, `train.py` | the training |
| `evaluate.py` | found plates and false hits |
| `export.py` | the files for the backend |
