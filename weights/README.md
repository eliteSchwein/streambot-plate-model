# Published models

## eu2 (29-12-2026)

European license plates, 640 x 640 pixels. It only finds plates, it does not read them.

| File | For |
| --- | --- |
| `eu2/plate_640_xdna_xint8.onnx` | AMD XDNA1 NPU, 8 bits. Ends before the box calculation, see `flatten` and `decode` in `plate_model/network.py` |
| `eu2/plate_640.onnx` | the complete model with 32 bits, same inputs and outputs as the base model |

Measured with 3395 pictures that were not used for the training, both as 8-bit models on the CPU:

| | Base model, limit 0.50 | eu2, limit 0.55 | eu2, limit 0.50 |
| --- | --- | --- | --- |
| False hits per picture without a plate | 0.031 | **0.008** | 0.025 |
| the same, dark and noisy | 0.024 | **0.015** | 0.043 |
| Plates found | 86.9 % | 83.2 % | **88.5 %** |
| the same, dark and noisy | 78.7 % | 79.8 % | **86.2 %** |
| Plates narrower than 30 px | 55 % | 41 % | **57 %** |
| Plates of 30 px and wider, by width | 97-98 % | 98-100 % | 99-100 % |
| German plates put into other pictures | 44.0 % | 93.9 % | **95.3 %** |
| Average precision, normal / dark | **0.888** / 0.824 | 0.870 / 0.852 | the same |

What to know:

- With 0.55, which Streambot uses, plates that are far away are missed more often than with the base model.
- The plates of the German test are put into the pictures in the same way as in the training, so its result is too good. On 61 real pictures of cars in Germany, the first training `eu1` marked as many spots as the base model.
- The first training was measured with the same test pictures, and the limit was chosen with them.
- Not yet tested with a real NPU or webcam.

### Sources

- Base model: `yolo-v9-t-640-license-plates-end2end` of [open-image-models](https://github.com/ankandrew/open-image-models), MIT, see `LICENSE-open-image-models`
- [Open Images V7](https://storage.googleapis.com/openimages/web/index.html): boxes by Google LLC, CC BY 4.0; pictures listed as CC BY 2.0
- [UC3M-LP](https://zenodo.org/records/17152029), CC BY 4.0
- [EU License Plates Images](https://zenodo.org/records/3967850), CC BY 4.0

The pictures were cut, scaled, darkened and mixed for the training. They are not part of this repository.
