# 奶蛙 (naiwa) detector

A YOLO model that finds the meme character 奶蛙 in pictures. It tells 奶蛙 apart from 奶龙, animals and other lookalikes, and it says "not sure" when a person should decide.

- [Start the model](#start-the-model)
- [Train it](#train-it)
- [Results](#results)
- [Contributing and license](#contributing-and-license)

## Start the model

You need Python 3.12 or newer. It runs on a Mac, on an NVIDIA GPU, or more slowly on a plain CPU.

```bash
git clone https://github.com/JunWeiLi233/naiwa-yolo-model.git
cd naiwa-yolo-model
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead of the `source` line.

### 1. Check pictures

Give it pictures, a folder, or both:

```bash
python scripts/gallery_check.py check path/to/pictures
```

Each picture gets one of three answers:

| Answer | Model confidence | What happens |
|---|---|---|
| `yes` | 75% or more | Accepted as 奶蛙 |
| `unsure` | 8% to 75%, or the file cannot be opened | Waits for a person |
| `no` | Below 8% | Refused |

The two limits are in [`model/gallery.json`](model/gallery.json). A wider range sends more pictures to a person and lets fewer mistakes through.

### 2. Review the unsure pictures

```bash
python scripts/gallery_check.py review
```

Open http://localhost:8765 and press **Y** (奶蛙), **N** (not 奶蛙), **S** (later) or **Z** (undo). The other tabs let you correct answers the model gave by itself. A person's answer always wins, even if the same picture is checked again.

### 3. Export the accepted pictures

```bash
python scripts/gallery_check.py export accepted
```

Run it again after corrections: pictures that are no longer accepted are removed from the folder.

### Use it from Python

Run this from the `scripts` folder, or add that folder to your Python path:

```python
from gallery_check import Checker

checker = Checker()                          # load once, then reuse
result = checker.check_and_save("upload.jpg")
print(result["answer"], result["score"])     # "yes", "no" or "unsure"
```

`check_and_save` puts the picture on the review list. `checker.check(path)` only answers and saves nothing.

For the boxes alone, the model file works with plain Ultralytics:

```python
from ultralytics import YOLO

YOLO("model/naiwa.pt").predict("upload.jpg", conf=0.58, save=True)
```

iPhone HEIC photos cannot be opened yet and always become `unsure`. Convert them to JPG first.

## Train it

The training pictures are not in this repository, so you need your own labelled pictures.

### 1. Arrange your pictures

```text
my_dataset/
  data.yaml
  images/train/  images/val/  images/test/     .jpg files
  labels/train/  labels/val/  labels/test/     one .txt file per picture, same name
```

Each line of a label file is one 奶蛙: `0 x_center y_center width height`, as fractions of the picture size from 0 to 1. A picture without 奶蛙 needs an **empty** `.txt` file.

`data.yaml`:

```yaml
train: images/train
val: images/val
test: images/test
names:
  0: naiwa
```

What counts as 奶蛙 in this model:

- **Yes:** the tapering, seal-like head with ringed eyes, cream belly and dark hands and feet, in any colour or costume. Also the round-headed all-yellow figure, and the brown-haired girl with a 奶蛙 body.
- **No:** 奶龙, the black-and-white cow character, real animals, other cartoons.

Use plenty of "no" pictures, above all 奶龙 and yellow animals. Keep near-identical pictures in the same split, or the score will look better than it is.

### 2. Train

Continue from this model (recommended):

```bash
python scripts/train.py my_dataset my_run model=model/naiwa.pt epochs=12 batch=8 optimizer=AdamW lr0=0.0002 close_mosaic=4
```

Or start from the general YOLO11 model, which downloads by itself:

```bash
python scripts/train.py my_dataset my_run model=yolo11m.pt epochs=25 batch=8
```

Any Ultralytics setting can be added as `key=value`. If memory runs out, use a smaller `batch`. The new model is saved as `runs/my_run/weights/best.pt`.

### 3. Measure it

Choose the confidence on `val`, then score `test` once with that value:

```bash
python scripts/evaluate.py runs/my_run/weights/best.pt my_dataset val
python scripts/evaluate.py runs/my_run/weights/best.pt my_dataset test --conf 0.58
```

Replace `0.58` with the `conf=` value the first command prints.

### 4. Use your new model

Put its path in `weights` in `model/gallery.json`, relative to the repository folder. Then choose `low` and `high` again, because every model has its own confidence scale.

### How the released model was made

It is a YOLO11m, trained in several rounds on real pictures plus generated scenes: crowds, overlaps, 奶蛙 next to 奶龙, and upload-like screenshots, crops and heavy compression. The weights of the last three finished rounds were averaged (`scripts/average_weights.py`) and the batch-norm statistics recomputed (`scripts/recalibrate.py`). The other scripts built those datasets, and each explains itself in its first lines. Some also need `pip install transformers`.

## Results

Scored once on pictures the model never trained on. A box counts as correct when it overlaps the true box by at least half (IoU 0.5).

**Finding each 奶蛙** (confidence 0.58)

| Test set | Pictures | Precision | Recall | F1 |
|---|---|---|---|---|
| Normal pictures | 520 | 0.938 | 0.946 | **0.942** |
| Hard scenes: crowds, overlaps, rotated, mixed with 奶龙 | 320 | 0.997 | 0.992 | **0.995** |
| Animals, with and without 奶蛙 | 158 | 0.895 | 1.000 | **0.944** |

In the hard scenes, 0 of 425 奶龙 were called 奶蛙. These scenes are generated the same way as part of the training pictures, so expect real pictures to score closer to the normal set.

**Does the picture contain 奶蛙?** (909 pictures: normal, upload-like and animal photos; 383 contain 奶蛙)

| | Sent to a person | Wrongly accepted | Wrongly refused | F1 |
|---|---|---|---|---|
| Model alone, one limit at 0.50 | 0 | 26 | 2 | **0.965** |
| With the "not sure" step | 96 (10.6%) | 7 | 1 | **0.989** on the pictures it answered itself |

The remaining wrong accepts are confident mistakes, such as a pug, a duckling, a canary and a rubber duck. Look through the accepted pictures before publishing them. The full output is in [`model/test_results.txt`](model/test_results.txt).

## Contributing and license

Contributions are welcome under the [MIT License](LICENSE):

1. Fork the repository and make a branch.
2. Keep each pull request to one change. If it changes the model, include the `evaluate.py` output from before and after.
3. Only add pictures you have the right to share.
4. By opening a pull request, you agree that your contribution is released under the MIT License.

**What MIT does not cover**

- **The model weights.** `model/naiwa.pt` is fine-tuned from [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), and the scripts use the Ultralytics library. Both are under AGPL-3.0, which has its own conditions, including for use on a website. Read the [Ultralytics license terms](https://www.ultralytics.com/license) before using the model in a product.
- **The pictures and characters.** 奶蛙, 奶龙 and the pictures in `data/` belong to their owners.
