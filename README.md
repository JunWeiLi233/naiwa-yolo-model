# 奶蛙 (naiwa) picture models

Two models for pictures of the meme character 奶蛙. The first finds 奶蛙 in a picture. The second builds on it and recommends similar pictures.

| | 1. Detector | 2. Similar pictures (相似图片) |
|---|---|---|
| **Question it answers** | Is 奶蛙 in this picture, and where? | Which other 奶蛙 pictures are like this one? |
| **Kind of model** | YOLO11m | DINOv2-small, plus the detector |
| **File** | `model/naiwa.pt` | `model/similar.pt` |
| **Use it to** | Accept or refuse uploads | Show "similar pictures" next to a picture |
| **On pictures it has not seen** | F1 0.965 for "does it contain 奶蛙?", 0.942 for finding each one | 2.9 of the first 5 suggestions right, judged by eye |
| **Everything about it** | **[Guide 1: detector](docs/detector.md)** | **[Guide 2: similar pictures](docs/similar.md)** |

You can use the detector alone. For a picture gallery, use both:

```text
upload  →  1. detector  →  accepted pictures  →  2. similar pictures  →  "相似图片" list
                 ↓
          not sure: a person decides
```

## Install

You need Python 3.12 or newer. It runs on a Mac, on an NVIDIA GPU, or more slowly on a plain CPU.

```bash
git clone https://github.com/JunWeiLi233/naiwa-yolo-model.git
cd naiwa-yolo-model
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead of the `source` line.

## Try it

**1. Detector:** check a folder of pictures. Each one gets `yes`, `no` or `unsure`.

```bash
python scripts/gallery_check.py check path/to/pictures
python scripts/gallery_check.py review                  # decide the unsure ones at http://localhost:8765
python scripts/gallery_check.py export accepted         # copy the accepted ones to a folder
```

More in [guide 1](docs/detector.md): the limits, Python use, results and training.

**2. Similar pictures:** use the accepted folder, or any folder of 奶蛙 pictures.

```bash
python scripts/similar.py index accepted
python scripts/similar.py find path/to/picture.jpg      # the 8 most similar pictures, best first
```

More in [guide 2](docs/similar.md): lists for a website, Python use, results and training.

## What is in the repository

| Folder | Contents |
|---|---|
| `docs/` | The two guides |
| `model/` | Both models, the detector's limits (`gallery.json`) and its full test output |
| `scripts/` | Detector: `gallery_check.py`, `train.py`, `evaluate.py`. Similar pictures: `similar.py`, `mark_similar.py`, `train_similar.py`. The rest build training pictures, or combine and score detector versions |
| `data/` | Source pictures (PDF) and the theme tags for the second model |

The training pictures are not included.

## Contributing and license

Contributions are welcome under the [MIT License](LICENSE):

1. Fork the repository and make a branch.
2. Keep each pull request to one change. If it changes the model, include the `evaluate.py` output from before and after.
3. Only add pictures you have the right to share.
4. By opening a pull request, you agree that your contribution is released under the MIT License.

**What MIT does not cover**

- **The model weights.** `model/naiwa.pt` is fine-tuned from [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), and the scripts use the Ultralytics library. Both are under AGPL-3.0, which has its own conditions, including for use on a website. Read the [Ultralytics license terms](https://www.ultralytics.com/license) before using the model in a product.
- **The similar-picture model.** `model/similar.pt` contains DINOv2-small, which is under Apache-2.0, and it needs the detector above to run.
- **The pictures and characters.** 奶蛙, 奶龙 and the pictures in `data/` belong to their owners.
