# Guide 2: recommend similar pictures (相似图片)

[Front page](../README.md) · [Guide 1: detector](detector.md) · **Guide 2: similar pictures** · [Guide 3: tags](tags.md) · [Guide 4: collections](collections.md) · [Guide 5: restore](restore.md) · [Guide 6: search](search.md) · [Guide 7: transform](transform.md) · [Guide 8: 3D](splat.md)

`model/similar.pt` finds the pictures most like a given one: same pose, expression, outfit, props or scene. Every picture shows 奶蛙, so being 奶蛙 does not count as similar. It uses the detector to find 奶蛙 in the picture first, so it needs both model files. Both are in this repository.

[Use it](#use-it) · [Use it from Python](#use-it-from-python) · [Good to know](#good-to-know) · [Mark which suggestions are right](#mark-which-suggestions-are-right) · [Results](#results) · [Train your own](#train-your-own) · [How the model works](#how-the-model-works)

Install the project first, as shown on the [front page](../README.md#install).

## Use it

You need a folder of 奶蛙 pictures, such as the one from [step 3 of guide 1](detector.md#3-export-the-accepted-pictures).

```bash
python scripts/similar.py index accepted                # the folder from the export step, or any folder
python scripts/similar.py find path/to/picture.jpg      # the 8 most similar pictures
python scripts/similar.py export similar.json           # the same for every picture in the index
```

Run `index` again whenever the folder changes: only new pictures are computed, and removed ones leave the index. `similar.json` maps each picture to its list, best first, so a website can show it without running the model:

```json
{"laugh.jpg": [{"name": "laugh_with_hat.jpg", "score": 0.61}]}
```

## Use it from Python

Run this from the `scripts` folder, or add that folder to your Python path:

```python
from similar import Similar

s = Similar()                                # load once, then reuse
s.add("upload.jpg")                          # after the picture is accepted
s.recommend("upload.jpg", n=8)               # [{"name": ..., "score": ...}, ...]
s.remove("upload.jpg")
```

## Good to know

- **Order:** the most similar picture comes first. The score only orders the results; it is not a percentage.
- **Copies:** copies of the picture itself (re-uploads, screenshots, crops) are left out of its list, but heavily changed copies can still appear.
- **Other pictures:** the model does not check for 奶蛙, so index only accepted pictures.
- **New model file:** an index works only with the model that made it. After replacing `model/similar.pt` or `model/naiwa.pt`, run `index` again.

## Mark which suggestions are right

```bash
python scripts/mark_similar.py accepted                 # the folder you indexed; then open http://localhost:8766
python scripts/mark_similar.py accepted --score         # prints the result so far
```

Each screen shows one picture and its 8 suggestions. Click the wrong ones, or press their numbers, then press Enter: the rest count as right. The top of the page shows how many of the first 5 were right. Answers are kept in `review/similar_marks.db`, and you can stop and go on later. They measure the model; training does not use them yet.

## Results

How many of the first 5 suggestions are right, when searching all 1,022 奶蛙 pictures of our collection? "Right" means sharing a good part of the theme tags.

| | By theme tags, 135 test pictures | All 5 right |
|---|---|---|
| DINOv2 as downloaded | 1.6 of 5 | 7% |
| First version | 2.4 of 5 | 21% |
| **This version, without the test pictures in training** | **2.7 of 5** | **30%** |

The tags are strict, so 48 of the test pictures were also judged by eye, without knowing which model gave which result:

| | Judged by eye | All 5 right |
|---|---|---|
| First version | 2.6 of 5 | 29% |
| This version, on pictures it has not seen | 2.9 of 5 | 40% |
| The published model, on pictures it learned from | 3.7 of 5 | 50% |

The published `model/similar.pt` learned from all pictures, test pictures included, so the last line is not a held-out score. Expect it for pictures already in the collection, and the line above it for new uploads. One judge gave the tags and the verdicts. Rare themes do worst, because the collection has few or no good matches for them.

The larger DINOv2-base (`--size base`) was tried too. On 39 other test pictures it got 3.4 of 5 right against 3.3 for this size, which is within chance, and its file is four times as large, so the small one was kept.

## Train your own

### 1. Prepare the data

- **Pictures:** `.jpg` files in `my_dataset/images/train/`, `val/` and `test/`, as in [guide 1](detector.md#1-arrange-your-pictures).
- **`my_dataset/meta.json`:** the split of each picture, a group shared by pictures that are nearly the same, and a kind that starts with `naiwa` when the picture shows 奶蛙:

  ```json
  {"a.jpg": {"split": "train", "group": 1, "kind": "naiwa"}}
  ```

- **`my_tags.json`:** theme tags for one picture of each group, such as `{"a.jpg": ["laugh", "suit"]}`. Ours are in [`data/similar_tags.json`](../data/similar_tags.json).

### 2. Train

```bash
pip install transformers
python scripts/train_similar.py my_dataset my_tags.json test.pt                      # learns from train, prints scores for val and test
python scripts/train_similar.py my_dataset my_tags.json model/similar.pt --learn all  # the one to publish
```

Run `similar.py index` again after training. The first lines of the script explain its other options.

## How the model works

The model is [DINOv2-small](https://github.com/facebookresearch/dinov2) with its last four layers doubled: one copy unchanged, one tuned on the theme tags. It looks at the whole picture and at the part the detector finds.
