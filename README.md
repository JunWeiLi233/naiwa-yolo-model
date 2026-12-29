# 奶蛙 (naiwa) picture models

Seven models for pictures of the meme character 奶蛙. The first finds 奶蛙 in a picture. Three build on it: one recommends similar pictures, one makes tags, one sorts pictures into collections with a title. The fifth removes watermarks and enlarges pictures for download. The sixth finds pictures for what a visitor types in the search bar. The seventh turns anything into 奶蛙.

| | 1. Detector | 2. Similar pictures (相似图片) | 3. Tags (标签) | 4. Collections (分类合集) | 5. Restore (去水印高清) | 6. Search (搜索) | 7. Transform (变身) |
|---|---|---|---|---|---|---|---|
| **Question it answers** | Is 奶蛙 in this picture, and where? | Which other 奶蛙 pictures are like this one? | Which tags fit this picture? | Which titled collection does it belong to? | How do I get a clean, large copy to download? | Which picture fits what somebody typed? | What would this look like as 奶蛙? |
| **Kind of model** | YOLO11m | DINOv2-small, plus the detector | SigLIP 2, plus the detector | SigLIP 2, plus the detector | U-Net, plus Real-ESRGAN trained further | SciBERT, taught Chinese | Stable Diffusion 2.1 trained further, plus the detector |
| **File** | `model/naiwa.pt` | `model/similar.pt` | `model/tags.pt` | `model/collections.pt` | `model/restore.pt` (+ `detail.pt`, a [separate download](https://github.com/JunWeiLi233/naiwa-yolo-model/releases/tag/restore-detail-v1)) | `model/search.pt` | `model/transform.pt` (+ Stable Diffusion 2.1, not in the repository) |
| **Use it to** | Accept or refuse uploads | Show "similar pictures" next to a picture | Fill in tags, brands and series for the website | Make 分类合集 such as 二创艺术 out of a folder | Offer a sharp download without watermark | Find pictures by a word, a feeling or a description | Turn a pig, a cat or a kettle into 奶蛙 |
| **On pictures it has not seen** | F1 0.965 for "does it contain 奶蛙?", 0.942 for finding each one | 2.9 of the first 5 suggestions right, judged by eye | 91% of the tags it gives are right; it finds about half of the tags that fit | F1 0.933 for putting a picture in a collection that fits | Readable watermarks: 50 of 99 pictures before, none after. Enlarging: 31.4 dB, against 29.1 for Real-ESRGAN | The first result fits 86% of the searches, one of the first 5 fits 97% | 9 of 12 results make sense by eye |
| **Everything about it** | **[Guide 1: detector](docs/detector.md)** | **[Guide 2: similar pictures](docs/similar.md)** | **[Guide 3: tags](docs/tags.md)** | **[Guide 4: collections](docs/collections.md)** | **[Guide 5: restore](docs/restore.md)** | **[Guide 6: search](docs/search.md)** | **[Guide 7: transform](docs/transform.md)** |

You can use the detector alone. For a picture gallery, use the first six:

```text
upload  →  1. detector  →  accepted pictures  →  2. similar pictures  →  "相似图片" list
                                             →  3. tags              →  #艺术 #大笑 ...
                                             →  4. collections       →  二创艺术, 7 项
                                             →  5. restore           →  clean, large download
                                             →  6. search            →  "不想上班" finds the right pictures
                 ↓
          not sure: a person decides
```

On a weak computer, use the [light versions](#student-models-light-versions-for-a-weak-computer) of the detector, restore and search.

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

**3. Tags:** needs `pip install transformers`, and downloads 1.5 GB the first time.

```bash
python scripts/tag.py show path/to/picture.jpg
python scripts/tag.py manifest accepted manifest.json   # tags for a folder, ready for the website's importer
```

More in [guide 3](docs/tags.md): the tags, names of brands and people, results and training.

**4. Collections:** needs the same `pip install transformers` and download as the tags.

```bash
python scripts/collect.py sort accepted collections.json --page collections.html   # titled collections, and a page that shows them
```

More in [guide 4](docs/collections.md): the titles, sending them to the website, results and training.

**5. Restore:** remove the watermark and enlarge up to 2048 pixels. Show it your collection once, and it takes real detail from larger copies of the same picture. For the most natural look, get the detail file first (1.9 GB, once).

```bash
python scripts/restore.py get-detail                    # optional: the detail file
python scripts/restore_library.py index accepted        # optional: look for larger copies here
python scripts/restore.py accepted downloads            # clean, large copies of a folder, or of one picture
```

More in [guide 5](docs/restore.md): what it can get wrong, Python use, results and training.

**6. Search:** needs `pip install transformers`. Every picture needs a [paragraph and a list of what it shows](docs/search.md#new-pictures-need-a-paragraph-and-a-list).

```bash
python scripts/search.py index data/search_paragraphs.json data/search_shows.json
python scripts/search.py find 不想上班                   # up to 8 pictures that fit, each with its paragraph
```

It also predicts what somebody is typing, as Google does: 好, `haol` and `hl` all suggest 好累.

More in [guide 6](docs/search.md): the search page, use on a website, results and training.

**7. Transform:** turn a pig, or anything else, into 奶蛙. Needs a Mac with macOS 14, `pip install transformers safetensors`, and [Stable Diffusion 2.1 base](docs/transform.md#get-ready) (2.6 GB).

```bash
python scripts/transform.py pig.jpg out                 # the pig keeps its form and becomes a 奶蛙 pig
```

More in [guide 7](docs/transform.md): the options, what can go wrong, results and training.

## Student models: light versions for a weak computer

Three of the models now have a light version, made for a computer with 8 GB of memory and a slow processor. Each one is a small network that learned from the large model, its teacher. They need no graphics card and no PyTorch. Together they are 23 MB instead of 152 MB, 6 to 10 times as fast, and need 4 to 12 times less memory. The quality is the same or nearly the same.

| Teacher → student | Detector | Restore | Search |
|---|---|---|---|
| **Files in `model/student/`** | `detect.onnx`, `detect.json` | `restore_erase.onnx`, `restore_grow4.onnx`, `restore_grow2.onnx` | `search.onnx` |
| **Size** | 40.5 → **10.3 MB** | 51.4 → **7.8 MB** | 60.0 → **4.8 MB** |
| **Time on two slow cores** | 0.8 → **0.12 s** a picture | 49 → **7.6 s** for a 240-pixel picture made 1920 pixels large | 0.06 → **0.006 s** a search, and it starts in 1 s instead of 20 |
| **Memory at most** | 600 → **135 MB** | 6,000 → **510 MB** | 1,100 → **240 MB** |
| **Quality on test pictures** | "Does it contain 奶蛙?" F1 0.965 → **0.973**. Finding each one: 0.942 → **0.940** | Removing watermarks: 29.7 → **30.1 dB**. Enlarging: 31.4 → **31.2 dB** (Real-ESRGAN: 29.1) | The right picture comes first: 65% → **68%**. It is in the first 5: 88% → **88%** |

```bash
pip install onnxruntime numpy pillow opencv-python      # all they need, instead of requirements.txt

python scripts/student_detect.py check path/to/pictures
python scripts/student_restore.py path/to/pictures downloads
python scripts/student_search.py index data/search_paragraphs.json data/search_shows.json
python scripts/student_search.py find 不想上班
```

In Python they are used like the large ones, for example `from student_detect import Checker`. They use up to 4 processor cores; set `NAIWA_THREADS=2` for fewer.

**What to know**

- **Where this was measured.** Time and memory: teacher and student on the same pictures, on two slow cores of an Apple M5, without its graphics chip. They stand in for a weak computer. An Intel or AMD processor and a real 8 GB computer have not been tried yet.
- **Detector.** It is stricter than its teacher. It overlooks 9 of 383 pictures with 奶蛙 instead of 2, and accepts 12 of 526 others instead of 26.
- **Restore.** Of 51 pictures with a readable real watermark, 3 are still readable afterwards, against 1 with the teacher. Busy backgrounds and thin lines become a little softer. The enlarger practised on the same kinds of damage as in the test, and was tested twice: its first version reached 30.5 dB. Larger pictures took 6 to 12 s and up to 0.6 GB. It cannot take detail from larger copies of a picture yet, and there is no `detail.pt` step.
- **Search.** For a fair test, teacher and student were trained once more without the test pictures; the numbers are theirs. They count only the one picture a search was written for, so they are lower than the 86% above, which counts every picture that fits.

The students of the other models are still in training. `scripts/train_student_detect.py`, `train_student_restore.py` and `train_student_search.py` train these three again; the first lines of each file explain how.

## What is in the repository

| Folder | Contents |
|---|---|
| `docs/` | The seven guides |
| `model/` | The seven models, the detector's limits (`gallery.json`) and its full test output |
| `scripts/` | Detector: `gallery_check.py`, `train.py`, `evaluate.py`. Similar pictures: `similar.py`, `mark_similar.py`, `train_similar.py`. Tags: `tag.py`, `train_tags.py`. Collections: `collect.py`, `train_collections.py`. Restore: `restore.py`, `restore_data.py`, `restore_nets.py`, `restore_sd.py`, `restore_library.py`, `restore_text.py`, `read_text.swift`, `train_restore.py`. Search: `search.py`, `train_search.py`, `suggest.py`, `train_suggest.py`. Transform: `transform.py`, `transform_data.py`, `transform_nets.py`, `subject_mask.swift`, `train_transform.py`. The rest build training pictures, or combine and score detector versions |
| `data/` | Source pictures (PDF), the theme tags for the second model, the tags and names for the third, the collection labels and titles for the fourth, and the paragraphs, lists, searches, words and pinyin for the sixth, and the labels of the training pictures for the seventh |
| `model/student/` | The light models. The scripts that run them begin with `student_`, those that train them with `train_student_` |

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
- **The tag and collection models.** `model/tags.pt` and `model/collections.pt` contain tuned parts of SigLIP 2, which is under Apache-2.0, and they need the detector above to run.
- **The restore model.** Its enlarging part is fine-tuned from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) x4plus, which is under the BSD 3-Clause license: see [`model/restore_LICENSE.txt`](model/restore_LICENSE.txt). The optional `model/detail.pt` is made from Stable Diffusion 2.1 (CreativeML OpenRAIL++-M, which forbids some uses) and OSEDiff (Apache-2.0): see [`model/detail_LICENSE.txt`](model/detail_LICENSE.txt).
- **The search model.** `model/search.pt` is made from [SciBERT](https://github.com/allenai/scibert), which is under Apache-2.0, and learned Chinese from SigLIP 2, also under Apache-2.0.
- **The transform model.** `model/transform.pt` is made from Stable Diffusion 2.1 (CreativeML OpenRAIL++-M, which forbids some uses) and needs it to run: see [`model/transform_LICENSE.txt`](model/transform_LICENSE.txt).
- **The student models.** Each keeps the conditions of its teacher. `detect.onnx` began as Ultralytics YOLO11s: AGPL-3.0, like the detector. The two `restore_grow` files learned from `restore.pt` and `detail.pt`, so the conditions of both apply, also the forbidden uses of Stable Diffusion 2.1: see [`model/restore_LICENSE.txt`](model/restore_LICENSE.txt) and [`model/detail_LICENSE.txt`](model/detail_LICENSE.txt). `search.onnx` learned from `search.pt`: Apache-2.0.
- **The pictures and characters.** 奶蛙, 奶龙 and the pictures in `data/` belong to their owners.
