# 奶蛙 (naiwa) picture models

Eight models for pictures of the meme character 奶蛙. The first finds 奶蛙 in a picture. Three build on it: one recommends similar pictures, one makes tags, one sorts pictures into collections with a title. The fifth removes watermarks and enlarges pictures for download. The sixth finds pictures for what a visitor types in the search bar. The seventh turns anything into 奶蛙. The eighth makes a 3D figure out of a picture.

| | 1. Detector | 2. Similar pictures (相似图片) | 3. Tags (标签) | 4. Collections (分类合集) | 5. Restore (去水印高清) | 6. Search (搜索) | 7. Transform (变身) | 8. 3D (立体) |
|---|---|---|---|---|---|---|---|---|
| **Question it answers** | Is 奶蛙 in this picture, and where? | Which other 奶蛙 pictures are like this one? | Which tags fit this picture? | Which titled collection does it belong to? | How do I get a clean, large copy to download? | Which picture fits what somebody typed? | What would this look like as 奶蛙? | How does this 奶蛙 look from the side and the back? |
| **Kind of model** | YOLO11m | DINOv2-small, plus the detector | SigLIP 2, plus the detector | SigLIP 2, plus the detector | U-Net, plus Real-ESRGAN trained further | SciBERT, taught Chinese | Stable Diffusion 2.1 trained further, plus the detector | Idol, not trained further, plus our own fitting to the photo and the detector |
| **File** | `model/naiwa.pt` | `model/similar.pt` | `model/tags.pt` | `model/collections.pt` | `model/restore.pt` (+ `detail.pt`, a [separate download](https://github.com/JunWeiLi233/naiwa-yolo-model/releases/tag/restore-detail-v1)) | `model/search.pt` | `model/transform.pt` (+ Stable Diffusion 2.1, not in the repository) | `model/splat/` (4.5 GB, not in the repository: one command downloads it) |
| **Use it to** | Accept or refuse uploads | Show "similar pictures" next to a picture | Fill in tags, brands and series for the website | Make 分类合集 such as 二创艺术 out of a folder | Offer a sharp download without watermark | Find pictures by a word, a feeling or a description | Turn a pig, a cat or a kettle into 奶蛙 | Let people turn 奶蛙 around in the browser |
| **On pictures it has not seen** | F1 0.965 for "does it contain 奶蛙?", 0.942 for finding each one | 2.9 of the first 5 suggestions right, judged by eye | 91% of the tags it gives are right; it finds about half of the tags that fit | F1 0.933 for putting a picture in a collection that fits | Readable watermarks: 50 of 99 pictures before, none after. Enlarging: 31.4 dB, against 29.1 for Real-ESRGAN | The first result fits 86% of the searches, one of the first 5 fits 97%. This was before the search became strict: now it shows only what really fits, and more often nothing ([numbers](docs/search.md#results)) | 9 of 12 results make sense by eye | Really solid figures, but 15 of 20 have a clear mistake on a side or the back, 3 are good from all sides, 2 failed |
| **Everything about it** | **[Guide 1: detector](docs/detector.md)** | **[Guide 2: similar pictures](docs/similar.md)** | **[Guide 3: tags](docs/tags.md)** | **[Guide 4: collections](docs/collections.md)** | **[Guide 5: restore](docs/restore.md)** | **[Guide 6: search](docs/search.md)** | **[Guide 7: transform](docs/transform.md)** | **[Guide 8: 3D](docs/splat.md)** |
| **[Light version](docs/student.md) for a weak computer** | `student_detect.py`, 10.3 MB | `student_look.py`, 31.3 MB for 2, 3 and 4 together, plus the detector. 104 MB more for the best tags and collections | `student_look.py` | `student_look.py` | `student_restore.py`, 7.8 MB | `student_search.py`, 4.8 MB | `student_transform.py`, 28.9 MB | `student_figure.py`, 27.5 MB, or 56.0 MB with `cut.onnx` and the detector, which it needs. 1.5 GB more for its slow, better way `--best` |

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

On a weak computer, use the [light versions](#student-models-light-versions-for-a-weak-computer). There is one for each of the eight models.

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

**8. 3D:** make a solid figure that people can turn around (Gaussian splatting). Needs a Mac with macOS 14, `pip install "transformers>=5" safetensors scipy`, and downloads 4.5 GB once.

```bash
python scripts/splat.py get                             # the download
python scripts/splat.py get editor                      # 6 GB more, for drawings and cut-off pictures
python scripts/splat.py naiwa.jpg out                   # about 7 minutes, then open out/index.html
```

More in [guide 8](docs/splat.md): showing it on a website, the options, what can go wrong and results.

## Student models: light versions for a weak computer

All eight models now have a light version, made for a computer with 8 GB of memory and a slow processor. Each one is a small network that learned from the large model, its teacher. They need no graphics card, no Mac and no PyTorch. Most of them have a few weak points. The largest are in collections, in transform on fur and feathers, and above all in 3D from the sides and behind. For 3D there is also a slow way, `--best`, that comes closer to its teacher.

| Teacher → student | Detector | Similar, tags, collections | Restore | Search | Transform | 3D |
|---|---|---|---|---|---|---|
| **Program** | `student_detect.py` | `student_look.py` | `student_restore.py` | `student_search.py` | `student_transform.py` | `student_figure.py` |
| **Size** | 40.5 → **10.3 MB** | 1.7 GB → **31.3 MB** and the detector, 104 MB more with the optional second network | 1.95 GB → **7.8 MB** | 60.0 → **4.8 MB** | 4.8 GB → **28.9 MB** | 4.5 GB → **27.5 MB**, 56 MB with the networks that it shares with others. 1.5 GB more for `--best` |
| **Time for each picture, two slow cores** | 0.73 → **0.15 to 0.17 s** | 14 s for all three → **2.5 to 3.0 s**, 3.3 s with the second network | 49 → **7.5 to 8.1 s** for 240 pixels made 1920 pixels large, without the detail step. The slowest size takes 10.7 to 12.3 s | 0.07 → **0.007 s** | 719 s for one result (it normally makes three) → **4.2 to 5.5 s** | About 7 minutes with a graphics chip → **11.1 to 14.4 s**, 2.3 to 2.9 s with `--quick`, about 42 minutes with `--best` |
| **Memory for normal pictures** | 532 → **100 MB** | 1,051 → **310 MB**, 450 with the second network | 5,640 → **309 MB**, up to 486 for larger pictures | 1,100 → **188 MB** | 10.5 GB → **577 MB** | not measured → **692 MB**, 431 with `--quick`, 1,758 with `--best` |
| **Quality on test pictures** | "Does it contain 奶蛙?" F1 0.965 → **0.973** | Similar: 2.8 → **2.7** of 5 right. Tags: 91.4% → **91.7%** right, collections: F1 0.933 → **0.889**, both with the second network. Without it 88.5% and 0.867. The newest version was tested in another way and is level with the teacher, see below | Watermarks: 29.7 → **30.1 dB**. Enlarging: 31.4 → **31.2 dB** | Right picture first: 65% → **68%** | Against the teacher: better on 14 of 28 new photos, worse on 9. Better on 19 of 56 older pictures, worse on 29 | Marks from 1 to 10: front 7.9 → **7.7**, side 7.3 → **3.8**, behind 6.7 → **4.0**. With `--best` 7.7, 6.0 and 4.8 |

```bash
pip install onnxruntime numpy pillow opencv-python      # all they need, instead of requirements.txt

python scripts/student_detect.py check path/to/pictures
python scripts/student_look.py show path/to/picture.jpg                # tags and collection
python scripts/student_look.py index accepted                          # then: find path/to/picture.jpg
python scripts/student_restore.py path/to/pictures downloads
python scripts/student_search.py index data/search_paragraphs.json data/search_shows.json
python scripts/student_search.py find 不想上班
python scripts/student_transform.py pig.jpg out
python scripts/student_figure.py naiwa.jpg out                         # then open out/index.html
python scripts/student_figure.py naiwa.jpg out --quick                 # for a very slow computer
python scripts/student_figure.py naiwa.jpg out --best                  # better sides and back, but many minutes. Needs more files, see below
```

In Python they are used like the large ones, for example `from student_detect import Checker`. They use up to 4 processor cores; set `NAIWA_THREADS=2` for fewer.

**What to know**

- **Where this was measured.** On two slow cores of an Apple M5, without its graphics chip. An Intel or AMD processor, Windows, Linux and a real 8 GB computer have not been tried. The 3D teacher was never measured without a graphics chip.
- **Time.** It is counted in a program that has already started. The start comes on top: up to 2.3 seconds for the students, and for the teachers up to 20 (search 20, collections 18, tags 15, transform 12). The longer time of each student is for a setting that saves memory. 3D depends most on the photo: as a command it took 10 to 19 s, and with `--quick` 4 to 7 s. The time and memory of `--best` come from one run, as a command. Restore is counted without drawing captions again, a step that only works on a Mac: with it a picture with a caption took 34 to 43 s instead of 10 s, and `--keep-text` leaves it out.
- **Memory.** It is what macOS gives for the whole program, for teacher and student alike. Look with the second network needed 493 MB as a command. Large photos need more: up to 733 MB for a phone photo of 4000 x 2633 pixels, and up to 909 MB for one of 24 megapixels. 3D needed up to 752 MB for other normal photos and up to 1,075 MB for a folder. All programs in one, without search, needed up to 1,146 MB. When restore looks for larger copies in your collection, it needs up to 773 MB and 15 to 22.1 s.
- **Equal, not better.** The small differences in F1 for "Does it contain 奶蛙?" and in removing watermarks are within chance.
- **Other numbers than in the table at the top.** There the similar pictures were judged by eye (2.9), here the theme tags decide (2.8). There 50 pictures had a readable watermark before and none after. Here the large model was counted once more together with the student: 51 before and 1 after.
- **Detector.** It is stricter: it overlooks 9 of 383 pictures with 奶蛙 instead of 2, and accepts 12 of 526 others instead of 26.
- **Similar pictures.** The test was used twice. The first student had 2.4 of 5.
- **Collections.** Our goal of 0.9 was not reached. The test was used three times (0.807, 0.867, 0.889), so the last number is a little flattering. It belongs to an older version, which asked the second network (`second.onnx`) only when the small one was not sure. Now it is asked about every picture. The test is used up, so we tested this version with 576 other pictures. Each one was judged by a teacher and a student that had never learned its tags or its collection: 535 collections are right with both, and both find 55.9% of the fitting tags. That is level, but it does not prove that the gap of the test is gone, because we also chose the rule with these pictures.
- **Tags.** It finds 50.1% of the fitting tags, the teacher 51.6%. Without the second network it is 46.2%. This test was used three times too: 87.4% right, then 86.3%, then the number above. These numbers also belong to the older version. Names of brands printed on pictures are not read, and it finds fewer names of artworks and characters: 4 of 7 instead of 6.
- **Restore.** Of 51 pictures with a readable real watermark, 3 are still readable afterwards, against 1 with the teacher. Busy backgrounds become a little softer. The enlarger practised on the same kinds of damage as in the test, and was tested twice: its first version reached 30.5 dB.
- **Search.** For a fair test, teacher and student were trained once more without the test pictures; the numbers are theirs. They count only the one picture a search was written for, so they are lower than the 86% above, which counts every picture that fits.
- **Transform.** One AI assistant compared the pictures without knowing which were the teacher's. This was not a test with a group of people, and the marks for 3D were not either. On new real photos the student is about level, on the older pictures it is still a little weaker. 12 of these 56 are clearly worse, 8 of them among the 36 drawn uploads. Our goal was at most 4 there. The teacher had only one try here. At work it makes three and keeps the best. Feathers, fur and hair become too smooth, fine patterns are kept only partly, and small prints sometimes stay pale. The hidden test was used up for the painter before this one.
- **3D.** Four AI assistants marked the figures of six new pictures without knowing which program had made them. The teacher had its normal setting, but not its editor. The student has no editor. `--quick` got 7.0, 3.3 and 3.3. After that the normal way was improved a little, and the new version was only looked at. From the side, arms and things melt together with the body. The sides and the back often have patches with hard edges. So the normal way is not always better than `--quick`: before this improvement, 15 of 74 pictures were clearly worse in one place. Photos taken from the side and several figures close together are still difficult. The hidden test was used up for `--quick`.
- **3D with `--best`.** It uses the networks of the large program in a smaller form. Only this way gives the figure real arms, legs and things on the hidden sides, but their colors are often wrong. Its 1.5 GB of files are not in the repository, and there is no download for them. You make them once on a computer with PyTorch and 16 GB of memory: see [the files for `--best`](docs/student.md#the-files-for---best).

Everything else, also how to train them again and their licenses: **[guide to the student models](docs/student.md)**.

## What is in the repository

| Folder | Contents |
|---|---|
| `docs/` | The eight guides, and the guide to the student models (`student.md`) |
| `model/` | The models (the eighth is downloaded), the detector's limits (`gallery.json`) and its full test output |
| `scripts/` | Detector: `gallery_check.py`, `train.py`, `evaluate.py`. Similar pictures: `similar.py`, `mark_similar.py`, `train_similar.py`. Tags: `tag.py`, `train_tags.py`. Collections: `collect.py`, `train_collections.py`. Restore: `restore.py`, `restore_data.py`, `restore_nets.py`, `restore_sd.py`, `restore_library.py`, `restore_text.py`, `read_text.swift`, `train_restore.py`. Search: `search.py`, `train_search.py`, `suggest.py`, `train_suggest.py`. Transform: `transform.py`, `transform_data.py`, `transform_nets.py`, `subject_mask.swift`, `train_transform.py`. 3D: `splat.py`, `splat_nets.py`, `splat_draw.py`, `splat_pick.py`, `splat_fit.py`, `splat_solid.py`, `splat_view.js`, `splat_view.html`. The rest build training pictures, or combine and score detector versions |
| `data/` | Source pictures (PDF), the theme tags for the second model, the tags and names for the third, the collection labels and titles for the fourth, and the paragraphs, lists, searches, words and pinyin for the sixth, and the labels of the training pictures for the seventh |
| `model/student/` | The light models. The scripts that run them begin with `student_`, those that train them with `train_student_`. These also belong to the training: `student_detect_pictures.py`, `student_figure_extras.py`, `student_export.py`, the three that begin with `student_eight`, and `student_figure_nets.py`, `student_restore_nets.py` and `student_transform_nets.py`. `student_figure.py` needs `student_figure_sides.py` for its normal way, and the files that begin with `student_figure_best` for `--best`. One of these, `student_figure_best_make.py`, needs PyTorch: it makes the networks for `--best`, which are not in the repository |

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
- **The 3D model.** It is not in the repository. `scripts/splat_nets.py` follows [Idol](https://github.com/speridlabs/idol-sdk) (Apache-2.0) and [TripoSplat](https://github.com/VAST-AI-Research/TripoSplat) (MIT). The editor is FLUX.2 klein 4B (Apache-2.0) with mflux (MIT). The download also contains DINOv3 by Meta, which has its own license and forbids some uses: see [`model/splat_LICENSE.txt`](model/splat_LICENSE.txt).
- **The student models.** Each keeps the conditions of its teacher and of the networks that it began as.
  - `detect.onnx` began as Ultralytics YOLO11s: AGPL-3.0, like the detector. `student_look.py` and `student_figure.py` need this file too.
  - `look.onnx`, `second.onnx` and `search.onnx`: Apache-2.0.
  - `restore_erase.onnx`: MIT, like this project. The two `restore_grow` files learned from `restore.pt` and `detail.pt`, so the conditions of both apply: BSD 3-Clause for Real-ESRGAN, the forbidden uses of Stable Diffusion 2.1, and Apache-2.0 for OSEDiff. See [`model/restore_LICENSE.txt`](model/restore_LICENSE.txt) and [`model/detail_LICENSE.txt`](model/detail_LICENSE.txt).
  - `cut.onnx` contains layers of YOLO11s (AGPL-3.0) and of DINOv2-small (Apache-2.0).
  - `paint.onnx` contains layers of YOLO11s (AGPL-3.0) and learned from `transform.pt`, so the forbidden uses of Stable Diffusion 2.1 apply too: see [`model/transform_LICENSE.txt`](model/transform_LICENSE.txt). It is not clear to us how to follow both licenses at once. Ask somebody who knows the law before you use it in a product.
  - `figure.onnx` began as DINOv2-small (Apache-2.0) and learned from figures of the 3D model, which contains DINOv3: read that license too. Its full text is in [`model/student/best_LICENSE.txt`](model/student/best_LICENSE.txt).
  - The files for `--best` of the 3D student are not in the repository. They are the networks of the 3D model in a smaller form: Apache-2.0, and for `dino_48_768.onnx` the DINOv3 license. See [`model/student/best_LICENSE.txt`](model/student/best_LICENSE.txt).
  - More in the [guide to the student models](docs/student.md#licenses).
- **The pictures and characters.** 奶蛙, 奶龙 and the pictures in `data/`, `docs_assets/` and `model/splat_body.png` belong to their owners.
