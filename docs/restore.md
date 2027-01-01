# Guide 5: clean and enlarge pictures for download (去水印与高清放大)

[Front page](../README.md) · [Guide 1: detector](detector.md) · [Guide 2: similar pictures](similar.md) · [Guide 3: tags](tags.md) · [Guide 4: collections](collections.md) · **Guide 5: restore** · [Guide 6: search](search.md) · [Guide 7: transform](transform.md) · [Guide 8: 3D](splat.md)

`model/restore.pt` removes the watermark from a 奶蛙 picture and makes the picture larger and sharp, up to 2048 pixels. Captions that belong to the meme, such as 切换战斗模式😡, stay, and blurry ones are drawn again with clean letters.

**For the best results, [show it your collection first](#use-real-detail-from-your-collection).** 奶蛙 memes reuse the same pictures. When your collection has a larger copy, the real fingers, eyes and folds are taken from it instead of being invented.

A second file, `model/detail.pt`, makes the result look like a soft 3D picture instead of an over-sharpened one. It is 1.9 GB, too large for the repository itself, so it is a [separate download](https://github.com/JunWeiLi233/naiwa-yolo-model/releases/tag/restore-detail-v1). Get it once:

```bash
python scripts/restore.py get-detail
```

Without it the script still works, says so, and leaves that step out. Its license forbids some uses: see [`model/detail_LICENSE.txt`](../model/detail_LICENSE.txt). You can also [make it yourself](#the-detail-model).

[Use it](#use-it) · [Use it from Python](#use-it-from-python) · [Good to know](#good-to-know) · [Results](#results) · [Train your own](#train-your-own) · [How the model works](#how-the-model-works)

Install the project first, as shown on the [front page](../README.md#install).

## Use it

```bash
python scripts/restore.py path/to/picture.jpg restored
```

```text
picture.jpg -> restored/picture.jpg (1012 x 1004)
```

Give it a folder instead of a picture to restore everything in it. The second name is the folder for the results. It must be another folder, so your originals are never overwritten.

| Option | What it does |
|---|---|
| `--size 2048` | Longest side of the result. Pictures are enlarged up to 8 times (4 without `detail.pt`), and never beyond this size |
| `--erase-only` | Remove the watermark and keep the size |
| `--detail 0.5` | Strength of the detail step, from 0 (off) to 1. Without this option it is 0.75 for small pictures and falls to 0.4 for large ones |
| `--keep-text` | Do not draw captions again |
| `--marks` | Also save `picture_marks.png`, which shows in red everything that was treated as watermark |

Results are JPEG, or PNG when the picture was a PNG or GIF or has a see-through background. Only the first frame of an animated GIF is used.

## Use real detail from your collection

```bash
python scripts/restore_library.py index path/to/your/pictures
```

This looks at every picture once and remembers it in `review/restore_library.npz`. Run it again after adding pictures; only new ones are looked at. `restore.py` then uses it by itself and says so:

```text
example.png -> restored/example.png (2024 x 2008), 77% real detail from local_0153.jpg
```

- It needs the detector and the similar-picture model, which are in the repository.
- It finds the same picture when it is mirrored, cropped, recolored or has a caption added, and uses it only where both show the same thing. Captions and banners stay those of the meme.
- An original must be at least 1.4 times larger. GIFs and speckled copies are not used.
- A slight color tint of the small copy is undone when the original covers most of the picture. A picture recolored on purpose, such as a green 奶蛙, keeps its color.

## Use it from Python

Run this from the `scripts` folder, or add that folder to your Python path:

```python
from restore import Restore

r = Restore()                                  # load once, then reuse
r("upload.jpg").save("download.png")           # clean and enlarged
r("upload.jpg", size=1600)                     # another longest side
r.used                                         # (the original that gave real detail or None, the part of the picture it covers)
r("upload.jpg", detail=0)                      # without the detail step, much faster
r("upload.jpg", enlarge=False, marks=True)     # clean at the same size, plus the picture with the watermark in red
```

On an Apple M5 a picture takes about 15 to 65 seconds, most of it for the detail step and for looking for a larger copy. Without that step, it is 1 to 12 seconds, depending on the size. For a website, make the large copies ahead of time, not when a visitor clicks download.

## Good to know

- **Keep the original.** The model fills in what was under the watermark, and it invents fine detail when it enlarges. The result looks right, but it is not the lost original.
- **Look at the results before publishing them.** `--marks` shows quickly what was changed.
- **It can mistake things for a watermark.** Small signs near the edge, such as price labels, and small print on a plain card can be smoothed away.
- **Faint traces can remain,** mostly on dark or very detailed backgrounds, and as a soft stain on plain colored banners. A pale grey logo on white is sometimes missed, and a sticker-like logo, such as a colored "GIF" badge, may be only partly removed.
- **Captions are only drawn again on macOS,** which can read them, and only plain light Chinese lines. The font is the closest one on your computer, so letters can differ slightly from the source.
- **Without a larger copy, it cannot bring back what is not there.** Fingers can merge, a face only a few pixels wide stays vague, smeared trees stay smeared, and the smallest stars or grains can disappear.
- **A watermark often names the maker.** Only remove it from pictures you may use that way, and credit the maker on the page when you know the name.

## Results

All on pictures the model had not learned from.

**Removing watermarks**

| Test | Result |
|---|---|
| 99 real pictures with a watermark or something that looks like one | A text reader could read a watermark in 50 of them before, and in none after |
| 207 pictures with a watermark drawn on, so the clean picture is known | The marked part went from 17.2 to 29.7 dB (higher is closer to the clean picture), and got better in 93% of pictures |
| 207 pictures without a known watermark | 167 were hardly changed or not at all. In the other 40, more than 0.05% of the picture was changed; 4.3% in the worst one |

"Not readable" does not mean "no trace": see [Good to know](#good-to-know).

**Enlarging 4 times**

45 sharp pictures were made small and damaged, then enlarged again and compared with the original. This is without the detail step:

| Damage | Plain enlarging | Real-ESRGAN x4plus | `restore.pt` |
|---|---|---|---|
| Shrunk and saved as JPEG or GIF | 28.6 dB | 29.1 dB | **31.4 dB** |
| The same, but stronger | 27.7 dB | 28.3 dB | **30.2 dB** |
| Shrunk, enlarged and saved twice before | 26.1 dB | 27.4 dB | **28.9 dB** |

- **By eye,** mouths, eyes, glasses and paws are cleaner than with Real-ESRGAN, and green eye rings keep their color.
- **Not every score agrees.** In the first test, DINOv2, which compares the content of pictures, put an earlier version of this model (0.855) above Real-ESRGAN (0.836) but below plain enlarging (0.871).
- **How the tests were used.** The first version was scored on these pictures too, and the last training round was added after looking at its results.

**The detail step**

10 sharp pictures were shrunk and saved as JPEG, then restored with different strengths. The score is how much DINOv2 finds the content alike (1 is the same):

| Damage | Off | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| Shrunk to half | 0.907 | 0.907 | 0.907 | 0.902 | 0.889 |
| Shrunk to a quarter and saved twice | 0.793 | 0.804 | 0.817 | 0.829 | **0.832** |

So the step helps badly damaged pictures and does nothing for good ones. That is why small pictures get more of it. The strengths were chosen on these same 10 pictures and by eye.

## Train your own

You need two lists of picture paths, `{"train": [...], "val": [...], "extra": [...]}`. `extra` is optional and holds other clean pictures, such as animals.

- `clean.json`: pictures **without** a watermark. The scripts draw watermarks on them. We used 545 pictures of 奶蛙 and 495 of animals.
- `sharp.json`: only sharp pictures, 480 pixels or more on the short side. The model copies what it is shown. We used 150 of 奶蛙.

Keep copies of the same picture in one part only. Then download [`RealESRGAN_x4plus.pth`](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) (64 MB) and run, from the `scripts` folder:

```bash
python restore_data.py clean.json preview.jpg                                                                      # look at the training pairs first
python train_restore.py erase clean.json erase.pt --steps 14000
python train_restore.py upscale sharp.json upscale.pt --eraser erase.pt --start RealESRGAN_x4plus.pth --steps 5000 --batch 4
python restore.py pack erase.pt upscale.pt ../model/restore.pt
```

On an Apple M5 this takes about 80 minutes for the first part and 2 hours for the second. The second also downloads `yolo11m.pt` the first time.

Ours took one more round in each part: the first continued from a short earlier run, and the second got 2,500 more steps (`--start upscale.pt --lr 7e-5`) after stronger damage was added.

The eraser had a third round of 3,000 steps, with plain white captions added to the training pictures so that it stops taking them for watermarks.

### The detail model

You only need this to train your own. The finished file is a [download](https://github.com/JunWeiLi233/naiwa-yolo-model/releases/tag/restore-detail-v1).

Training needs about 16 GB of memory. Get these two, and read their licenses:

- [Stable Diffusion 2.1 base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base) (about 2.6 GB): the folders `unet`, `vae`, `text_encoder` and `tokenizer`, with the `fp16.safetensors` files. License: CreativeML OpenRAIL++-M, which forbids some uses.
- [`osediff.pkl`](https://github.com/cswry/OSEDiff) from OSEDiff (20 MB). License: Apache-2.0.

```bash
python restore_sd.py SD_FOLDER osediff.pkl base.pt                                                                 # join them
python train_restore.py detail sharp.json ../model/detail.pt --eraser erase.pt --start upscale.pt --base base.pt --steps 1600 --batch 1
```

The second command takes about an hour on an Apple M5. It brought the score on validation pictures from 22.5 to 25.0 dB.

### New watermarks

To cover a new kind of watermark, add it to `watermark` in [`restore_data.py`](../scripts/restore_data.py).

## How the model works

- **Eraser (8.9 million weights):** a U-Net trained from nothing. It marks which pixels belong to a watermark and draws what was under them. Only marked pixels are replaced; the rest stays as it was.
- **Enlarger (16.7 million weights):** the network of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) x4plus, trained further on 奶蛙 pictures.
- **Detail model (950 million weights, 8 million of them ours):** Stable Diffusion 2.1 with OSEDiff, which turns a rough picture into a natural one in a single step. Trained further on 奶蛙 pictures, so that it keeps soft edges and the right eye colors. Its result is mixed with the enlarger's.
- **Training pictures are made, not collected.** Watermarks in the style of 小红书, 抖音, 微博, bilibili, 知乎, 豆包 and others are drawn on clean pictures, which are then shrunk and saved badly, as happens when memes are shared. Meme captions are drawn on both the damaged and the clean picture, so the model learns to keep them.
- **The real watermarked pictures of the test were never trained on.** But 8 of the 1,040 learning pictures also have a real watermark, a rest of one or the name of a photographer. We noticed this only later. None of the 8 is among the test pictures.
