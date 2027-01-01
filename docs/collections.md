# Guide 4: sort pictures into collections (分类合集)

[Front page](../README.md) · [Guide 1: detector](detector.md) · [Guide 2: similar pictures](similar.md) · [Guide 3: tags](tags.md) · **Guide 4: collections** · [Guide 5: restore](restore.md) · [Guide 6: search](search.md) · [Guide 7: transform](transform.md) · [Guide 8: 3D](splat.md)

`model/collections.pt` puts each 奶蛙 picture into one collection with a title, such as 二创艺术. Give it a folder and it makes the 分类合集 for the [naiwa-archive](https://github.com/wenxianglai/naiwa-archive) website: title, number of pictures and three covers. It uses the detector to find 奶蛙 first.

[Use it](#use-it) · [Use it from Python](#use-it-from-python) · [The titles](#the-titles) · [Results](#results) · [Train your own](#train-your-own) · [How the model works](#how-the-model-works)

Install the project first, as shown on the [front page](../README.md#install), and then:

```bash
pip install transformers
```

The first run downloads [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) (1.5 GB) from Hugging Face. The tag model uses the same download.

## Use it

### Make collections out of a folder

```bash
python scripts/collect.py sort path/to/inbox collections.json --page collections.html
```

`collections.html` shows the collections the way the website does. `collections.json` lists them, biggest first:

```json
{"collections": [{"title": "二创艺术", "count": 7, "covers": ["a.jpg", "b.jpg", "c.jpg"], "pictures": ["a.jpg", "..."], "unsure": []}], "without": []}
```

- **`unsure`:** pictures the model is less sure about. Look at these first.
- **Small collections:** a title needs three pictures. Pictures of smaller ones go to their next title that fits, or are listed in `without`. Change this with `--least`.

### Send them to the website

The website keeps one collection (系列) per picture. Make the tags first, then add the collections to the same file:

```bash
python scripts/tag.py manifest path/to/inbox manifest.json
python scripts/collect.py sort path/to/inbox collections.json --manifest manifest.json
```

This keeps the tags and replaces the series that `tag.py` wrote. Then import as in [guide 3](tags.md#tags-for-a-whole-folder-ready-for-the-website). The website chooses its own covers: the pictures with the most likes.

### Only a few pictures

```bash
python scripts/collect.py show path/to/picture.jpg
```

## Use it from Python

Run this from the `scripts` folder, or add that folder to your Python path:

```python
from collect import Collector

c = Collector()                    # load once, then reuse
c.collect("upload.jpg")            # {"title": "二创艺术", "sure": True, "next": []}
```

If you also use the tag model, `Collector(tagger=t)` shares its SigLIP and detector, which saves memory.

## The titles

| | |
|---|---|
| Art and looks | 二创艺术 像素手绘 百变皮肤 动物变身 万物皆可奶蛙 天使与神明 |
| Clothes and roles | 角色扮演 职场制服 穿搭换装 短发女孩 节日限定 |
| Feelings | 捧腹大笑 伤心时刻 生气不服 表情特写 |
| What it does | 干饭时刻 躺平时刻 运动健身 唱跳奔跑 学习上班 好友同框 |
| Where it is | 雨夜都市 梦幻风景 |
| Everything else | 经典日常 |

二创艺术 is a title the website already had. The other 23 are new and come from looking through all 739 pictures. They replace the website's 形态变体, 场景艺术, 抽象梗图 and 经典原图.

## Results

Two judges sorted the pictures without seeing each other's answers, and the answer key was fixed before the model was scored on the test pictures. An answer is right when at least one judge gave that title.

| | F1, all pictures | Average F1 of the collections |
|---|---|---|
| 135 test pictures, never learned from | **0.933** (126 right) | 0.936 |
| The other 604, each scored by a model trained without it | 0.927 | 0.931 |
| All 739, the same way, for the published version | 0.920 | 0.931 |

Every picture gets exactly one title, so the first F1 is also the share of pictures that are right.

**With a stricter answer key the numbers are lower,** because many pictures fit several collections:

| On the 135 test pictures | Model | The two judges with each other |
|---|---|---|
| Right if judge 1 gave the title | 0.889 | 0.948 |
| Right if judge 2 gave the title | 0.889 | 0.948 |
| Right only if it is the one best title | 0.748 | 0.830 |

- **Weakest collections:** 经典日常, 表情特写 and 运动健身. In cross-validation their F1 is 0.82 to 0.88, and so is that of 动物变身 (0.78), 唱跳奔跑 and 百变皮肤.
- **Few pictures:** 节日限定, 像素手绘 and 学习上班 have 5 to 10 pictures each, so their scores say little.
- **Sure answers:** in cross-validation 87% of the answers were sure, and 96% of those were right.
- **The judges were AI models,** following the written descriptions of the titles. No person has checked the answer key.

The published `model/collections.pt` learned from all pictures, test pictures included. The test score belongs to the same training without them.

## Train your own

- **Pictures and `meta.json`:** as in [guide 2](similar.md#1-prepare-the-data).
- **Labels:** one picture of each group, with one list per judge, best title first: `{"a.jpg": [["二创艺术"], ["二创艺术", "表情特写"]]}`. One judge is enough to train. Ours are in [`data/site_collections.json`](../data/site_collections.json).
- **Titles:** each title with a few lowercase English descriptions, as in [`data/collection_titles.json`](../data/collection_titles.json). To add or rename a title, change it in both files and train again.

```bash
python scripts/train_collections.py my_dataset my_labels.json my_titles.json test.pt --answers answers.csv       # scores the test pictures
python scripts/train_collections.py my_dataset my_labels.json my_titles.json model/collections.pt --learn all    # the one to publish
```

`answers.csv` has the answer key next to the model's answer for every test picture.

## How the model works

It is built like the tag model. SigLIP 2 looks at the whole picture and at the part with 奶蛙. Its last four layers are tuned on the titles, a simple linear model on the unchanged SigLIP is averaged in, and the English descriptions of the titles add to the score. The title with the highest score wins.
