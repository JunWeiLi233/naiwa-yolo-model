# Guide 3: make tags (标签)

[Front page](../README.md) · [Guide 1: detector](detector.md) · [Guide 2: similar pictures](similar.md) · **Guide 3: tags** · [Guide 4: collections](collections.md) · [Guide 5: restore](restore.md) · [Guide 6: search](search.md) · [Guide 7: transform](transform.md) · [Guide 8: 3D](splat.md)

`model/tags.pt` gives a 奶蛙 picture tags for the [naiwa-archive](https://github.com/wenxianglai/naiwa-archive) website, such as `#艺术 #睡莲禅意与向日葵`. It leaves out tags it is not sure about and lists them for a person. It uses the detector to find 奶蛙 first.

[Use it](#use-it) · [Use it from Python](#use-it-from-python) · [The tags](#the-tags) · [Results](#results) · [Train your own](#train-your-own) · [How the model works](#how-the-model-works)

Install the project first, as shown on the [front page](../README.md#install), and then:

```bash
pip install transformers
```

The first run downloads [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) (1.5 GB) from Hugging Face.

## Use it

### Tags for a few pictures

```bash
python scripts/tag.py show path/to/picture.jpg
```

```text
picture.jpg  #艺术 #睡莲禅意与向日葵 #莫奈睡莲  [二创艺术]  unsure: 星夜漫步与池塘
```

The part in brackets is the series (系列). `unsure` lists tags and brands that may fit, for a person to decide.

### Tags for a whole folder, ready for the website

```bash
python scripts/tag.py manifest path/to/inbox manifest.json
```

Import the folder with the website's own tool, first as a trial with `--dry-run`:

```bash
python -m scripts.import_images path/to/inbox --manifest manifest.json --dry-run
```

### Names of real people

A picture of 奶蛙 made up as a real person can get the general tag `名人模仿`. The model does not work out who it is: you give the name once, and pictures that look nearly the same get it too.

```bash
python scripts/tag.py person path/to/picture.jpg 名字
python scripts/tag.py person --list
python scripts/tag.py person --forget 名字
```

Names are kept in `review/people.json`, on your computer only. Give two or three pictures of the same make-up to catch more.

## Use it from Python

Run this from the `scripts` folder, or add that folder to your Python path:

```python
from tag import Tagger

t = Tagger()                       # load once, then reuse
t.tag("upload.jpg")                # {"tag": ["艺术", ...], "series": "二创艺术", "unsure": [...]}
```

## The tags

| Kind | Tags |
|---|---|
| Broad, one per picture | 艺术 节日 变身 形态 场景 日常 表情 经典 |
| Topics, any number | 大笑 抽象表情与梗图 经典站姿与日常 眼镜与奇幻变装 天使与变身形态 奔跑与跃起动作 沙漠与自然光影 伦敦雨夜与城市 星夜漫步与池塘 叉腰抱臂与生气 公鸡与动物联名 肌肉与战斗模式 疑惑歪头与暗中观察 死神与魔法斗篷 睡莲禅意与向日葵 震惊张嘴名场面 圣诞节日限定 |
| Brands | `品牌联名`, plus the brand: 阿迪达斯, 微信, 抖音, 耐克 and 52 more |
| Characters and artworks | 哪吒, 灭霸, 蒙娜丽莎, 呐喊, 梵高星空 and 47 more |
| People | 名人模仿, plus the names you give |

The broad tags, topics and series are the ones of the website. 大笑 comes from its test data. 海边双笑名场面 is missing because only one picture shows it.

**To add a brand, character or artwork,** add a line with a lowercase English description to [`data/tag_names.json`](../data/tag_names.json) and train again. It needs no pictures.

## Results

How many of the tags it gives are right, and how many of the fitting tags it finds, on pictures the model had not learned from:

| | Given tags that are right | Fitting tags it finds | Tags per picture |
|---|---|---|---|
| 135 test pictures | **91%** (181 of 198) | 52% | 1.5 |
| All 739 pictures, each scored by a model trained without it | **94%** (972 of 1,032) | 50% | 1.4 |

- **It prefers silence to mistakes.** It finds about half of the fitting tags, and 14 to 17 of 100 pictures get no broad or topic tag. Look at the `unsure` list for the rest.
- **Not every tag reaches 90%.** In the larger test 星夜漫步与池塘 was right 25 of 34 times, 名人模仿 6 of 8, and 经典 18 of 22. 疑惑歪头与暗中观察 is almost never given: only 16 pictures show it.
- **How the tests were used.** The test pictures were scored three times while the model was improved. The last setting (`--goal 0.96`) was fixed before its score was known.
- **Who decided what is right.** One judge tagged all pictures, following written definitions taken from the 40 tagged pictures on the website's example pages. A second judge tagged the test pictures without seeing the first answers. They agreed on the broad tag for 91% of pictures, and on 84% of the other tags (F1). A model cannot do much better than that.

The published `model/tags.pt` learned from all pictures, test pictures included.

**Names**

| | Result |
|---|---|
| Artworks, 604 pictures, limits set on other pictures | 38 of 42 given names right, 38 of 43 found |
| Characters, the same | 4 of 4 given names right, 4 of 10 found |
| Brands, the same | 5 of 7 given names right, 5 of 8 found |
| All names in the 135 test pictures | 6 of 6 given names right, 6 of 7 found |
| 20 brands that no picture shows, printed as plain words on 奶蛙 | 5 given, 8 more listed as unsure, no wrong brand |

Brands are the least tested part: our collection has only 10 brand pictures, of 8 brands. A large logo such as 阿迪达斯 or 微信 is found; small or unusual ones are often missed. Printed words are not the same as real logos, so the last line is only a rough guide.

## Train your own

- **Pictures and `meta.json`:** as in [guide 2](similar.md#1-prepare-the-data).
- **Tags:** one picture of each group, the broad tag first, such as `{"a.jpg": ["艺术", "睡莲禅意与向日葵"]}`. Ours are in [`data/site_tags.json`](../data/site_tags.json).

```bash
python scripts/train_tags.py my_dataset my_tags.json data/tag_names.json test.pt                      # learns from train and val, prints scores for test
python scripts/train_tags.py my_dataset my_tags.json data/tag_names.json model/tags.pt --learn all    # the one to publish
```

`--goal` sets how sure the model must be. The training prints what each goal costs: a higher one gives fewer tags, and more of them are right.

## How the model works

- **Tags:** [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) looks at the whole picture and at the part with 奶蛙. Its last four layers are tuned on the tags, and a simple linear model on the unchanged SigLIP is averaged in. English descriptions of the tags help the ones with few pictures.
- **Names:** SigLIP compares the picture, and 13 zoomed-in parts of it, with a description of each name. This is how a small logo on a shirt is found.
- **Limits:** each tag has its own limit, taken from pictures the model had not learned from.
