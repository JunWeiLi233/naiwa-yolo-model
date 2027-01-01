# Guide 6: the search bar (搜索)

[Front page](../README.md) · [Guide 1: detector](detector.md) · [Guide 2: similar pictures](similar.md) · [Guide 3: tags](tags.md) · [Guide 4: collections](collections.md) · [Guide 5: restore](restore.md) · **Guide 6: search** · [Guide 7: transform](transform.md) · [Guide 8: 3D](splat.md)

`model/search.pt` reads what a visitor types, finds the paragraph that fits best, and so leads to the right 奶蛙 picture. It understands single words (哭), feelings and slang (不想上班), whole descriptions, English, traditional characters and common emoji. It is SciBERT, trained further on Chinese and on our pictures.

[Use it](#use-it) · [Put it on the website](#put-it-on-the-website) · [Predict what somebody is typing](#predict-what-somebody-is-typing) · [New pictures need a paragraph and a list](#new-pictures-need-a-paragraph-and-a-list) · [Results](#results) · [Train your own](#train-your-own) · [How the model works](#how-the-model-works)

Install the project first, as shown on the [front page](../README.md#install), and then:

```bash
pip install transformers
```

Searching downloads nothing else and does not need the detector.

## Use it

Make the index once, and again whenever the files change. Ours for 739 pictures are in the repository:

```bash
python scripts/search.py index data/search_paragraphs.json data/search_shows.json
```

Then search:

```bash
python scripts/search.py find 不想上班
python scripts/search.py serve --pictures path/to/pictures     # a search page at http://localhost:8770
```

The page searches while you type and marks the part of each paragraph that fits.

## Put it on the website

[naiwa-archive](https://github.com/wenxianglai/naiwa-archive) asks a running search over HTTP. It knows a picture by the SHA-256 of its file, so make the index with the folder of the original pictures, and start the search without a folder:

```bash
python scripts/search.py index data/search_paragraphs.json data/search_shows.json --pictures path/to/pictures
python scripts/search.py serve --port 8770
```

Then write `NAIWA_SEARCH_URL=http://127.0.0.1:8770` in the `.env` of the website and restart its API. Without that line, or when the search is not running, the website looks at numbers, tags and series only. A picture that was compressed or edited after the index was made is another file, and the website cannot find it this way.

From Python, in the `scripts` folder or with that folder on your Python path:

```python
from search import Searcher

s = Searcher()                      # load once, then reuse
s.find("不想上班", n=8)              # [{"name": "a.jpg", "score": 23.5, "text": "奶蛙低头垂着眼皮……", "part": "适合唉、心灰意冷、不想上班时发"}, ...]
s.add({"new.jpg": {"zh": "……"}})    # a new picture, or a new paragraph for an old one
s.save()
```

Or ask a running `search.py serve` for `GET /search?q=不想上班&n=8` (`n` up to 200), which answers `{"data": [...]}` with the same fields, and `"sha256"` for pictures that were in the folder. It only listens on your own computer, so the website's API has to run there too.

- **Order:** the best picture comes first. The score only orders the results; it is not a percentage.
- **Strict:** only pictures that really show what was typed are found. That is decided by the list `"shows"` of each picture, not by its paragraph: a calm self-portrait whose paragraph says 适合心累时发 is not found with 好累.
- **How strongly it is said does not count:** 好累, 累死了 and 累成狗 all look for 累. `FEELING` in `scripts/search.py` has the words this works for, and `SAYING` other ways to say something, such as 笑不活了 for 笑死. Add what visitors type.
- **奶蛙 itself does not count:** every picture shows it, so 奶蛙睡觉 and 睡觉的图片 look for 睡觉, and 奶蛙 alone finds everything.
- **Nothing shows it:** a short search finds nothing. For 4 characters or more, a picture whose paragraph has all the words is accepted; longer descriptions find the closest in meaning. All 50 searches that have nothing to do with 奶蛙 were turned away.
- **Numbers:** the website looks up pure numbers as picture IDs. Keep that, and send everything else here.
- **Speed:** 30 to 50 ms per search on the processor of an Apple M5, with other programs running. The model file has 60 MB.

## Predict what somebody is typing

Like the list under Google's search bar, while the visitor is still typing:

| Typed so far | Offered |
|---|---|
| 好 | 好饿, 好累, 好烦, 好困, … |
| `hao`, `haol`, `hao'lei` | 好累 |
| `hl` (first letters) | 好累, 狐狸, 火龙果, … |
| 蒙 | 蒙娜丽莎, 蒙娜丽莎的微笑, 蒙克 |
| `hap` | happy, happy birthday, happy new year |

```python
s.suggest("haol")       # [{"text": "好累", "sha256": [...]}, ...]
```

Or ask `GET /suggest?q=haol&n=8`. A pinyin keyboard shows the letters before the characters are chosen; send those too.

- **Every prediction finds a picture.** `search.py index` tries 3,400 searches: the things listed in `"shows"`, the tags, and those in `data/search_typed.json`. What finds nothing is never offered.
- **The likeliest comes first.** `model/suggest.pt` estimates from the meaning, the length and the number of pictures how popular a search is. Nobody's searches are stored. When you know what your visitors really type, put it in `data/search_typed.json`, from 5 for very often to 1 for rarely, and make the index again.
- **Not everything is offered.** Words such as 内裤 can be searched but are not suggested: `UNASKED` in `scripts/search.py`.
- **Pinyin** comes from `data/search_pinyin.json`. A new word with an unusual reading, such as 睡觉 (shui jiao), has to be added there.
- **Speed:** about 5 ms, the website's API included.

**How often is the right search offered?** An AI model wrote 1,483 searches that people would type. 500 were hidden while the model learned what is popular; 195 of those find a picture. For the 180 Chinese ones:

| Typed so far | In the first 3, by the number of pictures | In the first 3, **this model** | In the list of 8, by the number of pictures | In the list of 8, **this model** |
|---|---|---|---|---|
| The first character | 59% | **62%** | 79% | **84%** |
| Pinyin of the first character | 27% | **38%** | 54% | **72%** |
| First letters of two characters | 42% | **54%** | 82% | **88%** |
| All of the pinyin but the last letter | 99% | 99% | 100% | 100% |

The other 305 hidden searches find nothing, because no picture shows them, so they are not offered. The hidden searches were among those that could be offered; only how popular they are was hidden. A search that nobody listed cannot be predicted.

```bash
python scripts/train_suggest.py data/search_paragraphs.json data/search_shows.json data/search_typed.json test.pt             # the scores above
python scripts/train_suggest.py data/search_paragraphs.json data/search_shows.json data/search_typed.json model/suggest.pt --all
```

## New pictures need a paragraph and a list

Write 50 to 100 characters for each new picture:

1. what 奶蛙 does, its expression, clothes, props and the place;
2. the painting, film or character it copies, and any words in the picture;
3. when people would send it, such as 适合下班、累瘫时发.

Then list in `"shows"` what the picture really shows: feelings, actions, things, places, the painting or film it copies, and everyday synonyms. **Look at the picture, and leave out what needs an explanation.** A visitor who typed the word has to agree at first sight. A calm face shows no feeling. A picture without this list is found by the words of its paragraph, which is less strict.

Add about five other things that people might type in `"also"`, in other words than the paragraph: a word, a phrase, slang, a longer description, English. Visitors do not see them, but they help to find the picture.

```json
{"new.jpg": {"zh": "奶蛙穿着雨衣站在公交站，低头看手机，一脸疲惫。适合下班、等车、不想说话时发。", "en": "A tired naiwa in a raincoat waits at a bus stop.", "also": ["等车", "社畜下班", "累成狗", "下雨天在站台玩手机", "waiting for the bus"], "shows": ["等车", "公交站", "雨衣", "下雨", "看手机", "疲惫", "累", "bus stop"]}}
```

`"en"` and `"also"` are optional, but the results below were measured with them. Never write the name of a real person.

**Tags are no replacement.** `search.py index paragraphs.json manifest.json` adds the tags of [guide 3](tags.md), so that a picture without a paragraph can be found at all. But with an earlier version of the model, such a picture was among the first 5 results in only 6 of 100 searches for it, against 83 with a paragraph.

## Results

The 135 test pictures were never learned from. For each one, somebody who had not seen its paragraph wrote five searches: a word, a short phrase, a feeling, a long description and one in English. All 739 paragraphs were searched.

**Do the results fit?** Judged by eye on 120 of these searches, without knowing which method gave which picture:

| | First result fits | At least one of the first 5 fits |
|---|---|---|
| Same characters in the paragraph, no model | 68% | 89% |
| First version of the model, without `"also"` | 80% | 97% |
| **This model** | **86%** | **97%** |
| – single words (45) | 87% | 98% |
| – short phrases (20) | 95% | 100% |
| – feelings and slang (35) | 71% | 91% |
| – English (20) | 100% | 100% |

**Is it the exact picture the search was written for?** This is stricter, because many pictures fit a word like 哭. All 675 searches:

| | First | In the first 5 | In the first 10 |
|---|---|---|---|
| The website's search today (tags and series) | – | – | 0.7% |
| Same characters in the paragraph, no model | 41% | 73% | 79% |
| Same characters in the paragraph and `"also"`, no model | 50% | 81% | 87% |
| First version of the model, without `"also"` | 58% | 83% | 89% |
| **This model** | **66%** | **88%** | **91%** |
| – single words | 47% | 84% | 91% |
| – short phrases | 80% | 99% | 99% |
| – feelings and slang | 35% | 59% | 66% |
| – long descriptions | 90% | 100% | 100% |
| – English | 79% | 98% | 99% |

**How many of the shown pictures fit?** The tables above only look at the order, and were made before the search became strict. A website shows everything that is found, so we also judged that, strictly. The average share of shown pictures that fit:

| | First version | Only pictures with all the words | **Now: only pictures that show it** |
|---|---|---|---|
| 50 searches used to choose the rules | 39% | 62% | **89%** |
| 50 others, also looked at while choosing | 46% | 60% | **88%** |
| 60 searches written by somebody else afterwards | – | 52% | **75%** |

The last row is the most honest one. It was 68% when these searches were used for the first time; after that, short searches stopped guessing.

The price is that more searches find nothing: 18 of those 60, most of them because no picture shows it (熊猫, 吃瓜, 外卖怎么还不到). In the 120 searches of the first table, 35 of 117 now miss every fitting picture among those judged, mostly unusual phrases. The exact picture of a feeling is found in only 24% of the searches written for it.

- **The weakest part is feelings and slang.** Judged by eye, the model is no better there than a plain comparison of characters (74%). What fits a mood is also a matter of taste.
- **AI models wrote the paragraphs and the searches, and judged the results.** No person has checked them, and real visitors may type differently. Collect what visitors type and which picture they open, and test again with that.
- **How the test was used.** All settings were chosen on 84 other pictures. The test pictures were scored twice: once for the first version, and once for this one.

The published `model/search.pt` learned from all pictures, test pictures included. The scores belong to the same training without them.

## Train your own

```bash
python scripts/train_search.py my_dataset/meta.json data/search_paragraphs.json data/search_queries.json data/search_words.json test.pt --tags data/similar_tags.json --simple data/search_simplify.json --learn train+val --test
python scripts/train_search.py my_dataset/meta.json data/search_paragraphs.json data/search_queries.json data/search_words.json model/search.pt --tags data/similar_tags.json --simple data/search_simplify.json --learn all
```

| File | Contents |
|---|---|
| `meta.json` | which pictures are for training and which for the test, as in [guide 2](similar.md#1-prepare-the-data) |
| `search_paragraphs.json` | one paragraph per picture, Chinese and English, and other things people might type (`also`) |
| `search_shows.json` | what every picture really shows. Not used for training, only for the index |
| `search_queries.json` | what somebody would type to find each picture. The `typed` ones come from the writer of the paragraph and are the same as `also`. The `blind` ones were written by others who did not see the paragraph, and only they are used for the scores |
| `search_words.json` | everyday words for each theme, such as 下雨, 雨天, 淋雨 for `rain`. **Add words here that visitors use and the search does not understand** |
| `search_simplify.json` | traditional characters and their simplified form |

The first run downloads SciBERT (440 MB) and SigLIP 2 (1.5 GB). Training takes about half an hour on an Apple M5.

## How the model works

- **SciBERT cannot read Chinese:** it was made for English science papers, and none of the characters that visitors type are in its vocabulary. We added 7,500 characters, dropped words of science that no search needs, and kept the first 6 of its 12 layers, which makes it faster.
- **Learning Chinese:** [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224), which reads Chinese, turned 28,000 words and phrases into vectors, and SciBERT learned to make the same ones.
- **Learning to search:** it practised to put the right paragraph first, against pictures with a similar theme. Pictures that share the theme of a typed word count as right too.
- **Deciding what is shown:** the lists decide which pictures are found, and the model puts them in order. The model alone decides only for longer descriptions.
- **Comparing:** every typed word looks for its best match in the paragraph, and the two texts are compared as a whole. A plain comparison of characters is added, for names and rare words.
