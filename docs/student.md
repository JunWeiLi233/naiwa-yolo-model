# Student models: light versions for a weak computer (轻量版)

[Front page](../README.md) · [Guide 1: detector](detector.md) · [Guide 2: similar pictures](similar.md) · [Guide 3: tags](tags.md) · [Guide 4: collections](collections.md) · [Guide 5: restore](restore.md) · [Guide 6: search](search.md) · [Guide 7: transform](transform.md) · [Guide 8: 3D](splat.md) · **Student models**

Each of the eight large models has a light version. We call the large model the teacher and the light one the student, because the student learned by copying the teacher's answers. The students are made for a computer with 8 GB of memory and a slow processor. They need no graphics card, no Mac and no PyTorch.

Most students are nearly as good as their teachers. Three are weaker somewhere: the collections, the transform model on fur and feathers, and above all the 3D figures from the sides and behind. For 3D there is also a slow way, `--best`, that comes closer to the teacher. Every part under [Quality](#quality) says what is weaker.

[Which student replaces which model](#which-student-replaces-which-model) · [Get ready](#get-ready) · [Use them](#use-them) · [Use them from Python](#use-them-from-python) · [Size, time and memory](#size-time-and-memory) · [Quality](#quality) · [What was not tested](#what-was-not-tested) · [How they were trained](#how-they-were-trained) · [Where the practice pictures came from](#where-the-practice-pictures-came-from) · [Licenses](#licenses)

## Which student replaces which model

There are six programs for eight models, because one small network does the work of three.

| Program | Replaces | Files in `model/student/` |
|---|---|---|
| `student_detect.py` | [1. Detector](detector.md) | `detect.onnx`, `detect.json` |
| `student_look.py` | [2. Similar pictures](similar.md), [3. tags](tags.md) and [4. collections](collections.md) | `look.onnx`, `look.npz`, and the detector's files. If you want: `second.onnx`, `second.npz` |
| `student_restore.py` | [5. Restore](restore.md), with its detail step | `restore_erase.onnx`, `restore_grow4.onnx`, `restore_grow2.onnx`. For the index of larger copies (`student_restore_library.py`) also `look.onnx` and the detector's files |
| `student_search.py` | [6. Search](search.md), with the predictions while typing | `search.onnx` |
| `student_transform.py` | [7. Transform](transform.md) | `cut.onnx`, `paint.onnx` |
| `student_figure.py` | [8. 3D](splat.md), without its editor | `figure.onnx`, `cut.onnx`, the detector's files, `model/splat_body.png`, and for the page `scripts/splat_view.html` and `scripts/splat_view.js`. For `--best` also ten files in `model/student/best/`, which are not in the repository |

**The second look.** `second.onnx` (104 MB) is a larger network for tags and collections. It is the trained part of both large models, made small. `student_look.py` asks it about every picture, and its answer counts four times as much as that of the small network. If you leave the file out, or use the option `--quick` of this program (before the command: `student_look.py --quick show picture.jpg`), everything still works, only less exactly.

**Keep program and files together.** `second.onnx`, `second.npz` and `paint.onnx` must come from the same version of the project as the programs that use them. Every program also reads `model/gallery.json`.

## Get ready

Do not install `requirements.txt`: it brings PyTorch, which the students do not need. These lines are enough:

```bash
git clone --depth 1 https://github.com/JunWeiLi233/naiwa-yolo-model.git
cd naiwa-yolo-model
python3 -m venv .venv
source .venv/bin/activate
pip install onnxruntime numpy pillow opencv-python
```

On Windows, activate with `.venv\Scripts\activate` instead of the `source` line. We used Python 3.12.

The project has about 625 MB, and git keeps a copy of its own beside it. 400 MB of the files are the large models (`model/*.pt`). The students do not need them, and you may delete them. Keep everything else: the programs also use small files outside of `model/student/`, such as `model/gallery.json` and `data/search_pinyin.json`.

- **Processor cores.** They use up to 4. Set `NAIWA_THREADS=2` for fewer.
- **Less memory.** A program that uses several networks keeps them all in memory. With `NAIWA_NETS=1` it keeps only the last one. In our tries that needed 12 to 32% less memory, and 1 to 2 seconds more for each picture. For 3D it was only 5 to 9% less.
- **How to set them.** On a Mac or Linux, write it in front of the command: `NAIWA_THREADS=2 python scripts/student_detect.py check path/to/pictures`. On Windows, first `set NAIWA_THREADS=2` (in PowerShell `$env:NAIWA_THREADS=2`), then the command. We have not tried the Windows lines.

## Use them

**Detector.** Each picture gets `yes`, `no` or `unsure`. Unsure means that it is 12 to 72% sure, or that the file cannot be opened: a person should look. This command saves nothing.

```bash
python scripts/student_detect.py check path/to/pictures
```

In the commands below, `accepted` stands for your folder of 奶蛙 pictures. To let the detector fill it, call `Checker().check_and_save("upload.jpg")` [from Python](#use-them-from-python) for each picture. Then these two commands of [guide 1](detector.md#2-review-the-unsure-pictures) work without PyTorch: `python scripts/gallery_check.py review` and `python scripts/gallery_check.py export accepted`. Only `gallery_check.py check` needs the large model.

**Similar pictures, tags and collections**

```bash
python scripts/student_look.py show path/to/picture.jpg              # tags and collection
python scripts/student_look.py index accepted                        # the index then holds exactly this folder; run it again after changes
python scripts/student_look.py find path/to/picture.jpg              # the 8 most similar pictures
python scripts/student_look.py export similar.json                   # the same for every picture in the index
python scripts/student_look.py manifest accepted manifest.json       # tags for a folder, ready for the website's importer
python scripts/student_look.py sort accepted collections.json --page collections.html
python scripts/student_look.py person path/to/picture.jpg NAME       # pictures that look the same get this name too
```

- **The index** is not the one of `similar.py`. Make it once with this program.
- **A collection needs at least 3 pictures.** Pictures of smaller ones go to their next title that fits, or are listed under `without`. `--least 2` changes this.
- **`person`** gives the name and the tag 名人模仿. `person --list` shows the names, `person --forget NAME` removes one.
- **The website** is [naiwa-archive](https://github.com/wenxianglai/naiwa-archive), as in guides 3 and 4.

**Restore**

```bash
python scripts/student_restore_library.py index accepted             # optional: look for larger copies here. Another folder replaces this one; several in one command are possible
python scripts/student_restore.py accepted downloads                 # clean, large copies of a folder, or of one picture
```

| Option | What it does |
|---|---|
| `--size 2048` | Longest side of the result. Pictures are enlarged up to 8 times, and never beyond this size |
| `--erase-only` | Remove the watermark and keep the size |
| `--keep-text` | Do not draw blurry captions again. That is much faster for pictures with captions. The step works only on a Mac with Apple's command line tools (`xcode-select --install`). Everywhere else captions stay as they are |
| `--marks` | Also save a picture that shows in red everything that was treated as watermark |

The results are JPEG, or PNG when the picture was a PNG or GIF or is see-through. `downloads` must be another folder than the one with your pictures. There is no `--detail`: one small network makes what the enlarger and the detail model of the teacher make together.

**Search**

```bash
python scripts/student_search.py index data/search_paragraphs.json data/search_shows.json
python scripts/student_search.py find 不想上班
python scripts/student_search.py serve --pictures path/to/pictures   # a search page at http://localhost:8770
```

- **The two files describe our 739 pictures,** which are not in the repository. You see their names and texts, but not the pictures. For your own pictures write [a paragraph and a list](search.md#new-pictures-need-a-paragraph-and-a-list).
- **On a website:** `serve` answers `/search` and `/suggest` like the large program, so the website needs no change. For naiwa-archive add `--pictures path/to/pictures` to the `index` command, as in [guide 6](search.md#put-it-on-the-website): it finds a picture by the SHA-256 of its file, and this option adds it.
- **The index** is another file than the one of `search.py`. Make it once with this program.
- **Ctrl+C stops `serve`.** If it says "Address already in use", add `--port 8771`.

**Transform**

```bash
python scripts/student_transform.py pig.jpg out
```

| Option | What it does |
|---|---|
| `--what pig` | What the picture shows, in English, if the program guesses wrong |
| `--fast` | Do not paint the head a second time close up. Takes about 60% of the time (as a command 3.4 to 3.5 s instead of 5.5 s). But small snouts and mouths get lost |

You get `out/pig.png`, as large as the upload, but at most 2048 pixels wide or high. A see-through part becomes white. A folder works too. It has only the normal smile, and one try for each picture. The options `--face`, `--tries`, `--seed`, `--keep` and `--free` exist only in the large program.

**3D figure**

```bash
python scripts/student_figure.py naiwa.jpg out              # the normal way
python scripts/student_figure.py naiwa.jpg out --quick      # for a very slow computer
python scripts/student_figure.py naiwa.jpg out --best       # the best sides and back, but it takes many minutes
```

| | Normal | `--quick` | `--best` |
|---|---|---|---|
| One picture on two slow cores | 10 to 19 s | 4 to 7 s | about 42 minutes |
| One picture on four normal cores of an Apple M5 | 1 to 3 s | mostly under 1 s | 5 to 12 minutes |
| Memory for one picture | 600 to 750 MB | 300 to 620 MB | 1.6 to 1.8 GB |
| Extra files | none | none | 1.5 GB |

- **Normal:** one closed body. Each place that the photo does not show gets one of the photo's own colors.
- **`--quick`:** the same network without this last step. The front is nearly as good. But the outline is frayed, the sides have streaks, and behind, skin and clothes run into each other. Try it also when the normal way gives patches on the back.
- **`--best`:** the networks of the large program in a smaller form. Only this way gives the figure real arms, legs and things on the hidden sides. Use it for figures that people will look at for long. It needs more files, see [below](#the-files-for---best).

You get `out/naiwa.splat` for a website and `out/index.html`, a page that shows the figure: open it with a double click. To show a figure on a website, copy `scripts/splat_view.js` and the `.splat` file there, as [guide 8](splat.md#show-it-on-a-website) explains. Only the large program needs the 16 GB that are named there. The files are of the same kind, mostly 2 to 4.6 MB each.

- **A folder instead of a picture** works too. After every 12 figures a new page begins (`index2.html` and so on), with links between the pages. So a browser on a weak computer can still open them.
- **Best with the whole 奶蛙 in the picture.** When the picture cuts off the lower body of a 奶蛙 without clothes, it normally gets the lower body of a real one. In colored light the program sometimes takes the skin for clothes and leaves the figure cut off. Then it says so.
- **A picture that already is see-through** around 奶蛙 is used as it is. In all others the program finds 奶蛙 and cuts it out.
- **A picture without 奶蛙.** It then makes a figure of whatever stands in front, and a note says so. In a picture that you cut out yourself it does not look for 奶蛙.
- **A picture without the head is skipped,** with a message. `--as-it-is` tries it anyway.

| Option | What it does |
|---|---|
| `--front 384` | How fine the front is, 256 to 512. More is sharper and makes larger files. Without this option it is 384, or less when the file would become too large. Not with `--best` |
| `--as-it-is` | Never add a lower body, and do not skip a picture without the head |
| `--ply` | Also save a `.ply` file for other 3D programs |
| `--seed 1` | Only with `--best`: another number invents other sides and another back. Try it when a side came out wrong |

### The files for `--best`

`--best` needs ten more files in `model/student/best/`. They are not in the repository, and there is no download for them. Without them the program stops and says what is missing. You can make them on a computer with PyTorch and 16 GB of memory. We did that only on a Mac with an Apple M5. Install the packages from ["Get ready" of guide 8](splat.md#get-ready) there, and then:

```bash
python scripts/splat.py get                     # the networks of the large program, 4.5 GB. Its editor is not needed
python scripts/student_figure_best_make.py      # makes the ten files. It took 50 seconds and 9 GB of memory
```

Then copy the folder `model/student/best` to the weak computer. That one needs only the four packages from [Get ready](#get-ready).

- **Let it run in the background.** After every step it says how long it still needs.
- **You can stop it with Ctrl+C.** The same command goes on after the last finished step, and it does not make finished figures again. On two slow cores you can lose up to 7.5 minutes of work. The figure can come out slightly different than without a stop.
- **What it has so far** is in `out/naiwa.unfinished.npz`. This file goes away when everything is done.

## Use them from Python

Run this from the `scripts` folder, or begin with `import sys; sys.path.insert(0, "path/to/naiwa-yolo-model/scripts")`. Load each one once, then reuse it. `Searcher` needs the index of the search, and `recommend` finds only pictures that are in the index of similar pictures: make both first, as shown above.

```python
from student_detect import Checker
Checker().check("upload.jpg")                       # {"answer": "yes", "score": ..., "boxes": ...}
Checker().check_and_save("upload.jpg")              # the same, and puts the picture on the review list of guide 1

from student_look import Eyes, Similar, Tagger, Collector
eyes = Eyes()                                       # one look at the picture is shared by all three
s, t, c = Similar(eyes), Tagger(eyes), Collector(eyes)
s.add("upload.jpg"); s.recommend("upload.jpg")      # [{"name": ..., "score": ...}, ...]
t.tag("upload.jpg")                                 # {"tag": [...], "series": ..., "unsure": [...]}
c.collect("upload.jpg")                             # {"title": ..., "sure": ..., "next": [...]}
Eyes(second=False)                                  # never asks the larger network

from student_restore import Restore
Restore()("upload.jpg").save("download.png")

from student_search import Searcher
q = Searcher(); q.find("下雨天"); q.suggest("hao")

from student_transform import Transform
Transform()("pig.jpg").save("pig.png")

from student_figure import Figure, to_splat
f = Figure(); figure = f("naiwa.jpg")
open("naiwa.splat", "wb").write(to_splat(figure))
print(f.remark)                                     # what was added or is missing, or nothing
Figure(quick=True)                                  # the same as --quick
```

`--best` works only as a command.

## Size, time and memory

Measured on **two slow cores of an Apple M5**, without its graphics chip. They stand in for a weak computer: the students took 6 to 9 times as long on them as on two of its fast cores (a search is too short to compare). Teacher and student had the same photo of 720 x 960 pixels and were measured in the same way, most of them on 31 December, the students of transform and 3D on 1 January. Only restore had smaller pictures, and the second look and `--best` had another photo (675 x 900 for the second look).

**How it was counted:** "each picture" is the time in a program that has already started, the middle of three tries; memory is the "peak memory footprint" that macOS gives for the whole program. For the students it is the middle of three runs, for the teachers one run.

**Why there are two times for the students:** the first is for normal use on a Mac. For the second one, macOS had to give memory back at once when a program no longer needs it. That takes up to a third longer and needs less memory. We measured most of them twice, with nearly the same result. We do not know which one is closer to other systems. The teachers were measured only in the normal way, and the memory in the table is the normal one.

| | Files, teacher → student | Each picture, teacher → student | Memory at most, teacher → student | Student as a command: one picture, with the start |
|---|---|---|---|---|
| **Detector** | 40.5 → **10.3 MB** | 0.73 → **0.15 to 0.17 s** | 532 → **100 MB** | 0.9 s, 101 MB |
| **Similar, tags, collections** | 1.7 GB → **31.3 MB**, plus the detector | 1.05 s, 6.55 s and 6.45 s, one after the other → **2.5 to 3.0 s** for all three | 755, 1,051 and 1,051 → **310 MB** | 3.4 s, 341 MB |
| – with the second look | 104.0 MB more | → 3.3 s, measured only in the normal way | → 450 MB | 5.5 s, 493 MB |
| **Restore**, a picture of 240 pixels | 1.95 GB → **7.8 MB** | 49.0 → **7.5 to 8.1 s**, both without the detail step | 5,640 → **309 MB** | 8.9 s, 384 MB |
| – 640 x 640 pixels, the slowest size | | not measured → 10.7 to 12.3 s | not measured → 422 MB | 12.5 s, 423 MB |
| **Search** | 60.0 → **4.8 MB** | 0.07 → **0.007 s** for a search | 1,100 → **188 MB** | 1.0 s, 185 MB |
| **Transform** | 4.8 GB → **28.9 MB** | 719 s for one result → **4.2 to 5.5 s** | 10,506 → **577 MB** | 5.5 s, 549 MB |
| **3D figure** | 4.5 GB, or 10.5 GB with the editor → **27.5 MB**, plus `cut.onnx` and the detector (56.0 MB together) | not measured. About 7 minutes with the graphics chip → **11.1 to 14.4 s** | not measured. 16 GB is enough → **692 MB** | 13.4 s, 654 MB |
| – with `--quick` | the same files | → 2.3 to 2.9 s | → 431 MB | 4.0 s, 397 MB |
| – with `--best` | 1,495 MB more | → not measured | → not measured | 42 minutes, 1,758 MB |

- **Transform.** The teacher normally makes three results and keeps the best. That takes even longer than 719 s; we measured only one. With the graphics chip of the M5 it needs about 25 seconds.
- **3D.** The teacher was never measured on a processor alone. Other photos took the student 10.0 to 18.8 s as a command and up to 752 MB, and with `--quick` 3.7 to 5.2 s and up to 383 MB. More cores help the normal way only little. `--best` needed up to 1.9 GB for six pictures in one go.
- **The start.** The teachers need up to 2 seconds to start for the detector, similar pictures and restore, 12 for transform, 15 for tags, 18 for collections and 20 for search. The students need up to 1.7 seconds, and 2.3 when the second look is loaded too.
- **Not everything was repeated.** The teachers of restore and transform made only one picture each. For restore, the student's 7.5 s is the slower one of two tries. The 0.007 s for a search come from one run, and so do the 42 minutes of `--best` and the 5.5 s of transform in a running program.
- **Restore.** The picture of 240 pixels became 1920 pixels large. A photo of 720 x 960 took 6.1 to 7.2 s for each picture and up to 437 MB, and one of 872 x 960 needed 486 MB as a command. These times are without drawing captions again, which works only on a Mac. With this step it is up to 1.4 seconds more and up to 80 MB more when the picture has no clear caption; that is part of the last column. **A picture with a caption takes much longer:** two of them needed 34 and 43 s as a command instead of 10 s. `--keep-text` leaves the step out.
- **The index of larger copies costs time and memory,** also when no larger copy is found. With an index of 39 pictures of about 1000 pixels, five pictures took 15 to 22.1 s as a command and up to 773 MB. Without it they took 5.8 to 9 s and up to 436 MB. A larger index should not cost much more, because only the 16 most similar pictures are compared. We did not measure that.
- **Search.** 0.007 s is for one search. Two searches and one prediction together took 0.04 s.
- **The times jump.** Other programs were running, and the same work took up to a third longer or shorter. Sometimes macOS lets the slow cores run faster, and then everything takes about half the time: one 3D figure needed 5.5 s, and ten minutes later 10.3 s. Read the times as a rough size, not as a promise. Another picture also changes them, above all for 3D. With one of 640 x 640 pixels the detector needed 109 MB.
- **The memory numbers are the high ones.** macOS often keeps memory that a program has already given back. When it is given back at once, the same programs need less, but take the longer times: detector 74, look 194 (without the second look), restore 196 to 264, search 134, transform 224, 3D 296 MB (176 with `--quick`).
- **Large photos need more.** For a phone photo of 4000 x 2633 pixels: detector 165, look 432 (545 as a command with the second look), restore 513, transform 534 and 3D 733 MB (479 with `--quick`). 3D took longest there, 10.5 s. For a photo of 24 megapixels, each as a command: detector 282, look 481 (628 with the second look), transform 442, 3D up to 712 (522 with `--quick`) and restore 909 MB. There too 3D took longest, 12.8 to 14.7 s.
- **3D with an umbrella or balloons** takes longer, because the program looks again for the thing in the hand: for a photo of 12 megapixels 12.9 s and 736 MB as a command, and with `--quick` 6.9 s and 616 MB.
- **A folder for 3D.** 24 pictures took about 4 minutes, 10 s each, and with `--quick` 1 minute, 2.5 s each. 72 pictures took 12 minutes, and with `--quick` 3. The memory does not grow with the number of pictures. It depends on the single pictures: a folder of only 2 already needed 1,075 MB, more than the 72. With `--quick` the highest number was 958 MB, for 12 pictures. When memory was given back at once, 24 pictures needed less than 480 MB in both ways.
- **All programs in one,** as a small website would do it: one upload went through the detector, look with the second look, restore, transform and 3D. With five photos it took 25 to 34 s with the start, 22 to 30 s after that, and up to 1,146 MB. With 3D in the way of `--quick` it took 18 to 19 s with the start, 15 to 16 s after that, and up to 1,013 MB (two photos). When memory was given back at once, both ways needed up to 494 MB, but took longer: up to 35 s with the start and 31 s after that. Captions were not drawn again. Search was not part of it and would come on top.
- **What the teachers' sizes contain.** Similar, tags and collections: the three model files, the detector and SigLIP 2 (1.5 GB). Restore: `restore.pt` and `detail.pt`. Transform: `transform.pt`, Stable Diffusion 2.1, SigLIP 2 and Grounding DINO.

All students without the second look are 110.6 MB together. The second look adds 104.0 MB, and the files for `--best` 1,495 MB.

## Quality

Teacher and student were always scored on the same pictures. For these scores no student learned from a test picture. How the answer keys were made is written in the guides of the large models. "By eye" means that the pictures were looked at one by one. Where judges are named, they saw the pictures without knowing which model had made them. The judges were AI assistants. None of this was a test with a group of people.

Some test pictures are nearly the same as a training picture, such as two shots of one scene. The large models and the first round of some students learned from such training pictures. So we scored the detector, similar pictures, tags, collections and the watermark remover once more without these test pictures. The scores change by about 0.01, or by 1 to 2 points, and the similar pictures by up to 0.03 of 5. The conclusions stay.

| Test | How often it was used for the students |
|---|---|
| Detector, watermark remover, search, transform, 3D figure | once |
| Enlarger | twice |
| Similar pictures | twice |
| Tags, collections | three times |

When a test is used more than once, the last number is a little flattering, because we knew the earlier result when we trained again. Transform and 3D became better after their hidden test, so its numbers belong to the version before. The newest versions were compared on other pictures.

F1, which appears below, is one number for two things: how many answers are right, and how many of the right ones are found. 1 is perfect.

### Detector

| Test pictures | Teacher | Student |
|---|---|---|
| Does the picture contain 奶蛙? F1, 909 pictures | 0.965 | **0.973** |
| Finding each 奶蛙, normal pictures, F1 | 0.942 | **0.940** |
| The same, hard scenes | 0.995 | **0.996** |
| The same, animals | 0.944 | **0.957** |
| 奶龙 called 奶蛙 in the hard scenes | 0 of 425 | **0 of 425** |
| Pictures sent to a person | 96 of 909 | **60 of 909** |
| Wrongly accepted / wrongly refused without asking | 7 / 1 | **6 / 3** |

The two are equal: the difference in the first line is within chance.

**What is weaker**

- **It is stricter.** It overlooks 9 of 383 pictures with 奶蛙, the teacher 2. In return it wrongly sees 奶蛙 in 12 of 526 other pictures, the teacher in 26.
- **It misses more single figures** in normal pictures: 24 of 257, the teacher 14.

### Similar pictures

| 135 test pictures | Teacher | First student | Student |
|---|---|---|---|
| Right among the first 5 suggestions | 2.82 | 2.41 | **2.71** |
| All 5 right | 32% | 24% | **30%** |

Guide 2 has slightly other numbers for the large model: 2.7 of 5 and 30%. For this comparison it was trained once more without the test pictures, and two trainings never give exactly the same.

**What is weaker:** a little less exact than the teacher. This was the second use of the test.

### Tags

| 135 test pictures | Teacher | Small network alone | With the second look |
|---|---|---|---|
| Given tags that are right | 91.4% (181 of 198) | 88.5% (162 of 183) | **91.7%** (176 of 192) |
| Fitting tags it finds | 51.6% | 46.2% | **50.1%** |
| Names it gives that are right (7 are there) | 6 of 6 | 4 of 5 | 4 of 5 |

With the second look the tags are about as good as the teacher's: as many are right, and slightly fewer are found. These numbers come from the version before this one, see [the newest version](#the-newest-version-of-tags-and-collections).

**What is weaker**

- **Names of brands that are printed on a picture are not read.** In a test with names written on 300 pictures, the teacher found 48 and the student none.
- **Without the second look** it gives fewer tags, and a few more of them are wrong.
- **It finds fewer names** of artworks, characters and brands: 4 of 7, the teacher 6. One of the five names it gave was wrong.
- **The hidden test was used three times.** The first student had 87.4% right and 51.3% found, the second one 86.3% and 57.5%. Then came the numbers above, with stricter limits. So the last ones are a little flattering.

### Collections

| 135 test pictures | Teacher | Small network alone | With the second look |
|---|---|---|---|
| F1, all pictures | **0.933** (126 right) | 0.867 (117 right) | **0.889** (120 right) |
| Average F1 of the collections | 0.936 | 0.827 | 0.873 |
| It is sure of its title | 85% | 47% | 62% |
| Sure titles that are right | 110 of 115 | 60 of 63 | 81 of 84 |

**What is weaker**

- **The student is weaker than its teacher here, and our goal of 0.9 was not reached.** For that, 122 of the 135 pictures would have to be right, and 120 are. 6 pictures are right only with the teacher and none only with the student, so the difference is probably not luck.
- **The hidden test was used three times:** 0.807 for the first student, 0.867 for the second, 0.889 for the second with the second look. So the last number is a little flattering. This test must not be used for this student again.
- **These are the numbers of the version before this one.** It asked the second look only about 53% of the pictures. The test is used up, so the newest version has no number here.
- **The gain from the second look may be luck.** It made 8 pictures right and 5 wrong. On 84 other pictures it brought nothing.
- **At work it can be a little lower.** These numbers use the boxes of the large detector. With the boxes of the student's own detector, the small network alone got 0.844 instead of 0.867.
- **It is unsure more often.** Look at the `unsure` lists first. When it is sure, it is as reliable as the teacher.

### The newest version of tags and collections

Since 31 December the second look is asked about every picture. This was tested in another way: the 576 pictures that are not in the hidden test were divided into five parts. For each part, teacher and student were trained again without it, and then judged on it. The student worked as it does for you, with its own detector.

| 576 pictures | Teacher | Version before | Newest version |
|---|---|---|---|
| Collections that are right | 535 | 534 | **535** |
| Same collection as the teacher | – | 92.4% | **95.0%** |
| Given tags that are right | 95.1% | 95.2% | **94.9%** |
| Fitting tags it finds | 55.9% | 53.3% | **55.9%** |
| It is sure of its collection | 87% | 70% | **76%** |
| Sure collections that are right | 96% | 98.5% | **98.6%** |

- **Here the student is as good as the teacher.** The tags became better, and that is not luck. The collections were level before too.
- **It does not prove that the gap of the hidden test is gone.** We chose between several rules with the same 576 pictures. The small network had also seen most of these pictures before, without their tags and collections. Only 84 were new to it, and of these the newest version had 73 right and the teacher 74.
- **On 160 new pictures** without known answers it named the teacher's collection 148 times, the version before 134 times. Most of these are animals and things that our transform model had turned into 奶蛙.
- **Some tags lose,** such as 表情 and 星夜漫步与池塘. Most of them have only few pictures.

### Restore

**Removing watermarks**

| Test | Before | Teacher | Student |
|---|---|---|---|
| 207 drawn watermarks, the marked part, in dB (higher is closer to the clean picture) | 17.2 | 29.7 | **30.1** |
| 99 pictures with a real watermark: a text reader can still read it | 51 | 1 | **3** |
| 207 pictures without a watermark: more than 0.05% of the picture was changed | – | 40 | **28** |
| – the worst one of them | – | 4.3% | **1.5%** |

The first line is within chance: the two are equal. Guide 5 has slightly other numbers for the real watermarks (50 before, none after), in which the large model was counted at another time. We do not know why they differ.

**Enlarging 4 times,** 45 sharp pictures that were made small and damaged, in dB:

| Damage | Real-ESRGAN x4plus | Teacher without the detail step | First student | Student |
|---|---|---|---|---|
| Shrunk and saved | 29.1 | **31.4** | 30.5 | 31.2 |
| The same, but stronger | 27.5 | 28.7 | 28.4 | **28.9** |
| Enlarged and saved twice before | 27.4 | **28.9** | 28.3 | 28.8 |

For the stronger damage, guide 5 has higher numbers (28.3 and 30.2 dB for the first two). Here all of them were measured again with one program. We do not know why they differ.

On the first 10 of these pictures the whole teacher, with its detail step, got 31.6, 29.3 and 29.2 dB, and the student 31.8, 29.1 and 28.7 dB.

**What is weaker**

- **A little softer.** Busy backgrounds and thin lines lose detail. The score for how alike two pictures look to a network (lower is better) is 0.247, 0.257 and 0.264 for the three kinds of damage, against 0.237, 0.251 and 0.256 for the teacher without its detail step. A second score, how much DINOv2 finds the content alike (higher is better), says the same: 0.838, 0.818 and 0.790 for the student, 0.853, 0.829 and 0.809 for the teacher.
- **The enlarger was tested twice.** After the first test it was trained again, and then on the same kinds of damage as in the test. That helps the numbers. Eyes, letters, teeth and hands in 8 real small pictures looked as good as the teacher's.
- **Very pale watermarks stay,** as with the teacher. Three real ones can still be read.
- **It can wipe things that are no watermark:** the keys of a phone or keyboard, a piece of a cord, small print. The teacher makes the same kind of mistake in other places.
- **Real detail from larger copies.** In a short try with 14 pictures, 11 got it. We had made the small copies ourselves, so this was an easy test. We have not compared it with the teacher.

### Search

675 searches that were written for the 135 test pictures, among all 739 paragraphs. Is the exact picture found?

| | First | In the first 5 | In the first 10 |
|---|---|---|---|
| Letters only, no model | 50% | 81% | 87% |
| Teacher | 65% | 88% | 91% |
| **Student** | **68%** | **88%** | **91%** |

For 99% of 1,483 made-up searches such as people would type, it shows exactly the same pictures as the teacher ([guide 6](search.md#predict-what-somebody-is-typing) says who wrote them). For the 675 searches of the test it is 89%. Searches for which both find nothing count as the same. Without them it is about 98% and 82.8%. It had learned from most of the 1,483 searches. The predictions while typing are as good as the teacher's or up to 6 points better, and never more than 1 point worse. Guide 6 has 66% instead of 65% for the large model. For this comparison it was trained once more without the test pictures.

**What is weaker:** nothing that we found. The weak points of the teacher stay: for feelings and slang the exact picture comes first in only 39% of the searches. A new picture still needs [a paragraph and a list](search.md#new-pictures-need-a-paragraph-and-a-list).

### Transform

The network that paints is new since 1 January. It was compared with the one before and with the teacher. Each number is a number of pictures:

| The student's picture is | better | about equal | worse |
|---|---|---|---|
| **28 new real photos:** than that of the painter before, three judges | 18, 16 and 16 | 7, 9 and 8 | 3, 3 and 4 |
| The same photos: than that of the teacher, one judge | 14 (5 clearly) | 5 | 9 (6 clearly) |
| **56 older pictures:** than that of the teacher, one judge | 19 (7 clearly) | 8 | 29 (12 clearly) |

- **The 28 photos** were seen by nobody and by no training before. There were 35. We left out 7, because the teacher's own result had failed our automatic check.
- **The 56 older pictures** are 36 drawn uploads and 20 real photos. No training used them, but we looked at them while we improved the painter.
- **Only the painting was compared.** Both sides got the same cut-out and the same places for the eyes. The teacher had one try for each picture. At work it makes three and keeps the best.

So on new real photos the student is about level with its teacher, and on the older pictures it is still a little weaker. Our goal was at most 4 clearly weaker ones among the 36 drawn uploads. There are 8, so we have still not reached it.

**What is better on the new photos:** it kept lettering and hands better than the teacher, and it made fewer red, orange and green marks. With the six vehicles it was mixed: 3 were better and 2 worse.

**What is weaker**

- **Feathers, fur and hair.** An owl, a chicken and a long-haired cow became much smoother than the teacher's.
- **Fine patterns are kept only partly.** Of spots and stripes about 4 pixels wide, 28% of the teacher's pattern is missing on drawn uploads and 45% on photos (34% and 55% with the painter before). When the teacher itself paints a second time, it is 24% and 37%. Large spots of about 32 pixels are mostly there: 6% and 13% are missing.
- **Small prints, emblems and papers** sometimes stay pale or pinkish. This is worse than with the painter before: in 15 of 110 photos and in 4 of 100 drawn uploads.
- **Feet and thin things melt,** such as paws and the parts of a bicycle. Some edges have a thin light rim.
- **Faces.** Sometimes an eye is missing, or a mouth or a face is invented.
- **Things beside the subject** are sometimes painted yellow: a rock, a bench, a bus.
- **When it finds no subject, it paints the whole picture.**
- **Beside the eyes** the new painter had a fault: the color of the background ran into the head. We repaired it after the comparison. We looked at the result, but it was not compared blind again.

**The hidden test** was used once, for the painter before this one. It is used up, so the new one has no numbers here. It had 101 uploads. 56 of them are the uploads of [guide 7](transform.md#results), and most of those were also used to choose the teacher's settings. Only 30 are real photos. The teacher could draw each one three times and take the best.

| | Teacher | Student with the painter before |
|---|---|---|
| How sure the detector is that it is 奶蛙, on average | 0.76 | 0.76 |
| Detector at least 75% sure | 72% | 77% |
| The forms of the upload are kept (1 is the same) | 0.72 | 0.74 |
| One correct face | 84% | 85% |

These numbers say "equal", but by eye about 15 of the 101 were clearly worse. So do not trust such numbers alone. Both were weak with cars and trains: the detector was at least 75% sure of only 1 of 5.

The student needs no Mac, because a small network finds the subject. This network is still the same. In the hidden test its cut-out covered the same area as the one of macOS to 92.6% on average. In 10 of the 101 pictures it was less than 80%, and in the worst one, an animal, only 26%.

### 3D figure

**From the front, the normal way and `--best` are about as good as the teacher. From the sides and from behind all three ways are weaker:** `--best` comes closest, the normal way is clearly weaker, and `--quick` is the weakest.

**The newest comparison.** Six pictures that no student had learned from and that nobody had used before. Four judges gave marks from 1 to 10. The teacher worked with its normal setting, which makes four attempts and keeps the best. Nobody added a lower body (`--as-it-is`), so the teacher's editor was not used.

| | Front | Side | Behind | Would a visitor like it? |
|---|---|---|---|---|
| Student, `--quick` | 7.0 | 3.3 | 3.3 | 3.2 |
| **Student, normal** | 7.7 | 3.8 | 4.0 | 3.8 |
| **Student, `--best`** | 7.7 | 6.0 | 4.8 | 5.4 |
| Teacher | 7.9 | 7.3 | 6.7 | 7.1 |

- **The normal way was improved a little after this comparison.** It now gives fewer patches with hard edges and keeps more fine detail in front. So its marks belong to the version before. The new version was only looked at, not compared blind. `--quick` and `--best` are unchanged.
- **The order is clear.** Each judge also put the four figures of each picture in order, 24 times in all. The normal way was before `--quick` 24 times, `--best` was before the normal way 23 times, and the teacher was before `--best` 24 times.
- **`--best` against the teacher's quick setting `--fast`:** on ten practice pictures it was nearly as good (side 5.8 against 6.3, behind 5.3 against 5.9, two judges). For two of the ten it was worse than `--quick`.
- **The normal way is not always better than `--quick`.** We compared both by eye for 74 pictures, before the last improvement. The normal way was mostly better, but in 15 pictures it was clearly worse in one place.

**What goes wrong most in the normal way**

- **Things melt together.** From the side, arms, a camera, a book or a chair become one lump with the body. An arm or a leg that the photo hides is missing.
- **The body can be crooked,** flat like a slab, or too thick at the lower back, because the network only guesses the shape of the sides.
- **Smeared edges.** An eye or a thing near the outline is pulled around the side.
- **Patches with hard edges** on the sides and the back. Light and shadow on the same skin become two colors, and patterned clothes become large spots. It is still a common fault: of 13 pictures that had it clearly, 4 are nearly clean since the last improvement, 4 are better, and 5 are as before.
- **A wrong color** on a hidden side is rare. In one picture a yellow head became red behind, like the dress. This one is repaired now, but it can happen with other pictures.
- **Few details behind.** A vest becomes a belt. The thin legs of a bird were clumsy even from the front.
- **Photos taken from the side.** The hidden half gets no eye, no second wing and no second leg.
- **Several figures close together** melt into one. In paintings with many people the cut-out is bad too.
- **Flat and thin things.** Seen from the side, an umbrella is a thick lump that can grow onto the head. A bicycle becomes a dark lump.
- **No second try.** The normal way and `--quick` always give the same figure for the same picture. With another number of processor cores a few of the 100,000 splats can differ; nobody can see that.

**What goes wrong with `--best`**

- **Wrong colors on hidden sides.** This was the usual fault, in five of the six pictures: a blue stain on the back of a vest, white foam that turns yellow, a black lower back.
- **Extra parts** now and then: a twig behind a book, too many fins on a tail.
- **A seam** where the colors of the photo end.
- Another `--seed` gives another try. Each one takes the full time. We did not measure how often that helps.

**In all three ways there is no editor.** The program cannot invent the rest of clothes, a missing side or a hidden half. A drawing stays a drawing, painted on a solid figure.

**Older tests, only for `--quick`.** The hidden test was used once, with 13 pictures, and is used up. Both programs got the same cut-out, so it does not show how well the student cuts out by itself. One of the 13 had been seen before the test, but the student never learned from it.

| 13 test pictures | Teacher | Student, `--quick` |
|---|---|---|
| Front: its outline covers the outline in the photo by | 96.6% | 95.9% |
| Front: how close it is to the photo, in dB (higher is closer) | 21.7 | **30.3** |
| Seen from 8 sides: its outline covers the one of the teacher's figure by | – | 71.5% |

- **The last line says little,** because the teacher invents the other sides differently each time. For five practice pictures the teacher made a second figure. It covered the first one by only 71.9%. On two practice pictures the normal way and `--quick` also got nearly the same numbers, although the judges saw a clear difference.
- **Marks for 50 practice pictures.** One judge gave `--quick` 6.5 of 10 on average. The judge thought that a visitor would like 16 of the 50 figures, and 5 were poor. This judge was milder than the four above. Marks of different judges cannot be compared.

For figures that people will look at for long, use `--best`, or better the large program once, and keep the file. Turn each figure around once before you publish it.

## What was not tested

- **An Intel or AMD processor, Windows, Linux.** We expect the programs to run there, because they use only four common packages. But nobody has tried it, and we do not know the times. We only tried an imitated Intel processor. There the detector's score on practice pictures fell from 0.966 to 0.965, and on a very old kind to 0.963. Calculating in 8 bits brought no clear gain in time there.
- **A real computer with 8 GB.** The two slow cores of the M5 only stand in for one. A real one may also have a slow disk and less free memory.
- **Other versions of the packages.** Everything was run with onnxruntime 1.32, numpy 2.5, pillow 13.0 and opencv-python 5.1. The older onnxruntime 1.22 was tried only with single network files, on the Mac's processor and on the imitated Intel one: detector, look, second look, cut, the painter before this one, and restore (the enlarger in its first version). They open there and give the same or nearly the same numbers, but one look at a picture took up to twice as long. If that matters to you, set `PACKED = ()` in `scripts/student_core.py`: it needs more memory and less time. We have no test of the search, the new painter, the 3D network and the files for `--best` with 1.22.
- **iPhone photos (HEIC)** cannot be opened, as with the large models.
- **Grey PNG files with 16 bits** work in the students. The large models see them as white: save them with 8 bits first.

## How they were trained

A student sees a picture, the teacher's answer to it, and learns to give the same answer. So most of the work is done by the teacher, and few labels are needed. All times are for an Apple M5 with its graphics chip.

| Student | It began as | What it learned from | Training time |
|---|---|---|---|
| Detector | YOLO11s | The labels, and what the teacher sees and answers | First round 6.6 hours, together with a smaller network that is not used. Second round 4.3 hours |
| Look | the first layers of DINOv2-small | First what SigLIP 2 and DINOv2 say about parts of many pictures, then the final answers of the three teachers | 3.5 hours, then 18 minutes for the tested version |
| Second look | not trained | SigLIP 2 with the trained layers of the tag and collection models, made smaller | – |
| Watermark remover | nothing | Watermarks drawn on clean pictures | Three rounds: 1.6, 3.0 and 1.6 hours |
| Enlarger | nothing | 1,200 lessons made by the teacher, then fresh ones with the true picture as the goal | 55 minutes, then 2.2 hours |
| Search | nothing, only the table of words comes from the teacher | Made-up searches, paragraphs, 28,000 words and phrases, and mixtures of them, all answered by the teacher | About 20 minutes |
| `cut` | DINOv2-small and YOLO11s | The cut-outs of macOS, eyes and noses of Grounding DINO, words of SigLIP 2 | 2 hours |
| `paint` | YOLO11s for the first layers | 1,779 results of the teacher | 2.4 hours, then 4.3, then 2.9. Some short trials are not counted |
| 3D | DINOv2-small | 225 figures made by the teacher with its quick setting `--fast`, about 100 seconds each | 1 hour |
| 3D, the last step of the normal way | not trained | A program without a network closes the body and chooses the colors | – |
| 3D, `--best` | not trained | The networks of the large program, stored in 8 bits and partly in 4. They work with a smaller picture and fewer steps | – |

The teacher's quick setting makes mistakes on hidden sides more often, and the 3D student learned from these figures. For the last training the teacher made 107 new ones, and 103 of them are among the 225. Only the program checked them. Nobody has looked at each one, so there may be bad ones among them.

### Train them again

You need PyTorch, `pip install -r requirements.txt transformers`, the large models with everything that their guides ask for, and your own pictures. Some trainings also begin with, or are helped by, `yolo11s.pt` and `yolo11m.pt` (in the project folder) and DINOv2-small (from Hugging Face). The scripts expect our folders, such as `dataset_v15`, and write to `runs/student/`; the names are at the top of each script. The first lines of each script explain all steps.

**For honest test scores** the teachers must not know the test pictures either. So look and search with `--for test` need teachers that were trained again without them: `similar.pt`, `tags.pt`, `collections.pt` and `search.pt` in `runs/student/teachers/`. Train them with the scripts of guides 2, 3, 4 and 6. `--for use` takes the normal ones from `model/`.

Every long step takes `--minutes 30`. It then saves everything after about 30 minutes and ends with the code 75, which means "more to do". The same command goes on. When all is done, it ends with 0. Three commands stop like this even if you do not give a number: `train_student_second.py folds` after 19 minutes, `honest` after 28, and the all-in-one command of the 3D student after 26. `honest` needs about 30 minutes. Give the same command again until it ends with 0.

These commands repeat the steps that made the installed files. What they cannot repeat is written below. Do not move the project folder between two steps: the lists contain full paths, and look then leaves out most pictures without a message.

```bash
# detector
python scripts/train_student_detect.py start
python scripts/train_student_detect.py train --students s
python scripts/student_detect_pictures.py copies        # which training pictures are too like a test picture?
python scripts/student_detect_pictures.py make          # more pictures for the second round
python scripts/train_student_detect.py weigh round2     # what the student gets wrong is shown more often
python scripts/train_student_detect.py train --students s --start train --name round2 --list round2 --sizes 512 --exam-size 512 --mosaic .5 --wear .1 --lr 3e-4 --steps 20000 --exam 1000
python scripts/train_student_detect.py finish --runs train,round2 --students s
python scripts/student_eight_detect.py make runs/student/detect/round2/s_best.pt runs/student/light/detect/detect_eight.onnx      # it now calculates in 8 bits
python scripts/student_eight_detect.py score runs/student/light/detect/detect_eight.onnx      # chooses its limits
cp runs/student/light/detect/detect_eight.onnx model/student/detect.onnx
cp runs/student/light/detect/detect_eight.settings.json model/student/detect.json

# similar pictures, tags and collections. "test" gives the scores, "use" is the one to install
python scripts/train_student_transform.py uploads       # painted uploads, look learns from them too
python scripts/train_student_look.py all --for test --name second --merge 9 --also runs/student/transform/uploads
python scripts/train_student_look.py score --for test --name second --split val
python scripts/train_student_look.py all --for use --name second --merge 9 --also runs/student/transform/uploads

# the second look. NEW is a folder of yours
python scripts/train_student_second.py folds collections
python scripts/train_student_second.py honest
python scripts/train_student_second.py work             # asks each picture about itself with networks that never learned from it
python scripts/train_student_second.py make NEW/second.onnx
cp runs/student/look/use_second/look.onnx runs/student/look/use_second/look.npz NEW
python scripts/train_student_second.py rules NEW        # how are both answers joined? Then copy the four files from NEW to model/student

# restore: three rounds for the watermark remover, two for the enlarger
python scripts/train_student_restore.py prepare
python scripts/train_student_restore.py lessons
python scripts/train_student_restore.py erase
python scripts/train_student_restore.py erase --name second --second runs/student/restore/erase.pt --batch 8 --steps 40000 --hours 3 --lr 4e-4 --every 1000
# 0.8 of the second training and 0.2 of the first become erase_blend.pt
python -c "import torch; f = 'runs/student/restore/'; a, b = (torch.load(f + n, map_location='cpu')['ema'] for n in ('erase_second.pt', 'erase.pt')); torch.save(dict(ema={k: .8 * v + .2 * b[k] if v.is_floating_point() else v for k, v in a.items()}), f + 'erase_blend.pt')"
python scripts/train_student_restore.py erase --name third --second runs/student/restore/erase_blend.pt --dots --truth .75 --batch 8 --steps 20000 --hours 1.6 --lr 2.5e-4 --every 1000
python scripts/train_student_restore.py export --parts erase --name third --install
python scripts/train_student_restore.py grow
python scripts/train_student_restore.py grow --name second --second runs/student/restore/grow.pt --late 2 --steps 60000 --hours 2.2 --every 1000
python scripts/student_eight_restore.py make --grow runs/student/restore/grow_second.pt --to runs/student/restore/eight      # calculates in 8 bits
cp runs/student/restore/eight/restore_grow2.onnx runs/student/restore/eight/restore_grow4.onnx model/student

# search
python scripts/train_student_search.py all --for test
python scripts/train_student_search.py score --for test         # only once, at the end
python scripts/train_student_search.py all --for use

# transform: first the lessons, then the network that finds the subject, then the one that paints
python scripts/train_student_transform.py uploads
python scripts/train_student_transform.py teach
python scripts/train_student_transform.py lessons
python scripts/train_student_cut.py paint --count 800           # more uploads of the hard kind
python scripts/train_student_cut.py marks
python scripts/train_student_cut.py cut --name full --steps 10000 --keep 5
python scripts/train_student_cut.py finish --name full --install
python scripts/train_student_transform.py paint --steps 13000   # a first painter, still hazy. It is not installed
python scripts/train_student_paint.py photos                    # the teacher transforms real photos
python scripts/train_student_paint.py train --name full --pull 3 --lr 4e-4 --steps 9000 --own .02 .25 .5 .75 --every 15
python scripts/train_student_paint.py mix --name full --at 4000 6000 8000 9000       # the average of four moments of the training
python scripts/train_student_paint.py more --name more --install       # four more parts, 2.9 hours. Needs the new cut.onnx in model/student, because the painter learns with its words

# 3D
python scripts/train_student_figure.py pick
python scripts/train_student_figure.py borrow                   # finished figures of splat.py that nobody may learn from: the test
python scripts/train_student_figure.py teach
python scripts/train_student_figure.py all --figures 108 --hours 1     # more figures, the training, and figure.onnx
```

If you train `cut` again later, delete `runs/student/transform_paint2/said.npz` before `more`: it keeps the words of the older one. The scores of `train_student_figure.py` belong to `--quick`, because that is what the network draws. `score OUT --normal` gives those of the normal way.

**What cannot be made again from the repository alone**

- **The pictures and lessons are not included:** the training pictures, the real photos, and everything that the teachers answered, painted or built for the students. The programs say what is missing. With other pictures you get other networks.
- **`paint.onnx`.** `train` did not begin with the first painter, but with a network from four short trials. That network is not in the repository. Without it, the command above begins with the first painter. We tried that only for a few steps, never to the end. The four parts of `more` were four single commands. In one go we tried only a few steps of each.
- **`look.onnx`.** For the installed one, the last step had `--plan runs/student/look/stage2/final_test` too. That is a folder with choices from an extra run: how it looks at the parts of a picture, and the limits for names. Without this option the program takes the choices of the run with `--for test`. They can be a little different.
- **`figure.onnx`.** `all` needs a list of more pictures (`runs/student/figure2/more/list.json`) that were cut out before. We chose and checked them partly by hand, and the list is not in the repository. With `--figures 0` it trains without them. `borrow` looks for our own test pages; give it yours with `--pages`.
- **Some other lists were made by hand too,** for example which photos are good enough and which cut-outs are wrong.
- **A training on a graphics chip never gives exactly the same network twice.**

We wrote the finished files once more from the trained networks that we kept, with the programs in the repository. All came out the same, byte by byte, except two with tiny differences: `look.onnx` and `search.onnx`.

The installed look, second look and search networks learned from all our pictures, test pictures included. Their scores above belong to the same training without the test pictures. The detector, restore, transform and 3D students never learned from a test picture.

## Where the practice pictures came from

- **Our own collection** of 奶蛙 pictures and other pictures, the same as for the large models. It is not in the repository.
- **Made-up scenes and painted uploads.** The detector practised on scenes put together by a program. The uploads for the transform student, such as pigs, people and teapots, were mostly drawn with Stable Diffusion 2.1. The look student and `cut` also saw pictures drawn this way.
- **Real photos from Wikimedia Commons,** a collection of pictures that anybody may use under free licenses. We downloaded 1,442 photos of animals, people, vehicles and things. 899 were good enough: 798 to learn from and 101 only for checking.
  - `cut` learned from the 798.
  - For `paint`, the large model turned 789 of them into 奶蛙. 687 paintings, whole pictures and close-ups, were good enough to learn from.
  - Four of the new 3D figures were made from such results.
  - Of the 798 photos, 485 have the license CC BY-SA in one of its versions, 187 CC BY and 57 CC0. 56 are in the public domain. The other 13 have another free license: the Free Art License, the GNU licenses GFDL and GPL, CC SA 1.0, two open licenses of public offices, "attribution only" or "no restrictions".
  - We have a list with the page and the license of every photo. That page names the author. **The list is not published yet.** The photos themselves are not in the repository.
- **Not quite clean.** The watermark remover should learn only from pictures without a watermark. Later we found 8 training pictures with a real watermark, a rest of one or the name of a photographer. The remover learned from all 8, the first round of the enlarger from some, and the large model too. The second round of the enlarger left them out. None of the 8 is among the test pictures.

## Licenses

A student keeps the conditions of its teacher, and of the networks that it began as. [The front page](../README.md#contributing-and-license) has more about the teachers.

| File | What applies | Why |
|---|---|---|
| `detect.onnx` | AGPL-3.0 | It began as Ultralytics YOLO11s |
| `look.onnx` | Apache-2.0 | It began as DINOv2-small and learned from models that are made of SigLIP 2 and DINOv2 |
| `second.onnx` | Apache-2.0 | It is a changed, smaller copy of SigLIP 2 with our trained layers |
| `restore_erase.onnx` | MIT, the license of this project | It and its teacher were trained from nothing |
| `restore_grow2.onnx`, `restore_grow4.onnx` | BSD 3-Clause, CreativeML OpenRAIL++-M **and** Apache-2.0 | They learned from `restore.pt` (Real-ESRGAN) and `detail.pt` (Stable Diffusion 2.1 and OSEDiff) |
| `search.onnx` | Apache-2.0 | It learned from `search.pt` (SciBERT and SigLIP 2) |
| `cut.onnx` | AGPL-3.0 and Apache-2.0 | It contains layers of YOLO11s and of DINOv2-small |
| `paint.onnx` | CreativeML OpenRAIL++-M **and** AGPL-3.0 | It learned from `transform.pt` (Stable Diffusion 2.1), and it contains layers of YOLO11s. DINOv2 (Apache-2.0) helped in the training, but is not in the file |
| `figure.onnx` | Apache-2.0, and read the DINOv3 license | It began as DINOv2-small and learned from figures of Idol, which contains DINOv3 |
| The files for `--best` | Apache-2.0, and for `dino_48_768.onnx` the DINOv3 license | They are the networks of the large program in a smaller form: Idol, Idol Turbo, the FLUX.2 VAE and DINOv3 |

- **CreativeML OpenRAIL++-M forbids some uses.** It also counts a network as a derivative when it learned from the results of Stable Diffusion in order to do similar work. So the forbidden uses hold for the enlarger and the painter of the transform student as well. `look`, `cut` and the 3D network do other work, but some of their practice pictures were drawn with Stable Diffusion. Whether the license reaches them is not clear to us. Whoever passes the files on must pass the license on too: [`model/detail_LICENSE.txt`](../model/detail_LICENSE.txt), [`model/transform_LICENSE.txt`](../model/transform_LICENSE.txt), and for Real-ESRGAN [`model/restore_LICENSE.txt`](../model/restore_LICENSE.txt). These files name only the large models. We apply them to `restore_grow2.onnx`, `restore_grow4.onnx` and `paint.onnx` too. Note the change: these are new, small networks that learned from the results of the large ones.
- **AGPL-3.0 has its own conditions,** also for use on a website. Look, transform and 3D need `detect.onnx` or contain layers of YOLO11s, so this matters for them too.
- **`paint.onnx` has a problem that we have not solved.** AGPL-3.0 allows no further restrictions, and OpenRAIL++-M asks for some. It is not clear to us how to follow both. Ask somebody who knows the law before you use it in a product.
- **DINOv3** allows use in products, but not for weapons, military or nuclear purposes or espionage. It applies to `dino_48_768.onnx`, which is DINOv3 itself. We do not know whether it also covers `figure.onnx`, which only learned from such figures. To be safe, follow it there too. [`model/splat_LICENSE.txt`](../model/splat_LICENSE.txt) explains it, and the full text is in [`model/student/best_LICENSE.txt`](../model/student/best_LICENSE.txt).
- **Whoever passes the files for `--best` on** must give [`model/student/best_LICENSE.txt`](../model/student/best_LICENSE.txt), which also contains the DINOv3 license, and [`model/splat_LICENSE.txt`](../model/splat_LICENSE.txt) along with them.
- **The Wikimedia photos.** None of them is in the repository. Most of their licenses ask for the author's name, and CC BY-SA also asks to share changed versions in the same way. Whether that reaches a network that learned from the photos (`cut.onnx`, `paint.onnx`, `figure.onnx`) is not clear to us.
- **The full text of Apache-2.0** is in [`model/splat_LICENSE.txt`](../model/splat_LICENSE.txt).
- **The pictures and characters** belong to their owners.
