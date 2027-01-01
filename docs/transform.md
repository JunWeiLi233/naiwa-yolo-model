# Guide 7: turn anything into 奶蛙 (变身)

[Front page](../README.md) · [Guide 1: detector](detector.md) · [Guide 2: similar pictures](similar.md) · [Guide 3: tags](tags.md) · [Guide 4: collections](collections.md) · [Guide 5: restore](restore.md) · [Guide 6: search](search.md) · **Guide 7: transform** · [Guide 8: 3D](splat.md)

`model/transform.pt` changes the subject of a picture into 奶蛙: a pig, a hippo, a chef, a kettle. The subject keeps its own form, and the rest of the picture stays.

![Animals, a chef and things, and what became of them](../docs_assets/transform_examples.jpg)

[Get ready](#get-ready) · [Use it](#use-it) · [Use it from Python](#use-it-from-python) · [What can go wrong](#what-can-go-wrong) · [Results](#results) · [Train your own](#train-your-own) · [How the model works](#how-the-model-works)

## Get ready

You need a Mac with macOS 14 or newer and Apple's command line tools (`xcode-select --install`), because macOS finds the subject of the picture. About 16 GB of memory is best.

1. Install the project as shown on the [front page](../README.md#install), and then:

   ```bash
   pip install transformers safetensors
   ```

   The first run also downloads two helpers: SigLIP 2 (1.5 GB, says what the picture shows) and Grounding DINO (700 MB, finds eyes and noses).

2. Get [Stable Diffusion 2.1 base](https://huggingface.co/sd2-community/stable-diffusion-2-1-base) (about 2.6 GB): the folders `unet`, `vae`, `text_encoder` and `tokenizer`, with the `fp16.safetensors` files. Put them in `runs/restore/sd21`, or give their folder with `--sd`. License: CreativeML OpenRAIL++-M, which forbids some uses.

## Use it

```bash
python scripts/transform.py pig.jpg out
```

The result is `out/pig.png`, as large as the upload (at most 2,048 pixels wide or high). A folder works too.

| The upload shows | What you get |
|---|---|
| An animal | The same animal in 奶蛙's skin, with 奶蛙's eyes where its own eyes were |
| A thing | The same thing in yellow, with a face on its largest smooth part |
| A person | 奶蛙 in that person's clothes: a big smooth head and yellow skin |

| Option | Meaning |
|---|---|
| `--face` | `smile`, `laugh`, `cry`, `angry` or `surprised`. The normal one is `smile`; we have not checked the others with this version |
| `--tries 3` | Draw this many and keep the best |
| `--seed 1` | Another number gives other results |
| `--what pig` | What the picture shows, if the program guesses wrong |
| `--keep 0.8` | 0 to 1: how much the words speak of that thing. Normally 0.8 for animals and 0.5 for things |
| `--free 0.75` | 0 to 1: how freely to draw. Low is nearly the upload painted yellow. High is more like 奶蛙, but the form can change |

An upload takes about 25 seconds on an Apple M5.

## Use it from Python

Run this from the `scripts` folder, or add that folder to your Python path:

```python
from transform import Transform

t = Transform()                        # load once, then reuse
pictures = t("pig.jpg", tries=3)       # a list of 3 PIL pictures, not sorted
```

## What can go wrong

- **No face in the picture.** A close-up of a calf's muzzle became a yellow shape that nobody would recognise.
- **Many animals at once** melt into one. The model is made for one subject.
- **Tusks, beaks and small mouths** can come out muddled.
- **Strong spots and stripes** sometimes stay as a pattern.
- **A face on a car** can touch the windows.
- **People get a bigger head** than they had, on purpose: a human face in yellow looks creepy. Long hair below the head stays.

## Results

Looked at one by one, with the original beside the result:

| Uploads | Makes sense by eye | Detector at least 75% sure of 奶蛙 |
|---|---|---|
| 44 that we looked at while choosing the settings | 43 (not: a capybara, hard to recognise) | 38 |
| 12 more, drawn once with the finished program | 9 (not: a calf's muzzle, ducklings in a cage, a walrus with muddled tusks) | 8 |

- **An AI assistant judged this by looking at the pictures**, not a group of people, and "makes sense" is not the same as beautiful.
- **The 12 are not all new.** One of them, a woman, was also used to choose the settings, and some were used to train an earlier version of the model.
- **Most uploads are not photos.** They are photo-like pictures made with Stable Diffusion, among them every pig, because we had no pig photos. 15 of the 56 are real photos.
- **The detector is a second opinion only.** It is unsure about a taxi, a piano, a giraffe, a crocodile, a parrot and a sofa that look fine.
- After the 44, we softened the nostrils and added a check for green rings in wrong places. Only 8 of the 44 were drawn again after the first change, and one after the second.

## Train your own

```bash
cd scripts
python transform_data.py lists.json SD_FOLDER data.pt --preview sheet.jpg    # look at the sheet first
python train_transform.py data.pt SD_FOLDER ../model/transform.pt --steps 7000
```

- `lists.json` is `{"train": [pictures without watermark], "sharp": [the sharp ones among them]}`.
- `data/transform_kinds.json` names the pictures where 奶蛙 already is an animal or a thing. `data/transform_marks.json` says where the cream belly and the grey hands can be seen, and `null` leaves a picture out.
- **We did not train ours exactly like this.** It began with an older version (about 7 hours, with another kind of hint), and then learned 4,000 steps with these commands and `--start older.pt --lr 1e-4`, in 2.4 hours on an Apple M5. Training from nothing with the new hint is not tested.

## How the model works

- **It is Stable Diffusion 2.1 with 23 million added weights** (LoRA, and a new input). Only the added weights are in `transform.pt`.
- **It sees the true forms.** The subject is shown to it in grey: legs, ears, snout and folds stay sharp, while color, fur and spots are taken out. In training we added made-up fur and spots to 奶蛙 pictures, so that the model learned to ignore them.
- **The eyes are marked.** Green rings show where eyes belong, and the model learned to draw eyes there. Grounding DINO finds the animal's own eyes. If it is not sure of any, nothing is marked.
- **It begins with the upload painted yellow**, not with pure noise, so a pig that looks left still looks left.
- **It draws the head again, close up.** Small snouts and mouths get lost when the whole animal is drawn at once.
- **It picks the best try:** is it still a pig (SigLIP 2), are the lines still in the same places, is there one face, is there no eye green elsewhere, and does the detector see 奶蛙?
- **The yellow is held back.** Following the words strongly makes it too bright and greenish, so each step gets its average color from the milder version (`match` in `transform.py`).
