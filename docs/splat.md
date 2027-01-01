# Guide 8: 奶蛙 in 3D (立体)

[Front page](../README.md) · [Guide 1: detector](detector.md) · [Guide 2: similar pictures](similar.md) · [Guide 3: tags](tags.md) · [Guide 4: collections](collections.md) · [Guide 5: restore](restore.md) · [Guide 6: search](search.md) · [Guide 7: transform](transform.md) · **Guide 8: 3D**

`scripts/splat.py` makes a solid 3D figure out of one 奶蛙 picture. People can turn it around in the browser. The front comes from the picture; the sides and the back are invented.

![Photos on the left, the 3D figures from five sides on the right](../docs_assets/splat_examples.jpg)

We used these six while building it, so they are good cases. [Results](#results) says what happens with any picture.

[Get ready](#get-ready) · [Use it](#use-it) · [Show it on a website](#show-it-on-a-website) · [Use it from Python](#use-it-from-python) · [What can go wrong](#what-can-go-wrong) · [Results](#results) · [How it works](#how-it-works)

## Get ready

You need a Mac with an Apple chip, macOS 14 or newer and Apple's command line tools (`xcode-select --install`), because macOS cuts the figure out of the picture. 16 GB of memory is enough.

Install the project as shown on the [front page](../README.md#install), and then:

```bash
pip install "transformers>=5" safetensors scipy
python scripts/splat.py get
```

The second command downloads the networks (4.5 GB, once) from huggingface.co into `model/splat`. You can stop it and start it again.

**Also get the editor. Many pictures need it:**

```bash
python scripts/splat.py get editor
```

It is another 4.6 GB, plus 1.4 GB of Python packages in a folder of their own. The editor does two things:

- It completes a 奶蛙 that the picture cuts off, with the belly, legs and feet of a real one.
- It turns a drawing into a solid figure first.

Without it, cut figures stay cut, and drawings are skipped.

## Use it

```bash
python scripts/splat.py naiwa.jpg out
```

You get:

- `out/index.html`: one page that shows the figure. Open it with a double click. It works without internet, and you can send it to somebody.
- `out/naiwa.splat`: the figure alone, about 4 MB, for a website.

Drag to turn, scroll or pinch to zoom. One figure takes about 7 minutes on an Apple M5, and 1 to 4 minutes more when the editor is needed.

Give it a folder instead of a picture, and the page shows all of them. Best with up to about 20 pictures at a time, because the page grows by 5 MB for each one.

| Option | What it does |
|---|---|
| `--tries 4` | How many attempts it starts and compares from all sides. Only the best is finished. Each one more takes about a minute |
| `--fast` | One attempt with about half the steps: 1.5 minutes. Hidden sides get mistakes more often |
| `--as-it-is` | Never use the editor |
| `--edit` | Use the editor for every picture |
| `--splats 65536` | How many splats (soft colored dots) the figure is made of. Normally 131,072. Fewer means a smaller file |
| `--seed 1` | Another number invents other sides and another back |
| `--ply` | Also save a `.ply` file, for SuperSplat, Blender with an add-on, and other 3D programs |

A picture that already is see-through around 奶蛙 is used as it is.

## Show it on a website

Copy `scripts/splat_view.js` to the website. It is 25 KB and needs nothing else.

```html
<canvas id="naiwa" style="width: 100%; height: 480px"></canvas>
<script src="splat_view.js"></script>
<script>
  splatView(document.querySelector("#naiwa"), "naiwa.splat")
</script>
```

The figure stands on a soft shadow, and light falls on its real shape, so that it looks solid. It turns slowly until somebody drags it. It stands still from the start for visitors who asked their system for less motion. For your own buttons, keep what `splatView` gives back:

```js
const view = await splatView(canvas, "naiwa.splat", { turning: false })   // stands still from the start
view.look(90, 10)          // the side, from slightly above
view.home()                // the front
view.light = 0             // 0 to 1: how strongly the light shows the shape. 0 shows only the colors of the file. view.shadow works the same way
view.turn(true)            // turn slowly
view.show("other.splat")   // another figure on the same canvas
```

The page can still scroll when the pointer is over the figure: zooming takes two fingers, or a click on the figure and then the wheel, until the pointer leaves the figure. A figure that is scrolled out of view rests. If the figure fills the whole page, add `{ full: true }`. The browser needs WebGL 2, which all current browsers have.

Making a figure takes minutes and a computer with 16 GB, so make the files beforehand and not while a visitor waits.

## Use it from Python

Run this from the `scripts` folder, or add that folder to your Python path:

```python
from splat import Splat, to_splat, around

s = Splat()                                  # load once, then reuse
figure = s("naiwa.jpg")                      # place, size, turn, colour and solidity of every splat
open("naiwa.splat", "wb").write(to_splat(figure))
around(figure).save("sides.jpg")             # eight views in one picture
print(s.fits)                                # how well the front fits to the photo: 0.95 or more is good
print(s.edited)                              # why the editor changed the picture first, or nothing
print(s.refused)                             # why the editor could not help, or nothing
```

## What can go wrong

- **A drawing without the editor is skipped.** The networks would make a flat card out of it. With the editor, it becomes a solid figure first. That figure is a new picture: small details can differ from the drawing.
- **What the editor adds is a guess.** It gives a cut-off 奶蛙 the body of a real one: a long pear shape, thick thighs and brown feet. Somebody in clothes gets more of the same clothes. Where the picture cuts 奶蛙 off, the legs or the other half are invented. Closed eyes sometimes come out as dark ones. `--as-it-is` keeps the picture as it was.
- **A picture without the head is skipped.** The program would have to invent the face, and that is not 奶蛙 anymore. `--as-it-is` tries it anyway.
- **Hard light from one side.** Where the photo is black, the figure is black too, and so is its back.
- **A meme with several pictures, one above the other**, gives only the 奶蛙 that is seen best.
- **Several figures** work when they are about the same size and in full view. Much smaller ones in the background are left out, and so are neighbours that the edge of the picture cuts off.
- **Something hides half of 奶蛙 from the side**, such as a railing: the figure ends there in a flat face. The program notices when the edge of the picture cuts 奶蛙 off, or when its lower part is hidden, but not this.
- **The back is a guess.** On plain 奶蛙 it is mostly right, because the back is just yellow. A costume gets a plausible back, not the true one.
- **A 奶蛙 that holds something or sits in a chair** can stay cut off. When the editor would take away what it holds, or change its hands or its pose, the program does not use the edited figure.
- **A watermark on 奶蛙 lands on the figure.** Remove it first with the [restore model](restore.md).
- **A bad cut-out makes a bad figure.** If parts are missing, cut 奶蛙 out by hand and save it as a PNG that is see-through around it.

**If a side looks wrong, try again with another `--seed`.** The front stays the same, and the rest is invented again. Difficult poses come out better or worse by chance: in our tests the same 奶蛙 got a good foot once and a broken one the next time.

## Results

We took 20 pictures at random that had not been used while building this, and did not change the program while they ran. For ten of them, the version before this one made figures too. Three AI assistants marked the figures from nine sides, strictly, without knowing which version made them. "Clear mistake" means one that every visitor notices when turning the figure:

| | This version, 20 pictures | The version before, 10 of them |
|---|---|---|
| Good from all sides | 3 | 1 |
| A clear mistake, mostly on a side or the back | 15 | 4 |
| Failed | 2 | 5 |
| How solid it looks, from 1 (a flat picture) to 5 (like a vinyl toy) | 4.65 | 3.6 |

So the figures are really solid now, but **most still have one visible mistake somewhere**. The usual ones:

- **Wrong colors on the hidden side:** a white back, a brown spot on the head, a green tint, pink heels (7 pictures).
- **A lower body that the photo hides or cuts off:** crumpled, too thick, or missing (5 pictures).
- **Things around 奶蛙 that grow onto it:** a chair, a table, a ring of light (3 pictures).
- **An eye that is seen from the side only** and comes out pale (1 picture).

Ten of the 20 were made before the last improvements: an empty shell with a second face, two brown caps and a blue ball are gone since then, and a picture without a head is now skipped.

So look at each figure before you publish it. Photos that show the whole 奶蛙 without a costume or furniture work best.

The front fits closely: in 21 figures, its outline covered the outline in the photo by 96 to 99.6%.

**Are the invented sides right?** For 奶蛙 there is no picture from all sides to compare with, but there is one for 奶龙. We gave the program only its front, and compared the rest:

| Seen from | Outlines overlap |
|---|---|
| Front | 97% |
| Back | 89% |
| Half side | 81% |
| Side | 73% |

Head, nose, belly, arms and colors were right from every side. What was missing is the tail and the spikes on the back, which the front does not show.

## How it works

Nothing here was trained by us. The networks are [Idol](https://huggingface.co/speridlabs/idol) by Speri Labs, which makes 3D objects from one picture and already does 奶蛙 well. Our part is everything around them, and that made the difference between a rough figure and a good one:

1. **Cut out.** Our detector finds 奶蛙, and macOS cuts it out. Pale bellies on a white background often got holes; these are found by their color and filled.
2. **Make a small one sharp.** When 奶蛙 has fewer than 640 pixels in the picture, our [restore model](restore.md) makes it 4 times larger first. The green rings around the eyes, the hands and the pattern of the clothes stay those of the photo. Slivers of the background that are left at the outline are cut away, because the networks make whole patches out of them.
3. **Make it brighter.** The networks see every object on black, and dark parts got lost in it. A dark photo is shown to them brighter.
4. **Invent the shape.** 12 careful steps make the shape, then 4 quick steps make the surface ([Idol Turbo](https://huggingface.co/speridlabs/idol-turbo)). In our tests this was as good as 50 careful steps, in a third of the time. Quick steps alone broke the shape.
5. **Compare several attempts.** Every attempt invents other sides. The program stops four of them halfway, looks at each from all sides, and finishes only the best. It counts against an attempt when it is flat or much thinner than the others, when a part floats in the air, when there is haze around it, when it is an empty shell, when a thin rag hangs from it, when it stands on more than two legs, when the sides have colors that the photo does not have, when the color jumps just where the photo ends (such as a brown cap on a yellow head), and when the front does not fit.
6. **Fit it to the photo.** The program finds the camera of the photo, moves the splats a little so that eyes and edges lie where the photo has them, and paints the front with the photo's own colors. A foot or a hand that floats in front of the body slides back until it touches.
7. **Color the back.** The networks make hidden sides too pale or too dark, sometimes white. The program looks at the figure from behind and compares every part with the photo at the same height: the back of the head gets the color of the face, a jacket gets the color of the jacket, and brown feet stay brown. If the skin of the photo goes from yellow to orange, so does the back.
8. **Color what neither side shows.** The strip between front and back is filled from both, so that no line is left. The networks like to put a white or grey patch there. On a 奶蛙 without clothes, the program does not believe such a patch, unless it touches the pale belly of the photo. Eyes, brows, teeth and wings stay.
9. **Clean up.** Haze, the shadow on the ground and splats that stick out of the skin are removed. If the body is open somewhere, the opening is closed.
10. **Light it.** The viewer works out which space the figure fills, and lights that shape with three lamps and soft shadows. Without this, even a good shape looks like a flat picture, because a photo already has its light painted on.

**The editor** is [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) by Black Forest Labs, a network that changes pictures. It runs on the Mac through [mflux](https://github.com/filipstrand/mflux). The program uses it after step 2, for drawings and cut-off pictures:

1. The program finds out where the picture cuts 奶蛙 off. That can also be in the middle of the picture, when the photo stands in a frame.
2. The editor makes a photo of a clean, solid toy with the same face, the same pose and the same gesture, with room for what is missing. The program gives it back the colors of your picture.
3. The program compares the two place by place. When a hand is gone or the pose changed, it tries again. When that does not help either, it holds your picture as it is and lets the editor add only what is missing.
4. If the lower body was missing, it is not the network that decides what it looks like. It does not know 奶蛙, and gave it the legs of any toy. The program puts the lower body of a real 奶蛙 (`model/splat_body.png`) under the part that your picture shows, in its colors, and lets the editor join the two. The face, the arms and the hands are held as they are while it works. A figure in clothes keeps the clothes that the editor made.
5. A result with a third leg or a third arm is thrown away.

| File | What is in it |
|---|---|
| `splat.py` | The command, the cut-out, small pictures, and saving the files |
| `splat_nets.py` | The networks, rewritten to run on a Mac without extra packages |
| `splat_draw.py` | Draws splats on the Mac's GPU, and can learn from a picture |
| `splat_pick.py` | Step 5 |
| `splat_fit.py` | Steps 6 to 9 |
| `splat_solid.py` | The editor, which completes figures, and the colors of the back |
| `splat_view.js`, `splat_view.html` | The viewer with its light, and the page |

**Licenses.** Idol, Idol Turbo, the FLUX.2 VAE and FLUX.2 klein 4B are under Apache-2.0, and mflux is under MIT. DINOv3 by Meta has its own license, which allows use in products but not for weapons, military or nuclear purposes or espionage. The detector that finds 奶蛙 is under AGPL-3.0, see the [front page](../README.md#contributing-and-license). See [`model/splat_LICENSE.txt`](../model/splat_LICENSE.txt).
