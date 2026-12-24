"""Download lookalike-animal photos from Wikimedia Commons, with source and licence of each.

usage: fetch_animals.py OUTDIR PER_ANIMAL [LIST.json]
LIST.json replaces the animal list: {"name": ["Commons category" or "search:words", ...]}
"""
import io, json, random, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
from PIL import Image

out, per = Path(sys.argv[1]), int(sys.argv[2]); (out / "img").mkdir(parents=True, exist_ok=True)
# animal -> Commons categories, tried in order
ANIMALS = {
    "tree frog": ["Hyla arborea", "Litoria caerulea", "Agalychnis callidryas"], "golden frog": ["Phyllobates terribilis"],
    "bullfrog": ["Lithobates catesbeianus", "Pyxicephalus adspersus"], "toad": ["Bufo bufo"],
    "seal": ["Phoca vitulina", "Halichoerus grypus", "Pusa hispida"], "sea lion": ["Zalophus californianus", "Zalophus wollebaeki"],
    "beluga whale": ["Delphinapterus leucas"], "manatee": ["Trichechus manatus"], "walrus": ["Odobenus rosmarus"],
    "duckling": ["Ducklings"], "yellow chick": ["Chicks of Gallus gallus domesticus", "Chicks"], "goose": ["Domestic geese", "Anser anser domesticus"],
    "canary bird": ["Serinus canaria"], "rubber duck": ["Rubber ducks"], "calf": ["Calves (cattle)", "Calves"], "cow": ["Holstein cattle", "Cattle heads"],
    "hippopotamus": ["Hippopotamus amphibius"], "piglet": ["Piglets"], "axolotl": ["Ambystoma mexicanum"], "salamander": ["Salamandra salamandra"],
    "gecko": ["Eublepharis macularius", "Phelsuma"], "bearded dragon": ["Pogona vitticeps"], "tortoise": ["Testudo hermanni"],
    "yellow labrador": ["Yellow Labrador Retriever", "Labrador Retriever"], "shiba inu": ["Shiba Inu"], "capybara": ["Hydrochoerus hydrochaeris"],
    "otter": ["Lutra lutra", "Aonyx cinereus"], "penguin": ["Aptenodytes patagonicus"], "plush toy": ["Stuffed animals", "Teddy bears"],
    "animal mascot costume": ["Animal mascots", "Mascot costumes"], "frog statue": ["Sculptures of frogs"],
}

if len(sys.argv) > 3: ANIMALS = json.load(open(sys.argv[3]))


def get(url):
    """One polite request: 2 s between calls, and wait as long as the server asks when it says 429."""
    for _ in range(4):
        time.sleep(2)
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0 (research script)"}), timeout=40).read()
        except urllib.error.HTTPError as e:
            err = e
            if e.code != 429: break
            wait = e.headers.get("Retry-After", "60"); time.sleep(min(int(wait) if wait.isdigit() else 60, 300))
        except Exception as e:
            err = e
    print("failed", url[:90], err, flush=True)


rec = json.load(open(out / "animals.json")) if (out / "animals.json").exists() else []   # resume
seen = {r["title"] for r in rec}
for a, cats in ANIMALS.items():
  n = sum(r["animal"] == a for r in rec)
  for cat in cats:
    if n >= per: break
    q = dict(action="query", format="json", generator="categorymembers", gcmtitle="Category:" + cat, gcmtype="file", gcmlimit=per * 3,
             prop="imageinfo", iiprop="url|extmetadata|mime", iiurlwidth=800)
    if cat.startswith("search:"):
        q = {k: v for k, v in q.items() if not k.startswith("gcm")} | dict(generator="search", gsrsearch=cat[7:], gsrnamespace=6, gsrlimit=min(per * 3, 50))
    for _ in range(3):
        r = json.loads(get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(q)) or b"{}")
        if "error" not in r: break
        print(a, r["error"]["code"], flush=True); time.sleep(30)
    pages = sorted(r.get("query", {}).get("pages", {}).values(), key=lambda p: p["title"])
    random.Random(0).shuffle(pages)
    for p in pages:
        if n >= per: break
        ii = p.get("imageinfo", [{}])[0]
        if p["title"] in seen or ii.get("mime") not in ("image/jpeg", "image/png") or "thumburl" not in ii: continue
        seen.add(p["title"]); b = get(ii["thumburl"])
        try: im = Image.open(io.BytesIO(b)).convert("RGB")
        except Exception: continue
        if min(im.size) < 250: continue
        im.thumbnail((960, 960)); name = f"animal_{len(rec):04d}.jpg"; im.save(out / "img" / name, quality=92); n += 1
        rec.append(dict(name=name, animal=a, title=p["title"], page=ii.get("descriptionurl"),
                        licence=ii.get("extmetadata", {}).get("LicenseShortName", {}).get("value")))
    print(a, cat, n, flush=True)
    json.dump(rec, open(out / "animals.json", "w"), ensure_ascii=False, indent=0)
