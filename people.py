"""Real people reading aloud: public-domain recordings from LibriVox, searchable by word.
people.py search "WORDS" [LANGUAGE]    books and poems that match (spanish by default)
people.py get ITEM                     its chapters
people.py get ITEM CHAPTER NAME        download one chapter and write down every word with its time
people.py find "WORDS" [NAME]          phrases that contain the words, cut at the reader's own pauses, ready for a song
people.py fetch                        download every recording listed in people/ again"""
import glob, json, os, re, subprocess, sys, unicodedata, urllib.parse, urllib.request

AR = "https://archive.org/"
plain = lambda t: re.sub(r"[^a-z0-9 ]", "", unicodedata.normalize("NFD", t.lower()).encode("ascii", "ignore").decode())


def web(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "music-tool"}), timeout=60) as r: return r.read()


def free(url): return any(k in (url or "") for k in ("publicdomain/mark", "publicdomain/zero", "licenses/publicdomain"))


def search(words, lang="spanish"):
    q = f"collection:librivoxaudio AND language:({lang} OR {lang[:3]}) AND ({words})"
    d = json.loads(web(AR + "advancedsearch.php?" + urllib.parse.urlencode([("q", q), ("rows", 30), ("output", "json"), ("sort[]", "downloads desc")] + [("fl[]", k) for k in ("identifier", "title", "creator", "licenseurl")])))
    for x in d["response"]["docs"]:
        if free(x.get("licenseurl")): print(f"{x['identifier']}: {x.get('title')}, {x.get('creator', '')}")


def get(item, chapter=None, name=None):
    if not re.fullmatch(r"[\w.-]+", item): raise ValueError("bad item name")
    d = json.loads(web(AR + "metadata/" + item)); m = d.get("metadata") or {}
    if not free(m.get("licenseurl")): raise ValueError("that item is not marked as public domain, so it stays out")
    fs = sorted((f for f in d["files"] if f["name"].endswith("_128kb.mp3")), key=lambda f: f["name"]) or sorted((f for f in d["files"] if f["name"].endswith(".mp3") and "64kb" not in f["name"]), key=lambda f: f["name"])
    if not chapter:
        for i, f in enumerate(fs, 1): print(f"{i}: {f.get('title', f['name'])}")
        return
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", name or ""): raise ValueError("people get ITEM CHAPTER NAME (small letters, numbers and dashes)")
    f = fs[int(chapter) - 1]; text = re.sub(r"<[^>]+>", " ", str(m.get("description", ""))); by = re.search(r"[Rr]ead (?:in \w+ )?by (\S[^.<\n]*?)(?:\s{2,}|[.<\n]|$)", text)
    json.dump(dict(url=AR + "download/" + item + "/" + urllib.parse.quote(f["name"]), page=AR + "details/" + item, title=m.get("title"), chapter=f.get("title"), reader=(by[1].strip()[:80] if by else "see page"), licence=m["licenseurl"]), open(f"people/{name}.json", "w"), ensure_ascii=False, indent=1)
    audio(name); import voice; r = voice.words(name)
    print(f"{name}: {r['seconds']:.0f}s, {len(r['words'])} words\n{r['text']}")


def audio(name):
    out = f"people/{name}.wav"
    if os.path.exists(out): return
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "-", "-ac", "1", "-ar", "44100", "-f", "wav", out + ".part"], input=web(json.load(open(f"people/{name}.json"))["url"]), capture_output=True)
    if p.returncode: raise ValueError(p.stderr.decode())
    os.replace(out + ".part", out)


def phrases(name):
    """Split at the pauses the reader made."""
    w = json.load(open(f"people/{name}.json")).get("words", []); out, cur = [], []
    for i, x in enumerate(w):
        cur.append(x)
        if i + 1 == len(w) or w[i + 1]["at"] - x.get("end", x["at"]) > .3: out.append(cur); cur = []
    return out


def find(words, name=None):
    import numpy as np, soundfile as sf, voice
    k = plain(words).split(); n = 0; os.makedirs("sounds/lab", exist_ok=True)
    for f in glob.glob("sounds/lab/p*-v1-1.wav"): os.remove(f)
    for f in sorted(glob.glob("people/*.json")):
        t = os.path.basename(f)[:-5]
        if name and t != name: continue
        for ph in phrases(t):
            s = " ".join(x["word"] for x in ph)
            if n == 24 or not all(any(b.startswith(a) for b in plain(s).split()) for a in k): continue
            n += 1; a, b = max(0, ph[0]["at"] - .15), ph[-1].get("end", ph[-1]["at"] + .6) + .2; audio(t); x = voice.load_take(t)[int(a * 44100):int(b * 44100)].copy()
            e = min(len(x) // 4, 2000); x[:200] *= np.linspace(0, 1, 200); x[-e:] *= np.linspace(1, 0, e); sf.write(f"sounds/lab/p{n}-v1-1.wav", x / (np.abs(x).max() + 1e-9) * .85, 44100, subtype="PCM_16")
            print(f"{n}. {s}\n   voice NAME take={t} from={a:.2f} to={b:.2f} |    words at " + " ".join(f"{x['word']}={x['at']:.2f}" for x in ph))
    if not n: raise ValueError(f"nobody says '{words}' in people/. Try people search")


def fetch():
    for f in sorted(glob.glob("people/*.json")): audio(os.path.basename(f)[:-5])
    print(f"{len(glob.glob('people/*.wav'))} readings ready")


if __name__ == "__main__":
    try: {"search": search, "get": get, "find": find, "fetch": fetch}[sys.argv[1]](*sys.argv[2:])
    except (ValueError, TypeError, KeyError, IndexError, OSError) as e: print(e, file=sys.stderr); sys.exit(1)
