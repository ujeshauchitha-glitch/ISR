"""VERITAS real-photo training kit.

    python kit.py check       is this computer ready?
    python kit.py download    about 32 GB; can be stopped and restarted
    python kit.py prepare     sorts the pictures, drops copies and photos with people
    python kit.py train       trains on the graphics card; can be stopped and restarted
    python kit.py test        final exam, writes send_back/
    python kit.py all         everything above, in order

Pictures stay in the "data" folder beside this file (or --data D:/somewhere). Nothing is uploaded."""
import argparse, collections, hashlib, io, json, math, os, random, shutil, struct, sys, time, urllib.error, urllib.request, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
HUB = "https://huggingface.co/"
COCO = dict(url="https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip", size=252907541)
# Generators that are never trained on. EXAM is looked at once, at the end; TUNE only picks between versions.
EXAM = ("flux-2-pro", "seedream-3", "4o-", "recraft-v3", "ideogram-ai/ideogram-4")
TUNE = ("hunyuan-image",)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIDE, SHORT = 384, 440


def share(text) -> float:
    """A fixed number from 0 to 1 for a name, so every run splits the pictures the same way."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 2 ** 32


def manifest():
    with open(os.path.join(HERE, "files.json")) as fh:
        return json.load(fh)


def place(D, f):
    return os.path.join(D, "raw", f["repo"].replace("/", "__") + "__" + f["file"].replace("/", "__"))


# ------------------------------------------------------------------------------------------------ check

def check(D):
    ok = True
    print("Python", sys.version.split()[0])
    try:
        import numpy, PIL, pyarrow, torch
        print("PyTorch", torch.__version__)
        if torch.cuda.is_available():
            g = torch.cuda.get_device_properties(0)
            print(f"Graphics card: {g.name}, {g.total_memory / 2 ** 30:.0f} GB")
        else:
            ok = False
            print("PROBLEM: PyTorch cannot see an NVIDIA graphics card. Training on the processor would take far too long.")
    except ImportError as e:
        ok = False
        print("PROBLEM: missing package:", e.name, "- see step 2 of the guide")
    os.makedirs(D, exist_ok=True)
    have = sum(os.path.getsize(p) for p in (place(D, f) for f in manifest()) if os.path.exists(p))
    need = (sum(f["size"] for f in manifest()) - have) / 1e9 + 15
    free = shutil.disk_usage(D).free / 1e9
    print(f"Disk: {free:.0f} GB free at {os.path.abspath(D)}, about {need:.0f} GB needed")
    if free < need:
        ok = False
        print("PROBLEM: not enough space. Choose another drive with --data")
    print("READY" if ok else "NOT READY")
    return ok


# --------------------------------------------------------------------------------------------- download

def fetch(url, path, size, sha=None):
    """Continues a partial file, then checks its size and fingerprint."""
    if os.path.exists(path) and os.path.getsize(path) == size:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part, tries = path + ".part", 0
    while True:
        at = os.path.getsize(part) if os.path.exists(part) else 0
        if at > size:
            os.remove(part)
            at = 0
        if at < size:
            try:
                q = urllib.request.Request(url, headers={"Range": f"bytes={at}-"} if at else {})
                with urllib.request.urlopen(q, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as fh:
                    while b := r.read(1 << 20):
                        fh.write(b)
                if os.path.getsize(part) > at:
                    tries = 0
            except (OSError, urllib.error.URLError) as e:
                tries += 1
                if tries > 8:
                    raise SystemExit(f"Could not download {url}\n{e}\nRun the same command again to continue.")
                time.sleep(min(60, 3 * 2 ** tries))
            continue
        if sha:
            h = hashlib.sha256()
            with open(part, "rb") as fh:
                while b := fh.read(1 << 22):
                    h.update(b)
            if h.hexdigest() != sha:
                os.remove(part)
                tries += 1
                if tries > 3:
                    raise SystemExit(f"{url} keeps arriving damaged. Please tell the VERITAS team.")
                continue
        os.replace(part, path)
        return


def download(D):
    F = manifest()
    total, done, t0 = sum(f["size"] for f in F), 0, time.time()

    def one(f):
        kind = "" if f["kind"] == "model" else "datasets/"
        old = os.path.exists(place(D, f))
        fetch(f"{HUB}{kind}{f['repo']}/resolve/{f['rev']}/{f['file']}", place(D, f), f["size"], f["sha256"])
        return f["size"], old

    fetch(COCO["url"], os.path.join(D, "raw", "coco_labels.zip"), COCO["size"])
    new = 0
    with ThreadPoolExecutor(4) as ex:
        for n, (size, old) in enumerate(ex.map(one, F), 1):
            done += size
            new += 0 if old else size
            speed = new / (time.time() - t0)
            left = f", about {(total - done) / speed / 60:.0f} min left" if speed > 0 and new else ""
            print(f"file {n} of {len(F)}, {done / 1e9:.1f} of {total / 1e9:.1f} GB{left}", flush=True)
    print("Download complete, every file checked.")


# ---------------------------------------------------------------------------------------------- prepare

def people_in_coco(D):
    ids = set()
    with zipfile.ZipFile(os.path.join(D, "raw", "coco_labels.zip")) as z:
        for part in ("train", "val"):
            with z.open(f"annotations/instances_{part}2017.json") as fh:
                ids |= {a["image_id"] for a in json.load(fh)["annotations"] if a["category_id"] == 1}
    return ids


def split_ai(maker, prompt):
    if maker.startswith(EXAM):
        return "exam"
    if maker.startswith(TUNE):
        return "tune"
    return "exam_known" if share(prompt) < 0.12 else "train"


def split_real(source, name):
    key = "device " + name.split("_")[0] if source == "VISION" else name        # whole phones are held out, not photos
    x = share(key)
    return "exam" if x < 0.2 else "tune" if x < 0.35 else "train"


def keep(raw, path, seed):
    """Same treatment for AI and genuine pictures, so that the file type or size cannot give the answer away."""
    from PIL import Image
    r = random.Random(seed)
    im = Image.open(io.BytesIO(raw))
    im.draft("RGB", (1600, 1600))
    im = im.convert("RGB")
    if min(im.size) < 256:
        return False
    limit = r.randint(440, 1024)
    if min(im.size) > limit:
        k = limit / min(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)),
                       r.choice((Image.BICUBIC, Image.LANCZOS, Image.BILINEAR)), reducing_gap=None)
    n = [min(s, 1024) for s in im.size]
    x, y = (r.randint(0, a - b) for a, b in zip(im.size, n))
    im.crop((x, y, x + n[0], y + n[1])).save(path, "JPEG", quality=r.randint(85, 98), subsampling=r.choice((0, 2)))
    return True


def prepare_one(a):
    D, f, people = a
    import pyarrow.parquet as pq
    name = hashlib.sha256((f["repo"] + f["file"]).encode()).hexdigest()[:12]
    note = os.path.join(D, "pictures", name + ".json")
    if os.path.exists(note):
        return
    folder = os.path.join(D, "pictures", name)
    os.makedirs(folder, exist_ok=True)
    rows, seen = [], set()

    def add(raw, **info):
        h = hashlib.sha256(raw).hexdigest()
        if h in seen:
            return
        seen.add(h)
        p = os.path.join(folder, h[:20] + ".jpg")
        try:
            if keep(raw, p, h):
                rows.append(dict(info, id=h, path=os.path.relpath(p, D).replace("\\", "/")))
        except Exception as e:                                 # one broken picture must not stop the run
            print("skipped a picture:", type(e).__name__, flush=True)

    t = pq.ParquetFile(place(D, f))
    if f["kind"] == "ai" and "image1" not in t.schema_arrow.names:             # OpenFake: one picture per row
        for b in t.iter_batches(16, columns=["prompt", "image", "model", "label"]):
            for x in b.to_pylist():
                if x["label"] == "fake":
                    add(x["image"]["bytes"], label=1, source=x["model"], split=split_ai(x["model"], x["prompt"] or ""))
    elif f["kind"] == "ai":
        for b in t.iter_batches(16, columns=["prompt", "image1", "image2", "model1", "model2"]):
            for x in b.to_pylist():
                for i in "12":
                    add(x["image" + i]["bytes"], label=1, source=x["model" + i], split=split_ai(x["model" + i], x["prompt"]))
    else:
        for b in t.iter_batches(16, columns=["image_name", "image_data", "model_name", "label"]):
            for x in b.to_pylist():
                s, n = x["model_name"], x["image_name"]
                if str(x["label"]) != "0" or s not in ("COCO", "VISION", "LandscapesHQ"):
                    continue
                if s == "COCO" and int(n.split(".")[0].split("_")[-1]) in people:
                    continue
                add(x["image_data"], label=0, source=s, split=split_real(s, n))
    with open(note + ".part", "w") as fh:
        json.dump(rows, fh)
    os.replace(note + ".part", note)


def prepare(D, workers):
    F = [f for f in manifest() if f["kind"] != "model"]
    people = people_in_coco(D)
    with ProcessPoolExecutor(workers) as ex:
        jobs = [(D, f, people if "HFCF" in f["file"] else ()) for f in F]
        for n, _ in enumerate(ex.map(prepare_one, jobs), 1):
            print(f"sorted {n} of {len(F)} files", flush=True)
    L = pictures(D)
    print(f"{len(L)} different pictures:")
    for k, n in sorted(collections.Counter((x["split"], "AI" if x["label"] else "real", x["source"]) for x in L).items()):
        print("  ", *k, n)


def pictures(D):
    out, seen = [], set()
    folder = os.path.join(D, "pictures")
    for n in sorted(os.listdir(folder)):
        if n.endswith(".json"):
            with open(os.path.join(folder, n)) as fh:
                for x in json.load(fh):
                    if x["id"] not in seen:                    # the same picture appears in many comparisons
                        seen.add(x["id"])
                        out.append(x)
    return out


# ------------------------------------------------------------------------------------------------ model

def make_model():
    import torch
    from torch import nn
    import torch.nn.functional as fn

    class Attention(nn.Module):
        def __init__(self, d, heads):
            super().__init__()
            self.heads, self.qkv, self.proj = heads, nn.Linear(d, 3 * d), nn.Linear(d, d)

        def forward(self, x):
            b, n, d = x.shape
            q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            return self.proj(fn.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))

    class Mlp(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

        def forward(self, x):
            return self.fc2(fn.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self, d, heads):
            super().__init__()
            self.norm1, self.attn = nn.LayerNorm(d, eps=1e-6), Attention(d, heads)
            self.norm2, self.mlp = nn.LayerNorm(d, eps=1e-6), Mlp(d)

        def forward(self, x):
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class Detector(nn.Module):
        """ViT-S/16 at 384 px, the layout of OwensLab/commfor-model-384 (MIT licence, Park & Owens, CVPR 2025)."""

        def __init__(self, d=384, depth=12, heads=6):
            super().__init__()
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
            self.pos_embed = nn.Parameter(torch.zeros(1, (SIDE // 16) ** 2 + 1, d))
            self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, d, 16, 16)})
            self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
            self.norm, self.head = nn.LayerNorm(d, eps=1e-6), nn.Linear(d, 1)

        def forward(self, x):
            x = self.patch_embed["proj"](x).flatten(2).transpose(1, 2)
            x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1) + self.pos_embed
            for b in self.blocks:
                x = b(x)
            return self.head(self.norm(x)[:, 0])[:, 0]

    return Detector()


def read_weights(path):
    """A .safetensors file: a length, a JSON header, then plain numbers. No code is run."""
    import numpy as np, torch
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        head = json.loads(fh.read(n))
        body = fh.read()
    out = {}
    for k, v in head.items():
        if k != "__metadata__":
            a, b = v["data_offsets"]
            out[k.removeprefix("vit.")] = torch.from_numpy(np.frombuffer(body[a:b], "<f4").reshape(v["shape"]).copy())
    return out


def start_weights(D):
    return read_weights(place(D, next(f for f in manifest() if f["kind"] == "model")))


# --------------------------------------------------------------------------------------------- pictures

def tensor(im):
    import numpy as np, torch
    a = (np.asarray(im, np.float32) / 255 - np.float32(MEAN)) / np.float32(STD)
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def short_side(im, n):
    from PIL import Image
    k = n / min(im.size)
    return im.resize((max(n, round(im.width * k)), max(n, round(im.height * k))), Image.BILINEAR)


def saved_again(im, quality):
    from PIL import Image
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    b.seek(0)
    return Image.open(b).convert("RGB")


def view_train(im, r):
    from PIL import Image, ImageFilter
    if r.random() < 0.5:                                       # like a re-shared picture: smaller, saved again
        k = r.uniform(0.45, 1)
        im = im.resize((max(200, round(im.width * k)), max(200, round(im.height * k))), r.choice((Image.BILINEAR, Image.BICUBIC, Image.LANCZOS)))
    if r.random() < 0.1:
        im = im.filter(ImageFilter.GaussianBlur(r.uniform(0.2, 1.2)))
    if r.random() < 0.7:
        im = saved_again(im, r.randint(50, 95))
    im = short_side(im, r.randint(SIDE, 560) if r.random() < 0.5 else SHORT)
    x, y = r.randint(0, im.width - SIDE), r.randint(0, im.height - SIDE)
    im = im.crop((x, y, x + SIDE, y + SIDE))
    return im.transpose(Image.FLIP_LEFT_RIGHT) if r.random() < 0.5 else im


def view_test(im, reposted, seed):
    from PIL import Image
    if reposted:
        r = random.Random(seed)
        k = r.uniform(0.5, 0.9)
        im = saved_again(im.resize((max(200, round(im.width * k)), max(200, round(im.height * k))), Image.BICUBIC), r.randint(60, 85))
    im = short_side(im, SHORT)
    x, y = (im.width - SIDE) // 2, (im.height - SIDE) // 2
    return im.crop((x, y, x + SIDE, y + SIDE))


class TrainSet:
    """Half AI, half genuine; every generator and every photo source equally often. Item n is always the same picture."""

    def __init__(self, D, L, n):
        self.D, self.n = D, n
        self.g = [collections.defaultdict(list), collections.defaultdict(list)]
        for x in L:
            self.g[x["label"]][x["source"]].append(x["path"])

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import torch
        from PIL import Image
        r = random.Random(f"train {i}")
        y = i % 2
        p = r.choice(self.g[y][r.choice(sorted(self.g[y]))])
        with Image.open(os.path.join(self.D, p)) as im:
            return tensor(view_train(im.convert("RGB"), r)), torch.tensor(float(y))


class TestSet:
    def __init__(self, D, L, reposted):
        self.D, self.L, self.reposted = D, L, reposted

    def __len__(self):
        return len(self.L)

    def __getitem__(self, i):
        from PIL import Image
        x = self.L[i]
        with Image.open(os.path.join(self.D, x["path"])) as im:
            return tensor(view_test(im.convert("RGB"), self.reposted, x["id"]))


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def score(model, D, L, reposted, workers, batch=32):
    import numpy as np, torch
    dev = device()
    model.eval().to(dev)
    out = []
    with torch.inference_mode(), torch.autocast(dev, torch.float16 if dev == "cuda" else torch.bfloat16, enabled=dev == "cuda"):
        for x in torch.utils.data.DataLoader(TestSet(D, L, reposted), batch, num_workers=workers):
            out.append(model(x.to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def auc(ai, real):
    import numpy as np
    s = np.sort(real)
    return float(((np.searchsorted(s, ai, "left") + np.searchsorted(s, ai, "right")) / 2 / len(s)).mean())


def some(L, per_source):
    """At most this many of each source, always the same ones."""
    g = collections.defaultdict(list)
    for x in sorted(L, key=lambda x: x["id"]):
        g[x["label"], x["source"]].append(x)
    return [x for v in g.values() for x in v[:per_source]]


# ------------------------------------------------------------------------------------------------ train

def train(D, steps, batch, workers):
    import numpy as np, torch
    import torch.nn.functional as fn
    dev = device()
    L = pictures(D)
    model = make_model()
    model.load_state_dict(start_weights(D))
    tune = some([x for x in L if x["split"] == "tune"], 400)
    y = np.array([x["label"] for x in tune])
    save = os.path.join(D, "training.pt")
    s = score(model, D, tune, False, workers)
    first = auc(s[y == 1], s[y == 0])
    print(f"Before training, on a generator nobody trained on: separation {first:.3f} (0.5 = guessing, 1 = perfect)", flush=True)
    if first < 0.6 and steps > 100:
        print("WARNING: that is lower than expected. Please send this line to the VERITAS team before you continue.", flush=True)
    model.to(dev).train()
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([dict(params=body, top=1e-5), dict(params=head, top=1e-4)], lr=1e-5, weight_decay=0.05)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    at = 0
    if os.path.exists(save):
        c = torch.load(save, map_location=dev, weights_only=True)
        if (c["steps"], c["batch"]) == (steps, batch):
            model.load_state_dict(c["model"])
            opt.load_state_dict(c["opt"])
            scaler.load_state_dict(c["scaler"])
            at = c["at"]
            print("Continuing from step", at, flush=True)
    data = TrainSet(D, [x for x in L if x["split"] == "train"], steps * batch)
    rest = torch.utils.data.Subset(data, range(at * batch, steps * batch))
    t0, begin, run = time.time(), at, []
    for x, t in torch.utils.data.DataLoader(rest, batch, num_workers=workers, pin_memory=dev == "cuda"):
        k = min(1, (at + 1) / (0.05 * steps + 1)) * 0.5 * (1 + math.cos(math.pi * at / steps))
        for g in opt.param_groups:
            g["lr"] = g["top"] * k
        with torch.autocast(dev, torch.float16, enabled=dev == "cuda"):
            z = model(x.to(dev, non_blocking=True))
        loss = fn.binary_cross_entropy_with_logits(z.float(), t.to(dev) * 0.96 + 0.02)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        run.append(loss.item())
        at += 1
        if at % 50 == 0 or at == steps:
            print(f"step {at} of {steps}, error {np.mean(run[-50:]):.3f}, about "
                  f"{(time.time() - t0) / (at - begin) * (steps - at) / 60:.0f} min left", flush=True)
        if at % 500 == 0 or at == steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), at=at, steps=steps, batch=batch), save + ".part")
            os.replace(save + ".part", save)
    print("Training finished.")


# ------------------------------------------------------------------------------------------------- test

def test(D, workers):
    """Before, after, and the average of both (often sturdier on new generators). TUNE pictures choose; EXAM pictures judge."""
    import numpy as np, torch
    L = pictures(D)
    old = start_weights(D)
    c = torch.load(os.path.join(D, "training.pt"), map_location="cpu", weights_only=True)
    if c["at"] < c["steps"]:
        raise SystemExit("Training is not finished. Run: python kit.py train")
    new = c["model"]
    versions = {"before": old, "after": new, "average": {k: (old[k] + new[k]) / 2 for k in old}}
    tune, exam = some([x for x in L if x["split"] == "tune"], 1000), some([x for x in L if x["split"].startswith("exam")], 1000)
    ty, ey = (np.array([x["label"] for x in q]) for q in (tune, exam))
    model, report, limits, merit = make_model(), {}, {}, {}
    for v, w in versions.items():
        model.load_state_dict(w)
        s = [score(model, D, tune, r, workers) for r in (False, True)]
        merit[v] = sum(auc(q[ty == 1], q[ty == 0]) for q in s) / 2
        real = np.concatenate([q[ty == 0] for q in s])
        limits[v] = {p: float(np.quantile(real, 1 - p / 100)) for p in (1, 2, 5)}
        report[v] = {}
        for r, name in ((False, "direct"), (True, "reposted")):
            e = score(model, D, exam, r, workers)
            res = {"separation": round(auc(e[ey == 1], e[ey == 0]), 4)}
            for p, lim in limits[v].items():
                g = collections.defaultdict(list)
                for x, hit in zip(exam, e > lim):
                    g[("real: " if not x["label"] else "new AI: " if x["split"] == "exam" else "known AI: ") + x["source"]].append(hit)
                res[f"flagged at a {p}% limit"] = {k: f"{np.mean(h):.1%} of {len(h)}" for k, h in sorted(g.items())}
            report[v][name] = res
        print(v, "done", flush=True)
    best = max(merit, key=merit.get)
    out = os.path.join(HERE, "send_back")
    os.makedirs(out, exist_ok=True)
    torch.save({k: t.half() for k, t in versions[best].items()}, os.path.join(out, "veritas_real.pt"))
    counts = {" / ".join(map(str, k)): n for k, n in sorted(collections.Counter((x["split"], x["source"]) for x in L).items())}
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(dict(chosen=best, chosen_on=merit, limits=limits, steps=c["steps"], batch=c["batch"], pictures=counts, exam=report), fh, indent=1)
    r = report[best]
    print(f"\nChosen version: {best}\nPictures flagged as AI, with the limit set so that about 2% of genuine photos are flagged by mistake:")
    for k in r["direct"]["flagged at a 2% limit"]:
        print(f"  {k:40s} direct {r['direct']['flagged at a 2% limit'][k]:>16s}   reposted {r['reposted']['flagged at a 2% limit'][k]:>16s}")
    print("\nPlease send back the folder", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "download", "prepare", "train", "test", "all"])
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="folder for the pictures (about 50 GB)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16, help="use 8 if the graphics card runs out of memory")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    a = ap.parse_args()
    if a.what in ("check", "all") and not check(a.data) and a.what == "all":
        raise SystemExit(1)
    if a.what in ("download", "all"):
        download(a.data)
    if a.what in ("prepare", "all"):
        prepare(a.data, a.workers)
    if a.what in ("train", "all"):
        train(a.data, a.steps, a.batch, a.workers)
    if a.what in ("test", "all"):
        test(a.data, a.workers)


if __name__ == "__main__":
    main()
