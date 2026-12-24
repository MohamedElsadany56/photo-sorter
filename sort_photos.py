#!/usr/bin/env python3
"""
sort_photos.py - sort a folder of photos, fully offline, into:

    <output>/Persons/person1 ... personN   one folder per person (person1 = most photos)
    <output>/Persons/unknown               faces seen only once (strangers, background people)
    <output>/Persons/_previews             one face crop per person, to see who is who
    <output>/Food
    <output>/Plants
    <output>/Pets
    <output>/Random                        everything else
    <output>/Duplicates                    smaller/extra copies of the same photo
    <output>/report.csv                    what went where, and why

Duplicates: the same photo saved at different sizes or re-compressed (e.g. sent
through WhatsApp) is detected with a perceptual hash. Only the biggest version is
sorted; the other copies go to Duplicates, so a person isn't counted twice.

Photos are COPIED. Your originals are never moved or changed.
A photo with two known people is copied into both person folders.
A photo with a person in it goes to Persons only, not to Food/Plants/Pets.

Models (downloaded once on the first run, then cached):
  - Faces:      InsightFace "buffalo_l" (detection + ArcFace recognition)
  - Categories: OpenCLIP ViT-L-14 (OpenAI weights)

Usage:
    python sort_photos.py "D:\\Photos\\All" "D:\\Photos\\Sorted"

Useful options:
    --face-threshold 0.6   lower = stricter (splits one person into several folders),
                           higher = looser (may merge different people). Try 0.55-0.7.
    --min-person-photos 2  a person needs at least this many photos to get a folder
    --min-face 50          ignore faces smaller than this many pixels (background people)
    --min-confidence 0.5   below this, Food/Plants/Pets falls back to Random
    --dup-threshold 12     how different two copies may be and still count as the same
                           photo (0-256). Raise if resized copies are missed, lower if
                           different shots get marked as duplicates.
    --no-dedup             turn duplicate detection off
"""
import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

try:
    import pillow_heif  # optional: iPhone .heic photos

    pillow_heif.register_heif_opener()
    HEIC = True
except ImportError:
    HEIC = False

# Import torch before onnxruntime so onnxruntime-gpu can find the CUDA/cuDNN
# libraries that ship with the PyTorch wheel.
import torch
import onnxruntime as ort

if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:
        pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
if HEIC:
    IMAGE_EXTS |= {".heic", ".heif"}

# Several descriptions per category; their average is what each photo is compared to.
# "Random" prompts act as anchors so ordinary photos don't get forced into Food/Plants/Pets.
CATEGORIES = {
    "Food": [
        "a photo of food",
        "a photo of a meal on a plate",
        "a photo of a dish at a restaurant",
        "a photo of dessert or cake",
        "a photo of fruit and vegetables",
        "a photo of a drink or coffee",
    ],
    "Plants": [
        "a photo of a plant",
        "a photo of flowers",
        "a photo of a houseplant in a pot",
        "a photo of a tree",
        "a close-up photo of leaves",
        "a photo of a garden",
    ],
    "Pets": [
        "a photo of a cat",
        "a photo of a dog",
        "a photo of a pet",
        "a photo of a bird",
        "a photo of a fish in an aquarium",
        "a photo of a rabbit or hamster",
    ],
    "Random": [
        "a photo of a city street",
        "a photo of a building",
        "a photo of a landscape",
        "a photo of the sea or a beach",
        "a screenshot of a phone screen",
        "a photo of a document or receipt",
        "a photo of a car",
        "a photo of a room interior",
        "a photo of an object",
        "a blurry photo",
        "a photo of the sky",
        "a photo of text",
    ],
}


def parse_args():
    p = argparse.ArgumentParser(description="Sort photos by person and category, offline.")
    p.add_argument("input", type=Path, help="folder with all your photos (subfolders are included)")
    p.add_argument("output", type=Path, help="new folder where the sorted copies go")
    p.add_argument("--face-threshold", type=float, default=0.6)
    p.add_argument("--min-person-photos", type=int, default=2)
    p.add_argument("--min-face", type=int, default=50)
    p.add_argument("--min-det-score", type=float, default=0.6)
    p.add_argument("--min-confidence", type=float, default=0.5)
    p.add_argument("--dup-threshold", type=int, default=12)
    p.add_argument("--no-dedup", action="store_true")
    p.add_argument("--max-side", type=int, default=1600, help="resize longest side for face detection")
    p.add_argument("--clip-model", default="ViT-L-14")
    p.add_argument("--clip-pretrained", default="openai")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cpu", action="store_true", help="don't use the GPU")
    return p.parse_args()


def load_image(path: Path, max_side: int):
    """Returns (resized RGB image, original pixel count, aspect ratio)."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # respect phone rotation
    img = img.convert("RGB")
    pixels = img.width * img.height
    ratio = img.width / img.height
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    return img, pixels, ratio


def phash(img, hash_size=16):
    """256-bit perceptual hash: identical for the same picture at any size/quality."""
    from scipy.fft import dct

    g = img.convert("L").resize((hash_size * 4, hash_size * 4), Image.LANCZOS)
    g = np.asarray(g, dtype=np.float32)
    d = dct(dct(g, axis=0, norm="ortho"), axis=1, norm="ortho")[:hash_size, :hash_size]
    return (d > np.median(d)).flatten()


def find_duplicates(hashes, ratios, quality, threshold):
    """Group copies of the same photo. Returns {duplicate_idx: kept_idx}.
    The kept copy is the one with the most pixels (then the biggest file)."""
    idxs = list(hashes)
    if len(idxs) < 2:
        return {}
    H = np.stack([hashes[i] for i in idxs]).astype(np.float32)
    dist = H @ (1 - H).T + (1 - H) @ H.T  # Hamming distance between every pair
    R = np.log(np.array([ratios[i] for i in idxs]))
    same_shape = np.abs(R[:, None] - R[None, :]) < 0.02  # same aspect ratio (no crops)
    pairs = np.argwhere(np.triu((dist <= threshold) & same_shape, 1))

    parent = list(range(len(idxs)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[rb] = ra

    groups = defaultdict(list)
    for k in range(len(idxs)):
        groups[root(k)].append(idxs[k])

    dup_of = {}
    for members in groups.values():
        if len(members) > 1:
            keep = max(members, key=lambda i: quality[i])
            for m in members:
                if m != keep:
                    dup_of[m] = keep
    return dup_of


def unique_dest(folder: Path, name: str) -> Path:
    dest = folder / name
    stem, suffix = Path(name).stem, Path(name).suffix
    i = 1
    while dest.exists():
        dest = folder / f"{stem}_{i}{suffix}"
        i += 1
    return dest


def copy_to(src: Path, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    dest = unique_dest(folder, src.name)
    shutil.copy2(src, dest)
    return dest


def build_face_model(use_gpu: bool):
    from insightface.app import FaceAnalysis

    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if use_gpu and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    print(f"Face model running on: {'GPU' if providers[0].startswith('CUDA') else 'CPU'}")
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=providers)
    app.prepare(ctx_id=0 if providers[0].startswith("CUDA") else -1, det_size=(640, 640))
    return app


def build_clip(model_name, pretrained, device):
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    names = list(CATEGORIES)
    with torch.no_grad():
        cat_feats = []
        for name in names:
            tokens = tokenizer(CATEGORIES[name]).to(device)
            f = model.encode_text(tokens).float()
            f = f / f.norm(dim=-1, keepdim=True)
            f = f.mean(dim=0)
            cat_feats.append(f / f.norm())
        text = torch.stack(cat_feats)
    return model, preprocess, text, names


def classify_batch(model, text, names, tensors, device):
    with torch.no_grad():
        batch = torch.stack(tensors).to(device)
        f = model.encode_image(batch).float()
        f = f / f.norm(dim=-1, keepdim=True)
        probs = (100.0 * f @ text.T).softmax(dim=-1).cpu().numpy()
    return [(names[int(p.argmax())], float(p.max())) for p in probs]


def cluster_faces(embeddings, threshold):
    if len(embeddings) == 0:
        return np.array([], dtype=int)
    if len(embeddings) == 1:
        return np.array([0])
    from sklearn.cluster import AgglomerativeClustering

    clus = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="average", distance_threshold=threshold
    )
    return clus.fit_predict(np.stack(embeddings))


def main():
    args = parse_args()
    src = args.input.resolve()
    out = args.output.resolve()

    if not src.is_dir():
        sys.exit(f"Input folder not found: {src}")
    if out == src or src in out.parents:
        sys.exit("Please choose an output folder OUTSIDE the input folder.")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"Output folder is not empty: {out}\nUse a new folder so nothing gets mixed up.")

    photos = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not photos:
        sys.exit("No photos found. (For .heic files: pip install pillow-heif)")
    print(f"Found {len(photos)} photos.")

    use_gpu = torch.cuda.is_available() and not args.cpu
    device = "cuda" if use_gpu else "cpu"
    print(f"CLIP running on: {device.upper()}" + (f" ({torch.cuda.get_device_name(0)})" if use_gpu else ""))

    face_app = build_face_model(use_gpu)
    clip_model, preprocess, text_feats, cat_names = build_clip(args.clip_model, args.clip_pretrained, device)

    # ---- Pass 1: read every photo once: detect faces + classify ----
    face_embs, face_photo, face_score, face_box = [], [], [], []
    category = {}  # photo index -> (name, confidence)
    hashes, ratios, quality = {}, {}, {}
    n_faces = defaultdict(int)
    failed = []
    pending_idx, pending_tensors = [], []

    def flush():
        if pending_tensors:
            for i, res in zip(pending_idx, classify_batch(clip_model, text_feats, cat_names, pending_tensors, device)):
                category[i] = res
            pending_idx.clear()
            pending_tensors.clear()

    for idx, path in enumerate(tqdm(photos, desc="Analysing", unit="photo")):
        try:
            img, pixels, ratio = load_image(path, args.max_side)
        except Exception as e:
            failed.append((path, str(e)))
            continue

        if not args.no_dedup:
            hashes[idx] = phash(img)
            ratios[idx] = ratio
            quality[idx] = (pixels, path.stat().st_size)

        bgr = np.asarray(img)[:, :, ::-1].copy()
        for f in face_app.get(bgr):
            x1, y1, x2, y2 = [int(v) for v in f.bbox]
            if f.det_score < args.min_det_score or min(x2 - x1, y2 - y1) < args.min_face:
                continue
            face_embs.append(f.normed_embedding.astype(np.float32))
            face_photo.append(idx)
            face_score.append(float(f.det_score) * (x2 - x1) * (y2 - y1))
            face_box.append((x1, y1, x2, y2))  # crop only the preview faces at the end
            n_faces[idx] += 1

        pending_idx.append(idx)
        pending_tensors.append(preprocess(img))
        if len(pending_tensors) >= args.batch_size:
            flush()
    flush()

    # ---- Duplicates: keep only the biggest copy of each photo ----
    dup_of = {} if args.no_dedup else find_duplicates(hashes, ratios, quality, args.dup_threshold)
    if dup_of:
        print(f"Found {len(dup_of)} duplicate copies (smaller versions of other photos).")
        keep = [k for k, p in enumerate(face_photo) if p not in dup_of]
        face_embs = [face_embs[k] for k in keep]
        face_photo = [face_photo[k] for k in keep]
        face_score = [face_score[k] for k in keep]
        face_box = [face_box[k] for k in keep]

    # ---- Pass 2: group faces into people ----
    print(f"Grouping {len(face_embs)} faces...")
    labels = cluster_faces(face_embs, args.face_threshold)
    photos_per_cluster = defaultdict(set)
    for lab, pidx in zip(labels, face_photo):
        photos_per_cluster[lab].add(pidx)

    real = [c for c, ps in photos_per_cluster.items() if len(ps) >= args.min_person_photos]
    real.sort(key=lambda c: len(photos_per_cluster[c]), reverse=True)
    person_name = {c: f"person{i + 1}" for i, c in enumerate(real)}

    people_in_photo = defaultdict(set)
    unknown_face_photos = set()
    best_face = {}  # person -> face index with the clearest/largest face
    for fi, (lab, pidx) in enumerate(zip(labels, face_photo)):
        if lab in person_name:
            name = person_name[lab]
            people_in_photo[pidx].add(name)
            if name not in best_face or face_score[fi] > face_score[best_face[name]]:
                best_face[name] = fi
        else:
            unknown_face_photos.add(pidx)

    # ---- Pass 3: copy ----
    persons_dir = out / "Persons"
    rows = []
    for idx, path in enumerate(tqdm(photos, desc="Copying", unit="photo")):
        if idx not in category:  # unreadable
            continue
        cat, conf = category[idx]
        dests = []
        if idx in dup_of:
            dests.append(copy_to(path, out / "Duplicates"))
            rows.append([
                str(path.relative_to(src)),
                str(dests[0].relative_to(out)),
                n_faces.get(idx, 0),
                "",
                "duplicate of " + str(photos[dup_of[idx]].relative_to(src)),
                "",
            ])
            continue
        if people_in_photo.get(idx):
            for name in sorted(people_in_photo[idx], key=lambda s: int(s[6:])):
                dests.append(copy_to(path, persons_dir / name))
        elif idx in unknown_face_photos:
            dests.append(copy_to(path, persons_dir / "unknown"))
        else:
            if cat != "Random" and conf < args.min_confidence:
                cat = "Random"
            dests.append(copy_to(path, out / cat))
        rows.append([
            str(path.relative_to(src)),
            " | ".join(str(d.relative_to(out)) for d in dests),
            n_faces.get(idx, 0),
            ", ".join(sorted(people_in_photo.get(idx, []))),
            category[idx][0],
            f"{category[idx][1]:.2f}",
        ])

    if best_face:
        prev = persons_dir / "_previews"
        prev.mkdir(parents=True, exist_ok=True)
        for name, fi in best_face.items():
            try:
                img, _, _ = load_image(photos[face_photo[fi]], args.max_side)
                x1, y1, x2, y2 = face_box[fi]
                m = int(0.25 * max(x2 - x1, y2 - y1))
                crop = img.crop((max(0, x1 - m), max(0, y1 - m), min(img.width, x2 + m), min(img.height, y2 + m)))
                crop.thumbnail((256, 256))
                crop.save(prev / f"{name}.jpg", quality=92)
            except Exception:
                pass

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "copied_to", "faces_found", "people", "clip_category", "clip_confidence"])
        w.writerows(rows)
        for path, err in failed:
            w.writerow([str(path.relative_to(src)), "FAILED: " + err, "", "", "", ""])

    # ---- Summary ----
    print("\nDone.")
    print(f"  People found:      {len(person_name)}  (see Persons/_previews to tell who is who)")
    for c in real:
        print(f"    {person_name[c]:<10} {len(photos_per_cluster[c])} photos")
    counts = defaultdict(int)
    for r in rows:
        if not r[3] and not r[1].startswith("Persons"):
            counts[r[1].split("\\")[0].split("/")[0]] += 1
    for k in ["Food", "Plants", "Pets", "Random"]:
        print(f"  {k:<18} {counts.get(k, 0)}")
    print(f"  Persons/unknown    {len(unknown_face_photos - set(people_in_photo))}")
    print(f"  Duplicates         {len(dup_of)}")
    if failed:
        print(f"  Could not read:    {len(failed)} (listed in report.csv)")
    print(f"\nOutput: {out}")


if __name__ == "__main__":
    main()
