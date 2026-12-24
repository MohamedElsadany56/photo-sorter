# photo-sorter

Sort a folder of photos **by person** and **by category** (food, plants, pets, other), fully offline on your own computer. No cloud, no account, no uploads.

```
Sorted/
├── Persons/
│   ├── person1/          one folder per person (person1 = appears in the most photos)
│   ├── person2/
│   ├── ...
│   ├── unknown/          faces seen only once (strangers, people in the background)
│   └── _previews/        one face picture per person, to see who personX is
├── Food/
├── Plants/
├── Pets/
├── Random/               everything else
├── Duplicates/           smaller / extra copies of the same photo
└── report.csv            what went where, and why
```

Your original photos are **copied, never moved or changed**.

## How it works

| Step | Model | What it does |
|---|---|---|
| Faces | [InsightFace](https://github.com/deepinsight/insightface) `buffalo_l` (RetinaFace detection + ArcFace recognition) | Finds every face, turns it into a "face fingerprint", then groups matching fingerprints into people. |
| Categories | [OpenCLIP](https://github.com/mlfoundations/open_clip) ViT-L-14 (OpenAI weights) | Compares each photo with descriptions such as "a photo of food" or "a photo of a cat" and picks the closest category. |
| Duplicates | Perceptual hash (DCT, 256-bit) | Recognises the same picture saved at a different size or quality, for example after being sent through WhatsApp. Only the largest copy is sorted. |

Rules:
- A photo with a recognised person goes to that person's folder only, even if there is food or a pet in it too. A photo with two known people is copied into both folders.
- A person needs at least 2 photos (excluding duplicates) to get a folder. Otherwise the photo goes to `Persons/unknown`.
- If the category model isn't confident (below 50%), the photo goes to `Random` rather than being guessed.

The models (~1.2 GB) download once on the first run and are cached in your user folder. After that, everything runs offline.

## Requirements

- Windows 10/11 (setup scripts included). Linux and macOS work with the manual setup below.
- An NVIDIA GPU is recommended. It also runs on CPU, just more slowly.
- About 8 GB of RAM, plus free disk space roughly equal to the size of your photos (because they're copied).

Approximate speed for ~8,000 photos: 15–30 minutes on an RTX 3060, a few hours on a CPU.

## Quick start (Windows)

1. Download or clone this repo, e.g. to `D:\photo-sorter`.
2. Double-click **`install.bat`**. It:
   - uses your Python 3.10–3.13, or downloads Python 3.11 from python.org if you don't have one,
   - creates a private environment in `venv\` (your other Python installs are not touched),
   - installs PyTorch with CUDA and the other libraries (~3 GB download),
   - installs the Microsoft C++ Build Tools only if the face library needs them (Windows will ask for admin permission),
   - prints whether your GPU will be used. Details are written to `install_log.txt`.
3. Copy all your photos into the **`photos\`** folder. Subfolders are fine.
4. Double-click **`run_sort.bat`**. The result appears in **`Sorted\`**.
5. Open `Sorted\Persons\_previews` to see who each `personX` is, then rename the folders if you like.

To sort a folder somewhere else, run it from a terminal:

```bat
run_sort.bat "E:\My photos" "E:\My photos sorted"
run_sort.bat "E:\My photos" "E:\My photos sorted" --face-threshold 0.65
```

## Manual setup (Linux / macOS / any OS)

```bash
python3 -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate

# NVIDIA GPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# or CPU / Apple Silicon:
# pip install torch torchvision

pip install -r requirements.txt

# NVIDIA only: insightface installs the CPU-only onnxruntime, which hides the GPU build
pip uninstall -y onnxruntime
pip install --force-reinstall --no-deps onnxruntime-gpu

python sort_photos.py photos Sorted
```

## Organising your files

```
photo-sorter/            <- this repo
├── sort_photos.py       the script
├── install.bat          Windows setup
├── run_sort.bat         Windows run
├── requirements.txt
├── photos/              <- put your photos here (ignored by git)
├── Sorted/              <- created by the script (ignored by git)
└── venv/                <- created by install.bat (ignored by git)
```

- Put **everything** you want sorted into `photos/`. The script looks through all subfolders, so you don't need to flatten them first.
- Supported formats: JPG, PNG, WEBP, BMP, TIFF, and HEIC/HEIF (iPhone) when `pillow-heif` is installed.
- The output folder must be **new or empty**, and it can't be inside the input folder. To try different settings, delete `Sorted/` and run again.
- Videos are ignored.

## Options

| Option | Default | What it does |
|---|---|---|
| `--face-threshold` | `0.6` | How similar two faces must be to count as the same person. **Lower** = stricter (one person may be split across several folders). **Higher** = looser (two people may be merged). Try 0.55–0.7. |
| `--min-person-photos` | `2` | Minimum number of photos for someone to get their own `personX` folder. |
| `--min-face` | `50` | Ignore faces smaller than this many pixels. Raise it (e.g. `80`) if strangers in the background end up in person folders. |
| `--min-det-score` | `0.6` | Minimum face-detection confidence. |
| `--min-confidence` | `0.5` | Below this, Food / Plants / Pets falls back to Random. |
| `--dup-threshold` | `12` | How different two copies may be and still count as the same photo (0–256). Raise it if resized copies are missed; lower it if burst shots get marked as duplicates. |
| `--no-dedup` | off | Turn duplicate detection off. |
| `--max-side` | `1600` | Photos are shrunk to this size for analysis (the copies keep their full size). |
| `--clip-model` / `--clip-pretrained` | `ViT-L-14` / `openai` | Category model. `ViT-B-32` is faster and uses less memory, but is slightly less accurate. |
| `--batch-size` | `32` | CLIP batch size. Lower it if you run out of GPU memory. |
| `--cpu` | off | Don't use the GPU. |

## Changing the categories

Categories are defined in `CATEGORIES` near the top of `sort_photos.py`. Each category has a few plain-English descriptions, and the script averages them. To add one, for example "Cars" or "Documents", add a new entry with 4–6 descriptions:

```python
"Documents": [
    "a photo of a document",
    "a scanned page of text",
    "a photo of a receipt",
    "a screenshot of a phone screen",
],
```

Keep the `Random` entry. It's what stops ordinary photos from being forced into one of your categories.

## report.csv

One row per photo, with these columns: original path, where it was copied, number of faces found, people recognised, CLIP's category guess, and its confidence. Duplicates show which photo they are a copy of. Unreadable files are listed with the error.

**`report.csv` contains your file names. Don't commit or share it.** It's in `.gitignore`.

## Troubleshooting

- **"Face model running on: CPU" even though you have an NVIDIA GPU.** The CPU-only `onnxruntime` package is installed. Run `install.bat` again, or the two `onnxruntime` commands from the manual setup.
- **`insightface` fails to install on Windows.** It needs the Microsoft C++ Build Tools ("Desktop development with C++"). `install.bat` installs them automatically.
- **Out of GPU memory.** Use `--batch-size 8`, or `--clip-model ViT-B-32 --clip-pretrained openai`.
- **The same person is in several folders.** Re-run with `--face-threshold 0.65`.
- **Different people are in one folder.** Re-run with `--face-threshold 0.55`.

## Privacy

- Everything runs locally. Your photos never leave your computer. Internet is only used once, to download the libraries and the models.
- `.gitignore` excludes `photos/`, `Sorted/`, `report.csv`, logs, `venv/` and every common image and video file type, so personal data can't be committed by accident. Check `git status` before pushing anyway.

## License

MIT for this script. Note that the InsightFace pretrained models (`buffalo_l`) are released for **non-commercial research use only**. See the [InsightFace license](https://github.com/deepinsight/insightface#license) before using this commercially.
