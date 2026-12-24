# Real-photo training for VERITAS

You will download about 32 GB of pictures, train our detector on your graphics card, and send back one small folder. Nothing from your computer is uploaded.

## What you need
- Windows or Linux with an **NVIDIA graphics card, 6 GB or more**
- **Python 3.10 to 3.14**
- **50 GB free** on one drive
- A charger, and sleep mode switched off while it runs

## Steps (Windows)
Unzip this folder, open PowerShell inside it, and run these one at a time. On Linux, use `.venv/bin/python` in place of `.venv\Scripts\python`.

**1. Make a separate Python space**
```powershell
python -m venv .venv
```

**2. Install the tools (about 3 GB)**
```powershell
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
```
```powershell
.venv\Scripts\python -m pip install numpy pillow pyarrow
```

**3. Check the computer.** It should end with `READY`.
```powershell
.venv\Scripts\python kit.py check
```

**4. Do a 20-step trial run first.** This downloads and sorts everything, then trains briefly.
```powershell
.venv\Scripts\python kit.py download
```
```powershell
.venv\Scripts\python kit.py prepare
```
```powershell
.venv\Scripts\python kit.py train --steps 20
```
Look at the line "Before training ... separation". If it warns you or shows a number below 0.6, stop and send us that line.

**5. The real training.** It shows the time left.
```powershell
.venv\Scripts\python kit.py train
```

**6. The final exam**
```powershell
.venv\Scripts\python kit.py test
```

**7. Send back the folder `send_back`** (about 45 MB: `veritas_real.pt` and `results.json`).

## If something goes wrong
| Problem | What to do |
|---|---|
| Download or training stopped | Run the same command again. It continues; training saves every 500 steps. |
| "out of memory" | Add `--batch 8 --steps 12000` to the `train` command |
| Not enough space | Add `--data D:/veritas-data` (any drive) to **every** `kit.py` command |
| No NVIDIA card | Stop at step 3 and tell us |
| Anything else | Send us the last 20 lines |

## Please keep in mind
- **Run the final exam once**, and don't tune anything to improve it. That is what makes the result believable.
- **Don't re-share the pictures.** Parts of the data are for non-commercial research only.
- Some AI pictures show made-up people, and some imitate real public figures. Photos of people were removed from the everyday-photo set using its own labels, but a few phone or landscape photos may still include someone.
- When we confirm we have your results, you can delete this whole folder.

## What is in the 32 GB
| Source | Used for | Size | Licence |
|---|---|---|---|
| [Rapidata](https://huggingface.co/Rapidata) comparison sets, 50 files | AI pictures from 21 generators (GPT-4o, Imagen 4, Flux 2, Seedream 3, Midjourney 5.2 and more) | 11.3 GB | CDLA-Permissive 2.0 |
| [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake), 4 files | AI pictures from 4 newer generators (Ideogram 4, Krea 2 and others) | 8.8 GB | CC BY-NC 4.0 |
| [CommunityForensics-Small](https://huggingface.co/datasets/OwensLab/CommunityForensics-Small), 29 files | Real photos: everyday (COCO), phones (VISION), landscapes (LandscapesHQ) | 11.2 GB | CC BY-NC-SA 4.0 |
| [COCO labels](https://cocodataset.org) | Finding and removing photos with people | 0.25 GB | CC BY 4.0 |
| [commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384) | The starting detector (Park and Owens, CVPR 2025) | 0.09 GB | MIT |

Flux 2 Pro, Seedream 3, GPT-4o, Recraft v3 and Ideogram 4 are never trained on. They are the final exam for unseen generators.
