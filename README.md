# VERITAS

**An agent that finds deepfakes and AI-generated disinformation before anyone reports them, and shows the evidence for every verdict.**

Built for the CyberPeace Foundation ISR Innovation Hackathon, Problem Statement 01: Agentic AI Tools.

VERITAS watches a simulated feed of social, messaging and video posts. It checks images, audio, video and text, then marks each post as authentic, fake, or needing a human. It runs offline on an ordinary laptop with Python, NumPy and Pillow, and needs no GPU.

> All results come from a simulated test bed that we built ourselves. They do not measure real-world accuracy.

## How it works

```mermaid
flowchart LR
    A[New post] --> B[1. Facts]
    B -->|settled| V[Verdict + evidence]
    B -->|audio, video| C[2. Quick physics]
    B -->|image, text| D[3. Deep checks]
    C -->|clearly genuine| V
    C -->|not sure| D
    D --> V
    V --> H[Dashboard and human review]
```

1. **Facts:** content credentials, AI metadata, watermarks, generator logos, known fakes and newsroom camera fingerprints.
2. **Quick physics:** a fast look at audio and video. It can clear a post but never accuse one.
3. **Deep checks:** full image, voice and video forensics, plus the claim, the account and coordinated spreading.

Three rules guard against false accusations:

- Without direct proof, such as a match to a known fake, a **fake** verdict needs at least two independent types of evidence. With fewer, the post is at most marked "likely fake".
- When the evidence is unclear, the post goes to a person.
- Every sentence in an explanation cites a measurement, and every decision goes into a tamper-evident log.

## Results

Measured on 1,000 simulated posts, 384 of them fake:

| Measure | Result |
|---|---|
| Fakes flagged (recall) | 354 of 384 (92.2%) |
| Real posts wrongly flagged | 0 of 616 (95% upper bound: 0.6%) |
| Posts sent to human review | 4.4% |
| Fakes of types never seen in training, flagged | 79.3% |
| Scenario tests passed | 1,300 of 1,300 |

Full numbers are in [metrics.json](prototype/results/metrics.json).

## Run it

You need Python 3; we tested with 3.14 on Windows. On macOS or Linux, use `python3` instead of `py -3.14`.

```powershell
git clone https://github.com/ujeshauchitha-glitch/ISR.git
cd ISR/prototype
py -3.14 -m pip install numpy pillow
py -3.14 evaluate.py
py -3.14 run_demo.py
```

Then open <http://localhost:8765>.

Run `evaluate.py` first: it trains the model and signs it with a key made on your machine, and the demo refuses a model it cannot verify. The first run takes about 9 minutes and uses about 1.5 GB of disk space.

To run the tests:

```powershell
py -3.14 tests/run_scenarios.py
py -3.14 tests/check_search.py
```

## What's in the repo

| Path | Contents |
|---|---|
| [prototype/](prototype/) | The working system, its tests and results |
| [prototype/README.md](prototype/README.md) | Technical details of every stage |
| [Submission/](Submission/) | Abstracts and technical design (PDF) |
| [Reference/](Reference/) | The hackathon problem statements |
| [README_FIRST.md](README_FIRST.md) | File-by-file guide |

The PDFs in `Submission/` describe an earlier version, so some of their numbers differ from the ones above.

## Known limits

- **New image generators are the main weak spot.** When a trusted-looking account posts a fake image with harmless text, 17 of 221 were cleared as authentic, almost all of them believed to come from a generator the system never trained on.
- **Real media is untested.** The forensic checks are tuned to our simulator and would need retraining on real photos, audio and video.
- **Claim checking is narrow.** It only knows the facts in its own verified store.
- **A missing watermark proves nothing.** It never counts as evidence that a post is real.
