# VERITAS

**An agent that finds deepfakes and AI-generated disinformation before anyone reports them, and shows the evidence for every verdict.**

Built for the CyberPeace Foundation ISR Innovation Hackathon, Problem Statement 01: Agentic AI Tools.

VERITAS watches a simulated feed of social, messaging and video posts. It checks images, audio, video and text, then marks each post as authentic, fake, labelled (for example "AI, openly disclosed"), or needing a human. It runs offline on an ordinary laptop with Python, NumPy and Pillow, and needs no GPU.

> All results come from a simulated test bed that we built ourselves. They do not measure real-world accuracy.

## How it works

```mermaid
flowchart LR
    A[New post] --> B[1. Facts]
    B -->|settled| V[Verdict + evidence]
    B -->|open| C[2. Media forensics]
    C --> D[3. What does the post say about it?]
    D --> V
    V --> L[Automatic label]
    V --> H[Dashboard and human review]
```

1. **Facts:** content credentials, AI metadata, watermarks (also after rescaling), generator logos, known fakes and newsroom camera fingerprints.
2. **Media forensics:** learned detectors for pictures, voices and video. Video and audio are scored in short overlapping stretches, so a brief fake part is not averaged away, and the dashboard shows where it is.
3. **The message:** the same AI clip can be a lie, a debunk, a "top 10 AI tools" list or a film scene. Openly disclosed, debunking or fictional media gets a label, not an accusation, unless it carries a false claim or could seriously harm someone.

Three rules guard against false accusations:

- Without direct proof, such as a match to a known fake, a **fake** verdict needs at least two independent types of evidence. With fewer, the post is at most marked "likely fake".
- When the evidence is unclear, the post goes to a person.
- Every sentence in an explanation cites a measurement, and every decision goes into a tamper-evident log.

## Results

Measured once, on three simulated feeds (3,000 posts, 1,192 of them fake) that were generated only after the design was frozen. The previous version was run on the same feeds:

| Measure | Previous version | Now |
|---|---|---|
| Fakes flagged (recall) | 1,125 of 1,192 (94.4%) | **1,180 of 1,192 (99.0%)** |
| Real posts wrongly flagged | 1 of 1,808 | 1 of 1,808 (95% upper bound: 0.3%) |
| Posts sent to human review | 3.7% | **0.6%** |
| Fakes from generators not used in training, flagged | 240 of 261 (92.0%) | **258 of 261 (98.9%)** |
| Fakes cleared as authentic | 5 | **0** |

| Also measured (now) | Result |
|---|---|
| Scenario tests passed | 1,300 of 1,300 |
| Edge-case families on target | 39 of 39 |

The 95% range for recall is 98.2% to 99.5%.

Full numbers are in [metrics.json](prototype/results/metrics.json).

## Run it

You need Python 3; we tested with 3.14 on Windows. On macOS or Linux, use `python3` instead of `py -3.14`.

```powershell
git clone https://github.com/ujeshauchitha-glitch/VERITAS.git
cd VERITAS/prototype
py -3.14 -m pip install numpy pillow
py -3.14 evaluate.py
py -3.14 run_demo.py
```

Then open <http://localhost:8765>.

Run `evaluate.py` first: it trains the model and signs it with a key made on your machine, and the demo refuses a model it cannot verify. The first run builds the training bank and takes about an hour on six cores; it can be stopped and resumed. Later runs take about two minutes. It keeps about 2 GB in `cache/`.

To run the tests:

```powershell
py -3.14 tests/run_scenarios.py
py -3.14 tests/check_search.py
py -3.14 tests/edge_cases.py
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

- **Faint picture edits are the main weak spot.** All 12 missed fakes were pictures: 9 small splices and 3 from an unseen generator. None was cleared; they went to review or the watch list.
- **A perfect cover still helps a fake.** If every fake picture came from a trusted account with harmless text and no direct proof, 13 of 679 would be cleared.
- **Short partial fakes from trusted accounts** are often only watched, not flagged. In the edge-case suite, 3 of 24 one-second face swaps were flagged and none cleared.
- **Reading captions is rule-based.** On new wording, written after the rules, it understood 25 of 34 captions (74%). Sarcasm and vague captions need a person.
- **Real media is untested.** The forensic checks are tuned to our simulator and would need retraining on real photos, audio and video.
- **Claim checking is narrow.** It only knows the facts in its own verified store.
- **A missing watermark proves nothing.** It never counts as evidence that a post is real.
