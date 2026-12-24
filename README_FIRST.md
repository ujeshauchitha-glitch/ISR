# VERITAS: CyberPeace Foundation ISR Hackathon, PS-01 (Track 3B)

An autonomous agent that watches a simulated multi-platform feed and flags deepfakes and AI-generated disinformation before anyone reports them, with cited evidence for every verdict.

The secret signing keys and feature caches are not in the repository. Running `evaluate.py` creates them on your machine.

## Folder contents

### Submission/
| File | What it is |
|---|---|
| `VERITAS_PS01_Abstract.pdf` | **The abstract to submit** (9 pages). Architecture, nine detection strategies, threat model, results on a 1,000-post test feed, and 1,000 scenario tests. |
| `VERITAS_Technical_Design.pdf` | The full technical design doc (27 pages). Its Version 3 section takes precedence over earlier sections. |
| `Deepfake_Agent_Summary.pdf` | An earlier one-page summary of the approach. |

### Reference/
| File | What it is |
|---|---|
| `Hackathon_Problem_Statements.pdf` | The organisers' problem statement document. |

### prototype/ (the working system: Python 3, numpy and Pillow only, runs offline)
| File | What it is |
|---|---|
| `README.md` | How to run it, how it works, and its limits |
| `evaluate.py` | Builds the train, calibration and test feeds, trains, calibrates and signs the model, and writes every metric |
| `run_demo.py` | Live dashboard on http://localhost:8765, local only, with a per-run token |
| `verify_audit.py` | Proves a decision log has not been edited |
| `tests/run_scenarios.py` | 1,300 scenario tests, each with an exact expected outcome |
| `tests/edge_cases.py` | 39 families of hard cases: debunks, AI top-10 lists, film edits, partial fakes, new generators, odd files |
| `tests/check_search.py` | Checks that the fast searches match brute force exactly |
| `veritas/agent.py` | Watcher, facts-first tool planner, stress test, automatic labels, watch lane, drift alarm, signed audit log |
| `veritas/tools.py` | Detection tools: Content Credentials, invisible and visible watermarks, AI metadata, newsroom camera fingerprint, reverse-image search, image, voice and video forensics, context and claim checks |
| `veritas/fusion.py` | Calibrated scoring, class-wise conformal abstention, the "real media" model, verdict rules |
| `veritas/message.py` | Reads what a post says about its own media: real, debunk, showcase, disclosed, fiction or unverified |
| `veritas/imagemodel.py`, `veritas/sections.py` | The learned picture detector, and the voice and video detectors that score short stretches |
| `veritas/fakebank.py`, `veritas/bank.py` | The training bank: thousands of randomised made-up generators, built in resumable parts |
| `veritas/explain.py` | Explanations in which every sentence cites evidence; optional LLM rephrasing, which is checked before use |
| `veritas/feedsim.py` | The simulated three-platform test bed with planted fakes. Synthetic only: no real people, no scraping. |
| `veritas/common.py` | Shared signal-processing, watermark, text and signing helpers |
| `veritas/security.py` | Key handling, model signing, audit-log verification |
| `veritas/static/dashboard.html` | The dashboard page |
| `results/metrics.json` | Every number of the latest evaluation |
| `results/scenario_results.json`, `results/scenario_log.txt` | Scenario test results (1,300 of 1,300 pass) |
| `results/sample_explanations.json` | Example verdicts with their evidence |
| `results/edge_cases.json` | Edge-case results |
| `results/eval_log.txt` | Log of the last full evaluation |

### Build scripts
| File | What it is |
|---|---|
| `make_abstract.py` | Rebuilds the abstract PDF from `prototype/results/`. Writes it to this folder. |
| `make_summary.py` | Rebuilds the one-page summary |

## Run it

```powershell
cd prototype
py -3.14 evaluate.py              # about an hour the first time (resumable), about 2 minutes after that: builds feeds, trains, calibrates, signs the model
py -3.14 tests/run_scenarios.py   # about 2 minutes: 1,300 scenario tests
py -3.14 tests/edge_cases.py      # about 1 minute: 39 families of hard cases
py -3.14 run_demo.py              # open http://localhost:8765
```

Run `evaluate.py` first. It creates the model and a new signing key on this machine, and the demo refuses any model it cannot verify.

## Headline results (simulated test bed: 3 unseen feeds, 3,000 posts, 1,192 planted fakes)
- Recall 99.0% (1,180 of 1,192); the previous version reached 94.4% on the same feeds.
- False alarms: 1 of 1,808 authentic posts, with an exact 95% upper bound of 0.3%.
- 0.6% of posts are sent to human review (previously 3.7%).
- Visible logos found 132/132, AI metadata tags 147/147, invisible watermarks 348/366 (the rest were weakened by re-sharing).
- 1,300 of 1,300 scenario tests and 39 of 39 edge-case families pass.
- **The PDFs in `Submission/` still quote an older version** (recall 91.1%, 3.8% review, 1,000 scenarios).

All numbers come from the simulated test bed and do not measure real-world accuracy. The abstract and README list the known weak spots.
