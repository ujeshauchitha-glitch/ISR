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
| `tests/check_search.py` | Checks that the fast searches match brute force exactly |
| `veritas/agent.py` | Watcher, cheap-first tool planner, stress test, watch lane, drift alarm, signed audit log |
| `veritas/tools.py` | Detection tools: Content Credentials, invisible and visible watermarks, AI metadata, newsroom camera fingerprint, reverse-image search, image, voice and video forensics, context and claim checks |
| `veritas/fusion.py` | Calibrated scoring, class-wise conformal abstention, the "real media" model, verdict rules |
| `veritas/explain.py` | Explanations in which every sentence cites evidence; optional LLM rephrasing, which is checked before use |
| `veritas/feedsim.py` | The simulated three-platform test bed with planted fakes. Synthetic only: no real people, no scraping. |
| `veritas/common.py` | Shared signal-processing, watermark, text and signing helpers |
| `veritas/security.py` | Key handling, model signing, audit-log verification |
| `veritas/static/dashboard.html` | The dashboard page |
| `results/metrics.json` | Every number quoted in the abstract |
| `results/scenario_results.json`, `results/scenario_log.txt` | Scenario test results (1,300 of 1,300 pass) |
| `results/sample_explanations.json` | Example verdicts with their evidence |
| `results/eval_log.txt` | Log of the last full evaluation |

### Build scripts
| File | What it is |
|---|---|
| `make_abstract.py` | Rebuilds the abstract PDF from `prototype/results/`. Writes it to this folder. |
| `make_summary.py` | Rebuilds the one-page summary |

## Run it

```powershell
cd prototype
py -3.14 evaluate.py              # about 9 minutes the first time, faster after that: builds feeds, trains, calibrates, signs the model
py -3.14 tests/run_scenarios.py   # about 2 minutes: 1,300 scenario tests
py -3.14 run_demo.py              # open http://localhost:8765
```

Run `evaluate.py` first. It creates the model and a new signing key on this machine, and the demo refuses any model it cannot verify.

## Headline results (simulated test bed: 1,000 posts, 384 planted fakes)
- Precision 100% and recall 92.2%.
- False alarms: 0 of 616 authentic posts, with an exact 95% upper bound of 0.6%.
- 4.4% of posts are sent to human review.
- Every planted obvious signal was found: visible logos 48/48, AI metadata tags 43/43, invisible watermarks 100/100.
- 1,300 of 1,300 scenario tests pass.
- The abstract PDFs still quote the version before the cascade (recall 91.1%, 3.8% review, 1,000 scenarios); those results are kept in `prototype/results/before_cascade/`.

All numbers come from the simulated test bed and do not measure real-world accuracy. The abstract and README list the known weak spots.
