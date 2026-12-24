# VERITAS: prototype

VERITAS is a prototype agent for Problem Statement 01 (Agentic AI Tools) of the CyberPeace Foundation ISR Innovation Hackathon. It watches a simulated multi-platform feed and flags deepfakes and disinformation without waiting for anyone to report them. For each post it runs a chain of forensic tools and returns a verdict a non-expert can follow, with the evidence behind it.

Everything here is synthetic: a fictional city, fictional accounts, procedurally generated photos, voice notes and videos. Nothing is scraped and there is no personal data. It needs only Python 3 with `numpy` and `Pillow`. There is no GPU requirement and no internet access.

## Run it

```powershell
py -3.14 evaluate.py      # builds train/calibration/test feeds, trains + calibrates, writes results/
py -3.14 run_demo.py      # watches a FRESH random feed; open http://localhost:8765
py -3.14 verify_audit.py results/audit_log_<seed>.jsonl   # proves the decision log was not edited
py -3.14 tests/run_scenarios.py   # 1,300 scenario tests with exact expected outcomes
py -3.14 tests/check_search.py    # the fast searches give the same answers as comparing with everything
py -3.14 tests/edge_cases.py      # 39 families of hard cases (debunks, partial fakes, new generators, odd files)
```

The first `evaluate.py` run builds the training bank: about an hour on six cores. It is saved in parts, so it can be stopped and resumed. Media and bank are kept in `cache/` (about 2 GB; set `VERITAS_CACHE` to use another folder). Later runs reuse it and take about two minutes. The saved media are remade automatically if the simulator code changes.

`evaluate.py` signs `models/fusion.json`; `run_demo.py` refuses to start if the model was changed afterwards. In deployment, set `VERITAS_MODEL_KEY` and `VERITAS_AUDIT_KEY` from a secret store; locally they are generated into `models/.model_key` and `results/.audit_key` (do not share these files).

`run_demo.py --llm` lets Claude rephrase the explanations. This is optional and needs `pip install anthropic` and credentials. The agent then checks that every sentence cites evidence that exists, and falls back to the template if one doesn't. The LLM never decides the verdict.

## How it works

| Stage | File | What it does |
|---|---|---|
| Test bed | `veritas/feedsim.py` | Three platforms (Chirp social feed, Relay messaging, Clipstream video) with planted fakes: GAN/upsampler images, a held-out diffusion-like generator, splices, recycled fakes, out-of-context photos, cloned voices, lip-sync and face-swap videos, coordinated campaigns and false claims. Some generator vendors embed keyed invisible watermarks; newsroom cameras have enrolled sensor fingerprints; some fakes are falsely credited to newsrooms; some text is obfuscated (look-alike letters, zero-width characters, leetspeak). Hard negatives: night-mode denoised photos, heavily recompressed reposts, phone-codec audio, cross-fade edits, low-quality video, forwarded newsroom photos, fact-check posts that quote rumours, caption-disclosed AI art, sock-puppets posting ordinary content. |
| Watcher | `veritas/agent.py` (`Watcher`, `Platform`) | Polls every platform on a simulated clock. Nobody submits anything. |
| Order of checks | `veritas/agent.py`, `veritas/tools.py` | **1. Facts:** provenance (C2PA-style signature, EXIF, AI metadata tags), known-fake and archive search, account and claim context, keyed watermarks (including a scale search for rescaled copies), visible logos, newsroom camera fingerprint (PRNU). A hard fact ends the check. **2. Full forensics** for everything else. There is no quick clearing pass, because it could skip a one-second edit. A check that fails never clears a post. |
| Picture detector | `veritas/imagemodel.py`, `veritas/fakebank.py`, `veritas/bank.py` | A small neural net on camera-noise physics and neighbouring-pixel statistics, for the whole picture and per region, in plain NumPy. Trained on 134,400 simulated pictures from thousands of randomised made-up generators. The test generator G3 and four more (H1 to H4) are never in the bank. |
| Voice and video detectors | `veritas/sections.py` | Score overlapping stretches (0.8 s and up) and report where the suspicious part is and how much of the file it covers. The share is shown, never used to decide. Each stretch length has its own scale, because short genuine stretches vary more. |
| Message reader | `veritas/message.py` | Works out what the post says about its media (real, debunk, showcase, disclosed, fiction) and whether it makes an alarming claim. Rules, not a language model. |
| Hash search | `veritas/localhash.py`, `veritas/fastsearch.py` | Compared with XOR + bit count only. Every enrolled fake is hashed at 285 crop windows, plain and mirrored, so a cropped or mirrored re-upload needs one hash and one search. Large databases are searched through tables of 16-bit hash pieces instead of a full scan, with exactly the same matches. Shortlisted windows are aligned and compared tile by tile in colour, so a genuine photo is not mistaken for a doctored copy of itself. Cloned voices and fake clips have audio fingerprints. `HadamardCodes` (compressed thumbnails) is available but not used by the agent. |
| Decision | `veritas/fusion.py` | A logistic regression per modality, plus class-wise (Mondrian) conformal calibration: authentic posts keep their label 97% of the time, fakes 90%, otherwise the agent abstains to a human. A one-class reality model (authentic media only) stops unfamiliar physics from being cleared as authentic. Provenance and watermark rules apply first (conflicts go to a human), and a FAKE verdict needs two or more independent evidence types to agree. The media alone can reach LIKELY_FAKE when its score is beyond an estimated 99.95% of genuine files, or when two separate media checks agree. Disclosed, debunking and fictional media is labelled (`DISCLOSED_AI`, `DEBUNK`, `ALTERED`) unless it backs a false or seriously harmful claim. Alarming claims no source confirms become `UNVERIFIED`. |
| Watch lane | `veritas/agent.py` | Uncertain posts with low risk (topic harm × reach) are watched, not sent to a person. When copies appear they are re-scored with the new coordination evidence, and they escalate to a human as soon as their risk crosses the threshold. |
| Safeguards | `veritas/agent.py` | Stress test (artefact evidence must survive a harmless re-save before it can accuse), drift alarm (binomial test on live review and novelty rates), input guard (size and validity limits). |
| Explanation | `veritas/explain.py` | Every sentence cites an evidence ID with a locator (frame, timestamp, region, case ID, manifest). Measurements are compared against authentic reference ranges. |
| Triage | `veritas/agent.py` | Priority = p(fake) × harm of the topic × reach × coordination boost. Near-duplicate posts collapse into one card. |
| Dashboard | `run_demo.py`, `veritas/static/dashboard.html` | A priority queue, a human-review lane, a drift banner, and an evidence and trace view per item. Local-only, Host-checked, security headers; reviewer decisions need a per-run token and are logged, never applied automatically. |
| Scenario tests | `tests/run_scenarios.py` | 1,300 generated cases with exact expected outcomes: cropped, mirrored and re-encoded re-uploads, doctored-copy traps, trusted-account attacks, the obvious AI signals (watermarks, logos, metadata, Content Credentials, known-fake reposts, chatbot leftovers) and the classic false-alarm traps. |
| Audit and integrity | `veritas/security.py`, `verify_audit.py` | Hash-chained, HMAC-signed decision log; HMAC-signed model file. |

## Limits (stated openly)

- The detectors are hand-built forensic measurements tuned to the simulated test bed. On real media, replace or extend them with learned detectors (see the abstract's roadmap). The architecture, calibration, abstention and explanation layers stay the same.
- Pixel and voice cues weaken as generators improve. Abstention and the independent-agreement rule limit the damage, but they do not remove it.
- The claim check only knows the facts in its verified-source store. Captions are read by rules: on 34 new captions written after the rules, 25 were understood (74%).
- Image watermarks survive recompression, crops and most rescaling (51 of 64 crop-and-rescale reposts were still detected). No watermark never means "real".
- A genuine photo can still match a doctored copy of itself when the edit is very faint. A video that matches a known fake clip goes to a human, because its genuine original would match too.
- All 12 fakes missed in the final test were pictures (9 faint splices, 3 from the unseen generator). None was cleared. With a trusted account, harmless text and no direct proof, 13 of 679 fake pictures would be cleared (`trusted_account_attack`).
- A one-second edit inside a genuine video from a trusted account is usually watched, not flagged.
- The unseen generators are still simulated, and G3's recipe was known to us when the training bank was designed.
- All numbers come from our own simulated test bed.
