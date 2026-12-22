# Evaluation results

Raw outputs (CSV + histogram per run) are written to `results/` by `scripts/evaluate.py`. That folder is not in git;
this file keeps the summary. Add a new section for every run that matters.

## 2026-12-22 - Voice check on In-the-Wild and our own clones

**Setup** (sources: [data/audio/README.md](../data/audio/README.md))
- Celebrities: 50 real + 50 fake English clips from In-the-Wild, at least 8 s each.
- Our own: 3 real English recordings of Doran and 12 clones of the same voice made with Chatterbox, all judged by Doran to sound
  like the real voice. These files stay on Doran's computer, so only the celebrity rows can be reproduced by others.
- Extra false alarm check: 50 real Hebrew clips from FLEURS. The project focuses on English.
- `prob` = mean over the chunks, silent chunks skipped. MacBook M2 (MPS).

```bat
python scripts/prepare_audio_sets.py
python scripts/evaluate_voice.py
```

**Model choice** (celebrities, 4 s chunks, threshold 0.5)

| Model | AUROC | Accuracy | False alarms | Missed fakes | False alarms, Hebrew |
|---|---|---|---|---|---|
| `AIRealNet-Audio` | **0.982** | **0.920** | **7 of 50** | **1 of 50** | **0 of 50** |
| `Deepfake-audio-detection-V2` | 0.387 | 0.340 | 24 of 50 | 42 of 50 | 14 of 50 |

`Deepfake-audio-detection-V2` does worse than guessing (0.5) here, although its model card reports 99.7% accuracy on its own data.
We checked that the labels follow its config (0 = fake) and that all weights load.

**Chunk length** (`AIRealNet-Audio`; "flagged" = `prob` above 0.6, the dashboard's Likely fake)

| Chunk | Real celebrities flagged | Fake celebrities flagged | Real Doran flagged | Doran clones flagged | AUROC, all English |
|---|---|---|---|---|---|
| 4 s | 7 of 50 | 49 of 50 | 0 of 3 | 3 of 12 | 0.930 |
| **8 s (default)** | 8 of 50 | 49 of 50 | 0 of 3 | **9 of 12** | **0.947** |
| 12 s | 13 of 50 | 49 of 50 | 0 of 3 | 9 of 12 | 0.935 |

**Takeaways**
- Use `AIRealNet-Audio` with 8 s chunks: it flags as many clones as 12 s, with fewer false alarms.
- Good clones can pass: at 8 s, 3 of 12 clones got a score below 0.4 (Likely real). A low score means "no signs of a fake voice found",
  not "the voice is real". This is why the content check matters.
- Noise without speech can look fake: 2 seconds of background noise before real speech scored 0.995 on its own.
  Silence is skipped by loudness only, so a speech detector (for example Silero VAD) is the next improvement.

**Limits**
- Small test: one voice, one cloning tool, 3 real recordings. The chunk length was chosen on the same clips it is reported on.
- In-the-Wild is public and the training sets of both models are not listed, so some clips may have been in the training data.

## 2026-12-22 - Combining models (PE_L, CLIP, DINOv3) on SDFVD

**Decision rule** (written before the results were computed)

We keep `GenD_PE_L` alone unless the 95% interval of the paired AUROC difference (combination - PE) is entirely above 0.
Even then the combination is only a candidate, to be confirmed on a different dataset before changing the default.

**Results** (`python scripts/compare_ensemble.py`, joins the existing result CSVs by file, no model rerun)

| Option | AUROC | Real labelled Likely fake (> 0.6) | Fake labelled Likely real (< 0.4) | Threshold that catches 50 of 53 fakes | Real videos flagged at that threshold |
|---|---|---|---|---|---|
| `GenD_CLIP_L_14` | 0.883 | 12 of 53 | 1 of 53 | 0.421 | 22 of 53 |
| `GenD_PE_L` (default) | **0.957** | 9 of 53 | 2 of 53 | 0.626 | **8 of 53** |
| `GenD_DINOv3_L` | 0.856 | **7 of 53** | 9 of 53 | 0.109 | 26 of 53 |
| Mean of PE + CLIP | 0.947 | 8 of 53 | **0 of 53** | 0.548 | 10 of 53 |
| Mean of all three | 0.927 | **7 of 53** | **0 of 53** | 0.493 | 10 of 53 |
| 0.7 * PE + 0.3 * CLIP | 0.953 | 9 of 53 | **0 of 53** | 0.575 | 9 of 53 |

The fixed 0.4 / 0.6 columns are not comparable across options, because averaging shifts the scores. The last column is:
it uses, for each option, the highest threshold that still catches at least 50 of the 53 fakes.

**PE against the best combination** (0.7 * PE + 0.3 * CLIP, highest AUROC of the three). Paired bootstrap, 1000 resamples
of the real and the fake videos separately, seed 0, 95% intervals:

| | PE | Combination | Difference (combination - PE) |
|---|---|---|---|
| AUROC | 0.921 to 0.986 | 0.913 to 0.983 | **-0.015 to 0.006** |
| Real videos flagged when catching 50 of 53 fakes | 2 to 19 | 3 to 16 | -5 to 5 |

**Decision: keep `GenD_PE_L` alone.** The interval of the AUROC difference includes 0, and no combination has a higher AUROC
than PE (best: 0.953 against 0.957). A combination would also need at least two models per video.

Limits: the same 106 videos were used to pick the best combination and to measure it, which favours the combination, and it still
does not beat PE. The set is small, so the intervals are wide: this shows no evidence of a gain, not that the options are equal.

## 2026-12-12 - New default: GenD_PE_L

The default model (`gend.model` in `config.yaml`) changed from `GenD_CLIP_L_14` to `GenD_PE_L`, based on the comparison below.
Rerun with the new default and no `--model` flag:

```bat
python scripts/evaluate.py --detector gend
```

| Default model | AUROC | Accuracy @ 0.5 | Accuracy @ 0.4/0.6 (decided) | Uncertain | Real labelled Likely fake | Fake labelled Likely real | Time / video |
|---|---|---|---|---|---|---|---|
| `GenD_CLIP_L_14` (before) | 0.883 | 0.783 | 0.849 (86 videos) | 20 (10 real, 10 fake) | 12 of 53 | 1 of 53 | 1.35 s |
| `GenD_PE_L` (now) | **0.957** | **0.868** | **0.889** (99 videos) | 7 (7 real, 0 fake) | **9 of 53** | 2 of 53 | 1.08 s |

The scores are identical to the `--model yermandy/GenD_PE_L` run below; only the timing differs between runs.

What changes for the team:
- `prob` values from `GenDDetector()` are different now, so labels in the dashboard can change for the same video.
  Real videos get much lower scores (median 0.081 instead of 0.359).
- First run downloads the PE weights (GenD_PE_L plus the timm `vit_pe_core_large_patch14_336` backbone).
- Loading prints many `copying from a non-meta parameter ... is a no-op` warnings. They are harmless: all 310 weight tensors
  are loaded from the GenD_PE_L checkpoint (checked against the file, none missing or different).
- To go back to CLIP, set `gend.model: yermandy/GenD_CLIP_L_14` in `config.yaml`.

## 2026-12-12 - GenD models on SDFVD

**Setup**
- Test set: [SDFVD](https://huggingface.co/datasets/Hemgg/SDFVD-video-dataset), 53 real + 53 face-swap fakes, 2-6 s clips, 720p
  (see [data/README.md](../data/README.md)).
- `GenDDetector` with default settings: 1 frame per second, largest face per frame, `prob` = mean over frames with a face.
  That gives only 3-6 frames per video (median 4).
- Labels as in the dashboard (`config.yaml`): below 0.4 Likely real, above 0.6 Likely fake, in between Uncertain.
- RTX 3050 Laptop GPU (4 GB), unless the table says otherwise.

```bat
python scripts/evaluate.py --detector gend --model yermandy/GenD_CLIP_L_14
python scripts/evaluate.py --detector gend --model yermandy/GenD_PE_L
python scripts/evaluate.py --detector gend --model yermandy/GenD_DINOv3_L
```

| Model | AUROC | Accuracy @ 0.5 | Accuracy @ 0.4/0.6 (decided) | Uncertain | Real labelled Likely fake | Fake labelled Likely real | Time / video |
|---|---|---|---|---|---|---|---|
| `GenD_CLIP_L_14` (default until the change above) | 0.883 | 0.783 | 0.849 (86 videos) | 20 (10 real, 10 fake) | 12 of 53 | 1 of 53 | 1.35 s |
| `GenD_CLIP_L_14`, Doran's run (Mac M2, CPU) | 0.892 | 0.792 | 0.841 (88 videos) | 18 (10 real, 8 fake) | 12 of 53 | 2 of 53 | 2.34 s |
| `GenD_PE_L` | **0.957** | **0.868** | **0.889** (99 videos) | 7 (7 real, 0 fake) | 9 of 53 | 2 of 53 | 1.36 s |
| `GenD_DINOv3_L` (run on 2026-12-22) | 0.856 | 0.755 | 0.816 (87 videos) | 19 (6 real, 13 fake) | **7 of 53** | 9 of 53 | 0.97 s |

Median `prob`: CLIP 0.359 for real / 0.867 for fake; PE 0.081 for real / 0.939 for fake;
DINOv3 0.104 for real / 0.724 for fake. Face found in all 106 videos for all three models.

The same model gives slightly different scores on different machines (AUROC 0.883 on the Windows GPU, 0.892 on Doran's Mac CPU),
probably from GPU vs CPU arithmetic and a different video decoder. Compare models on the same machine.
Doran's note: at 0.5, 13 real videos were called fake and 9 fake videos were called real; all fakes come from one face-swap tool.

**Aggregation** (`scripts/compare_aggregation.py`, AUROC on the same runs, no model rerun):

| Model | mean (used) | median | trimmed mean 10% | max |
|---|---|---|---|---|
| `GenD_CLIP_L_14` | 0.883 | 0.878 | 0.883 | 0.871 |
| `GenD_CLIP_L_14`, Doran's run (Mac M2, CPU) | 0.892 | 0.883 | 0.892 | 0.866 |
| `GenD_PE_L` | 0.957 | 0.953 | 0.957 | 0.913 |
| `GenD_DINOv3_L` | 0.856 | 0.854 | 0.856 | 0.803 |

With fewer than 10 frames the trimmed mean drops nothing, so it equals the mean here.

**Takeaways**
- `GenD_PE_L` separates real from fake clearly better than `GenD_CLIP_L_14` on SDFVD, at the same speed and with fewer false alarms.
- The mean is the best (or tied) way to combine frames for all three models. No reason to change it yet.
- False alarms on real videos are still the main error for CLIP and PE (9-12 of 53 real videos labelled Likely fake).
- `GenD_DINOv3_L` is the weakest of the three on SDFVD. It has the fewest false alarms (7 of 53) but misses the most fakes
  (9 of 53, against 2 for PE), so `GenD_PE_L` stays the best choice.
- DINOv3 needs its gated base model [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m):
  request access on that page, wait for approval, then `hf auth login`. All 417 weight tensors were checked against the
  GenD_DINOv3_L checkpoint (none missing or different).

**Limits**
- One small dataset of short stock clips, not people talking to the camera like in a scam video.
- Only 3-6 frames per video, so scores are noisy.
- Times vary by about ±0.4 s between runs on the same machine (CLIP took 0.97 s per video in an earlier run).
- SDFVD is CC BY 4.0 (official Mendeley Data source, see [data/README.md](../data/README.md)). Credit it when showing results.
