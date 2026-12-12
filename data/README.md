# Test set

Small, fixed test set used by `scripts/evaluate.py` to compare detectors.

```
data/
  real/   videos of real people (face visible)
  fake/   deepfake videos (face visible)
```

The videos are **not stored in git**. They are too big, and most dataset licenses do not allow us to share them.
Each team member gets the files from the original source and puts them in these folders.

## Rules for picking videos

- One person talking, face clearly visible, 5 to 60 seconds (SDFVD clips are shorter, see below).
- Mix of sources, so we do not only test on the dataset the model was trained on.
- Do not use the same videos for training and for this test set.
- File name: `<source>_<id>.mp4`, for example `sdfvd_v12.mp4`, `deepspeak_0001.mp4` or `own_doran_01.mp4`.

## Where the videos come from

| Source | Status | Real | Fake | How to get it | License / terms |
| --- | --- | --- | --- | --- | --- |
| [SDFVD](https://huggingface.co/datasets/Hemgg/SDFVD-video-dataset) | **In use now** | 53 | 53 | No account needed. See the steps below. | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0): free to use, share and show, with credit to the authors (see below). |
| [DeepSpeak v2](https://huggingface.co/datasets/faridlab/deepspeak_v2) | Waiting for access | 20 | 30 | Hugging Face account, then accept the terms on the dataset page. We download only the files we pick, not the whole dataset (over 40 GB). | Free for research and non-commercial use. Cite the paper: [Barrington et al., arXiv 2408.05366](https://arxiv.org/abs/2408.05366). Do not share the files. |
| Recorded by us | Planned | 10 | 0 | Each team member records about 3 short clips with a phone or webcam (different light, angle, Hebrew and English). | Our own. Everyone shown in a clip agrees in writing. |
| [DFDC](https://ai.meta.com/datasets/dfdc/) | Backup | - | - | Kaggle account, accept the competition rules, use the sample of about 400 videos. Only if DeepSpeak access fails. | Read the Kaggle rules before use. |

FaceForensics++, Celeb-DF and FakeAVCeleb need an access request form. The model team may still need them for training,
but the test set does not depend on them.

### SDFVD

53 real clips (Pexels stock footage) and 53 face-swap fakes (made with Remaker AI), 2 to 6 seconds, 720p, about 180 MB.
Real and fake have the same mix of resolutions, so the format does not give the answer away.

License: the Hugging Face copy states no license, but the official source,
[SDFVD on Mendeley Data (DOI 10.17632/bcmkfgct2s.1)](https://data.mendeley.com/datasets/bcmkfgct2s), published 23 April 2024,
is under [CC BY 4.0](http://creativecommons.org/licenses/by/4.0). When we show or report results on it, we credit:
"SDFVD: Small-scale Deepfake Forgery Video Dataset, Mendeley Data, DOI 10.17632/bcmkfgct2s.1".
We download the Hugging Face copy because Mendeley blocks scripted downloads; it has the same 53 + 53 videos.

```bat
hf download Hemgg/SDFVD-video-dataset --repo-type dataset --local-dir data/sdfvd
python scripts/prepare_sdfvd.py
```

The second command copies the videos to `data/real/sdfvd_*.mp4` and `data/fake/sdfvd_*.mp4`. `data/sdfvd/` is ignored by git.

Limits: the clips are short, so at 1 frame per second a detector sees only 2 to 5 frames per video.
The people are not talking to the camera like in a scam video, and there is no audio check.

TODO (Doran): change the DeepSpeak numbers to the real counts after we get access, and list every file in the table below.

## File list

| File | Label | Source | Original id / note |
| --- | --- | --- | --- |
| `sdfvd_v1.mp4` ... `sdfvd_v53.mp4` | real | SDFVD | `Real/v<N>.mp4` |
| `sdfvd_vs1.mp4` ... `sdfvd_vs53.mp4` | fake | SDFVD | `Fake/vs<N>.mp4` |
| TODO | real/fake | DeepSpeak, own recordings | |

## Notes

- Recordings of other people need their consent, even when they are friends or family.
- For the dashboard demo, use our own recordings or SDFVD (with credit). Do not show other dataset videos in public.
