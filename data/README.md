# Test set

Small, fixed test set used by `scripts/evaluate.py` to compare detectors.

```
data/
  real/   about 30 short videos of a real person talking (face visible)
  fake/   about 30 deepfake videos of a person talking (face visible)
```

The videos are **not stored in git**. They are too big, and the dataset licenses do not allow us to share them.
Each team member gets the files from the original source and puts them in these folders.

## Rules for picking videos

- One person talking, face clearly visible, 5 to 60 seconds.
- Mix of sources, so we do not only test on the dataset the model was trained on.
- Do not use the same videos for training and for this test set.
- File name: `<source>_<id>.mp4`, for example `deepspeak_0001.mp4` or `own_doran_01.mp4`.

## Where the videos come from

| Source | Real | Fake | How to get it | License / terms |
| --- | --- | --- | --- | --- |
| [DeepSpeak v2](https://huggingface.co/datasets/faridlab/deepspeak_v2) (main) | 20 | 30 | Hugging Face account, then accept the terms on the dataset page. We download only the files we pick, not the whole dataset (over 40 GB). | Free for research and non-commercial use. Cite the paper: [Barrington et al., arXiv 2408.05366](https://arxiv.org/abs/2408.05366). Do not share the files. |
| Recorded by us | 10 | 0 | Each team member records about 3 short clips with a phone or webcam (different light, angle, Hebrew and English). | Our own. Everyone shown in a clip agrees in writing. |
| [DFDC](https://ai.meta.com/datasets/dfdc/) (backup) | - | - | Kaggle account, accept the competition rules, use the sample of about 400 videos. Only if DeepSpeak access fails. | Read the Kaggle rules before use. |

FaceForensics++, Celeb-DF and FakeAVCeleb need an access request form. The model team may still need them for training,
but the test set does not depend on them.

TODO (Doran): change the numbers to the real counts after we get access, and list every file in the table below.

## File list

| File | Label | Source | Original id / note |
| --- | --- | --- | --- |
| TODO | real/fake | | |

## Notes

- Recordings of other people need their consent, even when they are friends or family.
- For the dashboard demo, use only our own recordings. Do not show dataset videos in public.
