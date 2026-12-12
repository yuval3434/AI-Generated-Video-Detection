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
- File name: `<source>_<id>.mp4`, for example `celebdf_id0_0001.mp4` or `own_doran_01.mp4`.

## Where the videos come from

| Source | Real | Fake | How to get it | License / terms |
| --- | --- | --- | --- | --- |
| [FaceForensics++](https://github.com/ondyari/FaceForensics) | 10 | 10 | Access request: fill in the form linked in the repo README and agree to the Terms of Use. You then get a download script by email. | [FaceForensics ToS](https://kaldir.vc.in.tum.de/faceforensics_tos.pdf): non-commercial research and education only. Do not share the files. |
| [Celeb-DF (v2)](https://github.com/yuezunli/celeb-deepfakeforensics) | 5 | 10 | Access request: Google Form linked in the repo README. The download link comes by email. | Terms to Use Celeb-DF: research only. Do not share the files. |
| [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) | 5 | 10 | Access request: Google Form with a project description (at least 100 words). The download link expires after 1 week. | Request form terms: no copying or sharing of any part of the data or data made from it. |
| Recorded by us | 10 | 0 | Each team member records about 3 short clips with a phone or webcam (different light, angle, Hebrew and English). | Our own. Everyone shown in a clip agrees in writing. |

TODO (Doran): change the numbers to the real counts after we get access, and list every file in the table below.

## File list

| File | Label | Source | Original id / note |
| --- | --- | --- | --- |
| TODO | real/fake | | |

## Notes

- Use one academic email for all access requests, and say it is a university course project (Afeka, course 11402).
- Ask the course staff if FaceForensics++ needs the form signed by the supervisor.
- Recordings of other people need their consent, even when they are friends or family.
- For the dashboard demo, use only our own recordings. Do not show dataset videos in public.
