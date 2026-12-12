# GenD on a real selfie video: pipeline check

**Result:** a real, unedited iPhone selfie video scored **0.62 (Likely fake)** in the dashboard.
The pipeline checks out. The score comes mostly from what is in the video, not from a bug in our code.

## Test video

- 11.4 s, recorded on an iPhone with the front camera, 4K (2160x3840), 60 fps.
- HEVC 10-bit, **HDR** (HLG / BT.2020, Dolby Vision profile 8.4).
- Phone held sideways, so faces are rotated 90° in the frames. The file has no rotation tag.
- **Two people** in the frame.

## Pipeline checks

| Check | Result |
|---|---|
| Dashboard really uses `GenDDetector` | Yes, 0.6176 |
| `scripts/test_gend.py` on the same file | 0.6176, identical per-frame scores |
| `utils/video.py` vs the temporary sampler in `test_gend.py` | Identical frames (12 of 12) |
| Frames reach GenD as RGB | Yes. Face crops have mean R > G > B. Swapping to BGR on purpose gives 0.74 |
| Face crops | Correctly aligned and upright (1.3 scale), even though the faces are sideways in the frame |

## Per-frame scores

| Frame | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P(fake) | .58 | .52 | .64 | .63 | .52 | .44 | **.93** | .68 | .65 | .66 | .63 | .54 |

Faces were found in all 12 frames. Most scores sit between 0.44 and 0.68, with **one spike at 0.93**.
Without that frame the mean is 0.59, which falls in the Uncertain range.

## Findings

1. **One blurry frame decides the label.** Frame 6 (0.93) has heavy motion blur.
   Averaging 12 frames lets this one frame push the result past the 0.6 "Likely fake" threshold.
2. **Two different faces are mixed.** `crop_face` takes the largest face in each frame, and that switches between the two people.
   The lowest-scoring crop is one person; the median and highest crops are the other.
3. **HDR colour has a small effect.** OpenCV decodes the HLG/BT.2020 video without tone mapping.
   Tone-mapping it properly to SDR/BT.709 with ffmpeg (zscale + tonemap) gives **0.58** instead of 0.62.
4. **Scores are sensitive to which frames are sampled.** The tone-mapped run sampled slightly different timestamps,
   and one frame moved from 0.68 to 0.33. With only ~12 frames, the mean is noisy.
5. **Sideways faces** were all detected and aligned here. In general they are a risk for RetinaFace.

## Ideas (not implemented)

- Aggregate with the **median** (or a trimmed mean) instead of the mean, and/or skip very blurry frames
  (e.g. a low variance of the Laplacian).
- **Pick one face:** track a single person across frames, or score each face separately and report the highest.
- **Tone-map HDR to SDR** before detection. iPhone videos are often HDR by default.
- **Sample more frames** from short clips (e.g. 2–4 fps when the video is under 15 s).
- Retest with a steady, single-person, SDR selfie to judge the model itself.
