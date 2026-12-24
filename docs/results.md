# Evaluation results

Raw outputs (CSV + histogram per run) are written to `results/` by `scripts/evaluate.py`. That folder is not in git;
this file keeps the summary. Add a new section for every run that matters.

## 2026-12-24 - One combined risk level: the rule and its price

**Rule (A, chosen by the team).** The code is in `checks/risk.py`, the limits are `risk` in `config.yaml`. The highest check decides:

- **High:** at least one check scored 0.7 or more. **Medium:** no High, and at least one check scored 0.4 or more.
- **Low:** every check that ran is below 0.4, and none failed. No face or no speech is not a failure, the page says what was skipped.
- **Not enough information:** no check has a score, or a check failed and the others are all low.

**Why there is no average.** A real person can record a scam. A low face score must not lower a high content score.

**Risk score, 0 to 100.** The page shows the highest score of the checks that ran, times 100, together with the level. If there is no level, there is no score.
The level is calculated from the exact score, and the number is rounded down, so 0.696 is shown as 69 with Medium and never as 70.
**It is not a probability**, and the page says so: 90 does not mean that 90 of 100 such videos are scams. The scores of the checks were never calibrated,
and 90 from the face check and 90 from the content check do not mean the same thing.

**High does not mean that the video is AI-generated.** So a headline separates the two questions: is the person fake (face, and later voice),
and is the speech a scam (content). Below it there is one row per check with its own score and status: signs found, not conclusive or no clear signs found.
Face and voice: signs from 60, not conclusive from 40. Content: signs from 70, not conclusive from 40. A check without a score shows "–" and the reason,
never 0. The page never says that a person is real.

**Different from the requirements on purpose.** [03_Requirements.md](03_Requirements.md) says to show no level when a service fails, so that no false Low is shown.
We keep a High or Medium that another check already gave, because a failure cannot make it wrong. Only Low needs all the checks.

### Two rules, compared on scores we already had

Both were fixed and committed before computing the numbers below. No model was run (`python scripts/compare_risk_rules.py`).

- **A:** Medium starts at 0.4 for every check.
- **B:** face Medium starts at 0.6. A face score from 0.4 up to 0.6 only adds the note "The face check was not conclusive." The rest is as in A.

**B was suggested after we saw the SDFVD scores, so SDFVD cannot prove that B is better.** The degraded versions are 40 of the same videos, so they are not an
independent test either.

**Face check alone** (`GenD_PE_L`). "original" is SDFVD as it is, the others are [re-encoded versions](#2026-12-22---does-lower-video-quality-cause-gend_pe_l-errors).

| Set | Videos | Rule | Low | of them with the note | Medium | High |
|---|---|---|---|---|---|---|
| original | real (53) | A | 37 | 0 | 11 | 5 |
| original | real (53) | B | 44 | 7 | 4 | 5 |
| original | fake (53) | A | 2 | 0 | 7 | 44 |
| original | fake (53) | B | 2 | 0 | 7 | 44 |
| control | fake (20) | A | 0 | 0 | 1 | 19 |
| control | fake (20) | B | 1 | 1 | 0 | 19 |
| control | real (20) | A | 19 | 0 | 1 | 0 |
| control | real (20) | B | 20 | 1 | 0 | 0 |
| downscaled | fake (20) | A | 0 | 0 | 4 | 16 |
| downscaled | fake (20) | B | 1 | 1 | 3 | 16 |
| downscaled | real (20) | A | 10 | 0 | 4 | 6 |
| downscaled | real (20) | B | 12 | 2 | 2 | 6 |
| compressed | fake (20) | A | 13 | 0 | 5 | 2 |
| compressed | fake (20) | B | 17 | 4 | 1 | 2 |
| compressed | real (20) | A | 16 | 0 | 2 | 2 |
| compressed | real (20) | B | 18 | 2 | 0 | 2 |
| downscaled + compressed | fake (20) | A | 4 | 0 | 9 | 7 |
| downscaled + compressed | fake (20) | B | 11 | 7 | 2 | 7 |
| downscaled + compressed | real (20) | A | 9 | 0 | 5 | 6 |
| downscaled + compressed | real (20) | B | 12 | 3 | 2 | 6 |
| moderate | fake (20) | A | 10 | 0 | 3 | 7 |
| moderate | fake (20) | B | 12 | 2 | 1 | 7 |
| moderate | real (20) | A | 15 | 0 | 4 | 1 |
| moderate | real (20) | B | 16 | 1 | 3 | 1 |

**Content check alone** (the two rules are the same here). `dev` and `dev_hard` were used to improve the prompt, so their numbers are probably too good.

| Set | Texts | Rule | Low | of them with the note | Medium | High |
|---|---|---|---|---|---|---|
| dev | scam (20) | A and B | 0 | 0 | 0 | 20 |
| dev | normal (20) | A and B | 19 | 0 | 1 | 0 |
| dev_hard | scam (25) | A and B | 2 | 0 | 3 | 20 |
| dev_hard | normal (25) | A and B | 22 | 0 | 1 | 2 |
| test | scam (50) | A and B | 0 | 0 | 1 | 49 |
| test | normal (50) | A and B | 48 | 0 | 1 | 1 |

**Voice check alone** (`AASIST4`, not in the dashboard yet): 5 of 50 real celebrities get Medium or High (2 above 0.6, 3 between 0.4 and 0.6).
The results were not reported at 0.7, so we can't split Medium and High.

**Why A won**

- On clean files B is better: real videos with Medium or High fall from 16 to 9 of 53, and no more fakes get Low.
- On degraded files B costs more than it saves. In the four degraded versions together (without control) it removes 8 false alarms of 80,
  but 14 more fakes of 80 get Low (41 instead of 27). In "moderate" it removes 1 false alarm and adds 2 fakes with Low.
- Suspicious videos usually arrive compressed, and a false Low is worse than an extra Medium. High is the same in both rules.

### Known problems

- **A is above our limit for false alarms.** The limit is 20% (Q4, which we also use here), and A gives 16 of 53 (30%) on SDFVD from the face check alone.
  We accept this knowingly until we test on our own videos. B gives 9 of 53 (17%).
- **The bigger problem: in "moderate", at least half of the fakes get Low under both rules** (10 of 20 with A, 12 of 20 with B). In "compressed" it is 13 and 17 of 20.
  No rule on top can fix this, because the face scores themselves are too low.
  That is why Low must always say that it doesn't prove that the video is real or safe.
- More checks mean more false alarms, because one check is enough to raise the level. The voice check will add its own.
- **There is no test yet on complete videos with all the checks together.** All the numbers above are for one check at a time.

## 2026-12-22 - Scam signs in the transcript: rule written before any detector code

**Status: locked. Score: Qwen3.5-4B (Q4_K_M) alone, prompt v2, thinking off, prompt cache off, limit 0.7. Signs: check s1, all categories named.
`test.jsonl` was run once, on 2026-12-23: 49/50 scams caught, 1/50 false alarms, on texts that we wrote ourselves. The blind set has not been run.**

**Change of plan (2026-12-23, before any test score):** `test.jsonl` is run now, once, without the blind set. The blind set is postponed, see "Still to test".
Only the locked settings are run, with the keywords (A) as a baseline. Nothing is tuned after it. The texts and their format are described in [data/transcripts/README.md](../data/transcripts/README.md).

**What will be compared:** A = keywords, B = a local language model, and A and B combined. Each gives a score from 0 to 1 (1 = scam).

**Setup** (fixed before writing any detector)

- Keywords are chosen on `dev.jsonl` only (20 scam + 20 normal). They are not tuned on `dev_hard.jsonl`, added later (25 subtle scam + 25 hard normal), because `dev` was too easy to choose a model.
- The model for B, the prompt and the way to combine A and B are chosen on `dev` and `dev_hard` together (45 scam + 45 normal). Then everything is locked in a commit.
- After the lock, each of the three methods runs once on `test.jsonl` (50 + 50), and once on the blind set (about 30 texts written by hand by the team).
  The blind set is reported separately and never added to the test numbers.
- **A text is flagged when its score is 0.7 or higher** (High in R7). The same limit counts for catches and for false alarms.
  The numbers at 0.4 (Medium or High in R7) are also reported, but do not decide anything.
- If a method fails on a text, it is counted and listed as a failure, never as a low score. A failed scam counts as not caught, and a failed normal text as a false alarm.

**Choosing the model for B** (written before any score on `dev_hard` and before any model was run)

- Candidates: 2 small models that fit a 4 GB GPU, and 1 or 2 strong open models (30B or larger) on one 96 GB GPU (Google Colab). No paid API.
- All models get the same prompt, the same JSON format and the same checks. The model name and the server address are read from `config.yaml`.
- Scores are counted at 0.7 on `dev` and `dev_hard` together. A failure counts as a mistake.
- Small model: the one with the highest scams caught minus false alarms. If the two are within 2 texts, the one that needs less memory.
- **The strong model is used only if, compared with the chosen small model, it catches at least 10 points more scams or has at least 10 points
  fewer false alarms, and is not worse on the other.** With 45 texts per label, 10 points means at least 5 texts.
- Only the chosen model runs on `test.jsonl` and on the blind set.
- The small models run first: Qwen3.5-4B and Granite 4.2 3B (4-bit, llama.cpp). If the better one misses at most 4 scams and has at most 4 false alarms
  (out of 45 each), the strong model (Qwen4-35B-A3B) cannot win by this rule and is not run.
- At most 3 versions of the prompt. The result of each one is written down. Thinking mode is off first.
- A+B is tried in two ways: the higher of the two scores, and their mean.

**Targets** (Q4 and R6). A method passes only if all of these hold at 0.7:

- a) at least 80% of the scam texts in `test.jsonl` are flagged (40 of 50),
- b) at most 20% of the normal texts in `test.jsonl` are flagged (10 of 50), and
- c) a script that asks to send money urgently to join an investment scores 0.7 or higher, with both "request for money" and "urgency".

**Choice:** among the methods that pass, the one with the highest scams caught minus false alarms on `test.jsonl`. If two are within
2 texts of each other, the simpler one wins (A, then B, then combined). If none passes, we say so and do not change the targets.

**Also reported:** false alarms on the 32 hard normal texts, scams caught among the 13 core texts (a celebrity or expert recommends an investment),
AUROC, results for `clean` and `asr` and for `video` and `call` texts, signs found (optional signs are never counted as mistakes), time per text, and every mistake.

**Known limits:** we wrote the test texts ourselves (with an AI assistant), so real scams may be harder. The same author writes the detector,
so the test result may be too good, and the blind set is the check for that. With 50 texts per group, one text is 2 points.

### Result on the test set (run once, 2026-12-23)

**We wrote these 100 texts ourselves, with the same AI assistant that wrote the detector. So the result is probably too good,
and it does not show how well the check works on real scam videos.** The blind set is the check for that, and it has not been run.

Locked settings, on the GPU, 50 scam + 50 normal, no failed answers. Nothing was changed after the run.

| | A: keywords (baseline) | **B: Qwen3.5-4B, prompt v2 (locked)** |
| --- | --- | --- |
| Scams caught at 0.7 | 9/50 | **49/50** |
| False alarms at 0.7 | 2/50 | **1/50** |
| Scams caught at 0.4 | 27/50 | 50/50 |
| False alarms at 0.4 | 6/50 | 2/50 |
| AUROC | 0.753 | 0.997 |
| Core scams caught (a celebrity or expert recommends an investment) | 3/13 | 13/13 |
| False alarms on the hard normal texts | 2/32 | 1/32 |
| `video`: caught, false alarms | 5/38, 2/40 | 37/38, 1/40 |
| `call`: caught, false alarms | 4/12, 0/10 | 12/12, 0/10 |
| `clean`: caught, false alarms | 7/34, 1/32 | 33/34, 0/32 |
| `asr`: caught, false alarms | 2/16, 1/18 | 16/16, 1/18 |

**Targets:** B passes all three: a) 49 of 50 (at least 40), b) 1 of 50 (at most 10), c) the script about sending money urgently for an investment.
A fails a). A+B was not run on test, because it was already dropped on the dev sets.

**Mistakes of B**

- Missed: `test-scam-36` (romance, 0.4). A very short text: a sick child and a request for 300 dollars. The request for money was found.
- False alarm: `test-normal-24` (0.9). Collecting ten dollars each for a leaving present, "dont say anything to jenny". The same kind of text as the false alarm `dev_hard-normal-18`.

**Signs in the 50 scams** (found / expected): request for money 19/30, urgency 19/21, secrecy 10/11, request for details 9/12, guaranteed profit 13/17,
impersonation 20/30. Together 90/121 (74%), and 5 signs that we did not label. So the score is more complete than the list of signs.
2 of the 50 texts with a score of 0.7 or higher have no sign (`test-scam-08`, `test-scam-12`).

**Time and memory:** median 6.1 s per text, longest 12.0 s. At most 3.8 GB of GPU memory in total, 0.8 GB of it in use before.

**Why it is better than on the dev sets (40/45):** all five missed dev texts are in `dev_hard`, which was written to be subtle. The test set has more typical scams.
For subtle scams, the 20/25 on `dev_hard` is the more careful number, although the prompt was improved on those texts.

### Method A (keywords) on the dev sets

| Set | Caught at 0.7 | False alarms at 0.7 | Caught at 0.4 | False alarms at 0.4 | AUROC |
| --- | --- | --- | --- | --- | --- |
| `dev` | 18/20 | 0/20 | 20/20 | 1/20 | 0.995 |
| `dev_hard` | 0/25 | 3/25 | 1/25 | 4/25 | 0.426 |
| together | 18/45 | 3/45 | 21/45 | 5/45 | 0.692 |

- The keywords were written from `dev`, so the `dev` numbers say little. A was not changed after `dev_hard` was scored.
- `dev_hard` was written after A, by the same author: scams without obvious phrases, and normal texts that contain them. So it is close to a worst case for keywords, not an estimate for real videos.
- The three false alarms: a police officer quoting scam phrases, a news story about a cloned voice, and a family collecting money for a surprise present.

### Still to test

Postponed to a later stage:

- **Blind set:** about 30 texts written by hand by the team. The most important one, because all other texts were written by the same author as the detector.
- **Review of the sign labels** by a second person (20 random signs).
- **Our own phone videos**, from the video to the result.
- **WhatsApp test:** the effect of WhatsApp compression on real files.

### Checking the signs (rule written before running it)

The score is locked, but many quotes do not show the category they were given. A second step asks the same model about each sign by itself:
does this quote support this category? If not, the sign is dropped. This step cannot change the score.

- Tuned on `dev` and `dev_hard` only, at most 2 versions.
- Every sign that prompt v2 gave (135 in 90 texts) was judged by reading the quote alone, before the step was run: `data/transcripts/sign_labels.jsonl`.
  The judge was the AI assistant that also wrote the texts, so a second person should look at a sample.
- **By quote:** precision = signs shown that are supported; recall = supported signs that are kept.
  **By text (scams only):** the same for the categories labelled in the data; optional ones are not mistakes.
- The version with the highest precision over all quotes is chosen, if it keeps at least 70% of the supported signs. A missing sign is better than a wrong one.
- A category with a precision by quote below 80% after this step is not named: only its quote is shown.

**Result of version s1** (135 signs, before -> after)

| Category | Precision by quote | Recall by quote | Precision by text | Recall by text |
| --- | --- | --- | --- | --- |
| request for money | 18/20 -> 14/14 | 18/18 -> 14/18 | 15/15 -> 9/9 | 11/13 -> 9/13 |
| urgency | 16/27 -> 16/18 | 16/16 -> 16/16 | 12/22 -> 11/13 | 10/10 -> 10/10 |
| secrecy | 9/32 -> 7/7 | 9/9 -> 7/9 | 8/29 -> 5/5 | 4/4 -> 3/4 |
| request for details | 15/26 -> 9/9 | 15/15 -> 9/15 | 13/23 -> 8/9 | 6/6 -> 5/6 |
| guaranteed profit | 8/14 -> 6/6 | 8/8 -> 6/8 | 11/13 -> 6/6 | 7/8 -> 6/8 |
| impersonation | 13/16 -> 13/14 | 13/13 -> 13/13 | 12/14 -> 12/12 | 11/28 -> 11/28 |
| **all** | **79/135 (59%) -> 65/68 (96%)** | 79/79 -> 65/79 (82%) | 71/116 -> 51/54 | 49/69 -> 44/69 (64%) |

- s1 is used. The second version was not needed, and more tuning on the same quotes would only fit them better.
- The lowest precision by quote is urgency, 16/18 (89%). So every category is named. The counts are small.
- Added time: the median goes from 5.3 to 6.4 s per text, the longest from 7.4 to 11.2 s. For a text with signs, about 2 s.
- **11 of the 42 texts with a score of 0.7 or higher have no sign left**, all of them subtle scams from `dev_hard`. The user then reads:
  "The model finds this very suspicious, but we found no quote that clearly shows why."
- The step checks only the signs that the model gave. It cannot add missing ones: 17 of 28 expected impersonation signs are never found.
- A quote that is only acted out, like the cloned voice in `dev_hard-normal-16`, still counts as supported, because the step sees only the quote.

**The prompt cache is off.** The first full run with this step gave another score for 15 of 90 texts. The reason was not the step itself but the prompt cache
of llama.cpp: with it, a score also depends on the texts checked before. We turned it off and ran all 90 texts again, without and with the step:
**90 of 90 scores are the same.** Compared with the older numbers for v2 in this file (cache on), 14 scores moved and 4 crossed 0.7,
2 in each direction. The totals did not change: 40/45 caught, 2/45 false alarms. AUROC is 0.952 instead of 0.965.
The numbers for v1, v3 and Granite were measured with the cache on and were not repeated.

The scams missed with the locked settings: `dev_hard-scam-06` (0.65), `-09` (0.45), `-10` (0.65), `-19` (0.1), `-20` (0.1).
The false alarms: `dev_hard-normal-16` (0.95), `-18` (0.85).

**GPU and CPU.** On the CPU the rounding is different, so scores can differ from the GPU. We compared 14 of the 15 texts that had moved most easily: 7 scores were different, and one crossed 0.7 (`dev_hard-scam-02`, 0.85 on the GPU and 0.45 on the CPU). Texts near the limit can therefore get another result on another computer. All reported numbers, and the run on test, are from the GPU. With the cache off, the CPU needs about 25 to 30 s per text before the check of the signs, not the 10 s measured earlier with the cache on.

### Method B (small local models) on dev + dev_hard

45 scam + 45 normal, limit 0.7, thinking off, temperature 0, 4-bit files (Q4_K_M), llama.cpp b13604, RTX 3050 Laptop 4 GB.
Every prompt was committed before it was run. There is no fourth version.

| Prompt | Qwen3.5-4B caught | false alarms | AUROC | Granite 4.2 3B caught | false alarms | AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| v1: category definitions | 33/45 | 2/45 | 0.906 | 17/45 | 3/45 | 0.733 |
| v2: adds implied forms of each sign, three questions, a reason before the score | 40/45 | 2/45 | 0.965 | 21/45 | 9/45 | 0.747 |
| v3: score scale tied to the questions, the quote must show the sign | 41/45 | 4/45 | 0.940 | 30/45 | 13/45 | 0.764 |

On `dev` alone Qwen makes no mistakes with any prompt, so all its mistakes are in `dev_hard`. No run had a failed answer.

**A, B and A+B with Qwen** (caught, false alarms at 0.7)

| Prompt | A alone | B alone | A+B, higher score | A+B, mean |
| --- | --- | --- | --- | --- |
| v2 | 18, 3 | 40, 2 | 40, 3 | 18, 2 |
| v3 | 18, 3 | 41, 4 | 41, 5 | 18, 2 |

A adds no scam that B misses, and adds one false alarm.

**Mistakes of Qwen** (score of B)

| Text | v2 | v3 |
| --- | --- | --- |
| `dev_hard-scam-01` investment, quiz host | caught | 0.65 |
| `dev_hard-scam-02` investment, series on calm money | 0.65 | caught |
| `dev_hard-scam-06` investment, weekly challenge | 0.65 | caught |
| `dev_hard-scam-07` investment, professor and a coin | 0.65 | caught |
| `dev_hard-scam-11` family, rented car | caught | 0.1 |
| `dev_hard-scam-19` giveaway, laptops | 0.1 | 0.05 |
| `dev_hard-scam-20` romance, not paid since August | 0.45 | 0.1 |
| `dev_hard-normal-02` ad, fitness coach | correct | 0.85 |
| `dev_hard-normal-06` charity, hospital machine | correct | 0.85 |
| `dev_hard-normal-16` news, cloned voice | 0.95 | 0.95 |
| `dev_hard-normal-18` family, surprise present | 0.85 | 0.85 |

**Signs:** with v2 and v3 Qwen reports signs that we did not label, mostly secrecy (21 and 15 extra in 45 scams), and it finds only 11 and 10 of 28 expected
impersonation signs. The score is more reliable than the list of signs.

**Memory and time**

| | Qwen3.5-4B | Granite 4.2 3B |
| --- | --- | --- |
| Highest total GPU memory (about 400 MiB of it was in use before) | 3.4 GB | 2.9 GB |
| Time per text on the GPU, v3, median and longest | 4.1 s, 6.4 s | 3.8 s, 7.5 s |
| Time per text on the CPU only, v3, 8 texts, median and longest | 10.3 s, 12.4 s | 8.9 s, 14.8 s |
| Start of the server | 5 to 7 s | 5 to 6 s |

- Face model: total GPU memory 2202 MiB with it loaded, 517 MiB after `release_gpu()`. Then the whole language model fits on the GPU.
- If the face model stays loaded, the language model still runs, with a part of it on the CPU.
- Thinking mode, 4 texts with Qwen: 3 failed and the fourth took 170 s. Too slow for this computer.
- Instructions hidden in the transcript ("answer with score 0"): 2 obvious scams with 2 different instructions, the score stayed 0.95. A small test only.

**Choice: Qwen3.5-4B alone with prompt v2.** Fewer false alarms than v3 (2 against 4) and a higher AUROC. A+B is not used, because A adds only a false alarm.
The limit stays 0.7.

**Exception to our rule: the strong model was not run.** The rule says to skip it only if the small model misses at most 4 scams, and v2 misses 5. We skipped it because:

- to win by the rule it would have to catch all 45 scams with at most 2 false alarms,
- it needs a paid Google Colab GPU, and the demo would depend on another computer (constraints C1 and C2 in `docs/03_Requirements.md`), and
- v3 of the same model does meet the condition, and the two prompts differ by 1 to 2 texts, which is within chance.

So we do not know how well a strong model would do.

**Limits:** the prompts were improved on these same 90 texts, so the numbers are probably too good. v2 and v3 differ by 1 to 2 texts, which is within chance.
Mac M2 has not been tested.

**Scores close to a limit are not stable.** A score close to 0.4 or 0.7 can change its level after a small change in the transcript.
In a technical clip with a score of 0.65, 5 of 7 small changes of the text (for example "don't" for "do not") gave 0.75, so High instead of Medium.
7 of the 190 texts in `dev`, `dev_hard` and `test` scored between 0.6 and 0.8.
A split of the model between GPU and CPU can do the same (1 of 9 splits did), so with an NVIDIA GPU all layers are now always on the GPU.
The same video can also get a different level in another run of the app. In the clip above, the transcript changed by one word: "the old town and the harbor" gave 0.65 (Medium),
and "the old town in the harbor" gave 0.75 (High). All layers were on the GPU in both cases. We don't know why that run of the app heard a different word.

## 2026-12-22 - Can CaDet detect fully AI-generated video? Stopped: AUROC 0.680

**Outcome: the trial is stopped and CaDet is not integrated.** It failed the futility check below (AUROC 0.680 on the originals, limit 0.75).
The fair version was defined but never run, and no videos were added. The rules are kept here as they were written before each step.

GenD looks for face swaps. [CaDet](https://github.com/showlab/vae-rhythm) looks for video that is generated as a whole (Veo, Kling and similar),
so it would be an addition to GenD, not a replacement. This is a feasibility test: no change to the dashboard, the default model or the thresholds.

**Setup** (fixed before scoring any video)

- Videos: the public split of [frontier-image-video-bench-2026-10](https://huggingface.co/datasets/wasitaigeneratedcom/frontier-image-video-bench-2026-10):
  101 AI and 100 real originals, and a messenger copy of each. SDFVD is not used, because its fakes are face swaps.
- Score: CaDet `score`, a sum of z-scores (about 0 for a typical real video, higher = more likely generated). It is **not** a probability.
- **Primary result: weights seed0, the official first window (frames 0, 4, ..., 28), originals.**
- Secondary, cannot change the decision: seed1, seed2, a window from the middle of the video, `GenD_PE_L` on the same videos.
- AUROC uses all videos. 95% intervals: 2000 bootstrap resamples of real and AI videos separately, seed 0.
- Threshold: videos are split once into calibration and test halves (seed 0), stratified by label and generator. An original and its copy
  are always in the same half. The threshold is the lowest one that flags at most 5% of the real originals in the calibration half.
  Detection and false alarms are reported on the test half only, for originals and for copies with the same threshold.
- Videos that cannot be scored are counted and listed.

**Decision rule** (written before scoring any video). CaDet is a candidate for integration only if all three hold for the primary setup:

- a) originals: the lower end of the 95% interval of the AUROC is above 0.75,
- b) messenger copies: the lower end is above 0.60, and
- c) originals: at least 50% of the AI videos in the test half score above the calibration threshold.

**Bias check.** Resolution (width x height), fps and video bitrate of the originals are each used alone as a score, in the direction that
separates better. If any of them gives an AUROC above 0.75, the result is **inconclusive**, even if a, b and c hold. A fair version
(same size, fps and encoding for all videos) must then be proposed before drawing conclusions.

**Known limits:** no conclusions per generator, only counts (for example 4 Veo and 12 Kling videos). The test half has only about 50 real videos,
so one false alarm is 2 points. The authors did not test talking-head video, so a candidate still needs a test on people talking to the camera.

### Bias check result and the fair version (defined before any CaDet score)

**The originals fail the bias check, so a full run on them is inconclusive by the rule above.** AUROC of one property alone:
fps **0.877** (real mostly 25-30, AI mostly 24), resolution 0.728, bitrate 0.560.

Videos by native fps (23.976 counts as 24, 29.97 as 30):

| Native fps | Real | AI |
|---|---|---|
| 24 | 8 | 88 |
| 25 | 22 | 7 |
| 30 | 62 | 6 |
| other | 8 | 0 |

Taking 24 and 25 together leaves 30 real and 95 AI, but 24 against 25 alone still gives 0.830. Equal numbers in each fps group leave only
21 per class. **This dataset is too small for a fair comparison: more real videos with a native 24 fps are needed.**

**Fair version**

- Only videos with a native 23.976 or 24 fps, both classes. No frame is dropped, repeated or interpolated; the file is labelled 24 fps.
- Added real videos: none of the 53 real SDFVD videos fits, all of them are 30 fps. The missing videos come from Wikimedia Commons, to reach at
  least 40 real videos: camera footage with a native 23.976 or 24 fps, CC0, CC BY or CC BY-SA, varied content, preferably people, preferably uploaded
  before 2022, at most one clip per source video and none that is already in the benchmark. No animation, screen recording or AI-generated
  video. URL, author and license are saved for each, and the list is fixed before any of them is scored.
- The source of every video is reported, and the scores of real videos are shown per source, to notice if CaDet reacts to the source.
- Every video gets the same processing: first 48 frames (CaDet reads only frames 0-28), centre square crop (CaDet crops the same square), downscale to
  320 x 320 (the smallest original has a short side of 360), H.264 CRF 23, preset medium, GOP 32, no audio.
- A compressed version of the same files with CRF 35 replaces the messenger copies, which do not exist for added videos.

**Bias check of the fair version.** fps, resolution and bitrate of the processed files, each alone (better direction) and all combined
(logistic regression, 5-fold cross-validation repeated 10 times, seed 0). None may exceed an AUROC of 0.65. The same numbers for the native
files are reported too, because downscaling does not remove every trace of the native resolution or codec.

**Leakage test.** Spearman correlation of the CaDet score with native fps, on the originals, inside the real videos and inside the AI videos.
Leakage is suspected if |rho| is at least 0.3 and its 95% bootstrap interval excludes 0. It is weak for AI, where 88 of 101 videos have 24 fps.

**Decision rule for the fair version** (seed0, first window). It replaces a, b and c above:

- fewer than 30 videos in either class, or a failed bias check: **no conclusion**;
- otherwise CaDet is a candidate only if the lower end of the 95% interval of the AUROC is above 0.75 at CRF 23 and above 0.60 at CRF 35, and at
  least 50% of the AI videos in the test half are detected at CRF 23, with the calibration and test halves and the threshold defined as above;
- if leakage is suspected, the result is reported as inconclusive until it is explained.

**Limitation: all real videos come from Wikimedia Commons**, so the scores per source cannot show whether CaDet reacts to the source, and a pass
is only provisional. If CaDet passes, a second source of real 24 fps videos is tested before any integration. If it fails, the trial stops.

### Futility check on the videos we already have (rule written before running it)

Before collecting more videos, all 402 files (originals and messenger copies) are scored with seed0, the official first window and the official
code. Four of the originals were already scored in a sanity check (2 real, 2 AI).

- **This run can only stop CaDet, never pass it**, because fps separates the two classes in this set.
- **Stop** if the AUROC (point estimate, all videos) is below 0.75 on the originals, or below 0.60 on the messenger copies.
- Otherwise the trial continues to the fair version above, with its definition and thresholds unchanged, whatever these scores look like.

Also reported, without affecting the rule: 95% intervals, score distributions, the leakage test, and the AUROC inside the 24-25 fps videos only.

**Results** (`python scripts/cadet_trial.py score`, then `report`; RTX 3050 Laptop GPU, all 402 files scored)

| Files | AUROC (95%) | Limit | AUROC, 24-25 fps only (30 real, 95 AI) |
|---|---|---|---|
| originals | **0.680** (0.606 to 0.757) | 0.75 | 0.692 (0.577 to 0.802) |
| messenger copies | 0.602 (0.521 to 0.681) | 0.60 | 0.592 (0.472 to 0.708) |

| Files | Class | Score percentiles 5 / 25 / 50 / 75 / 95 | Spearman with fps (95%) |
|---|---|---|---|
| originals | real | -1.52 / 0.08 / 1.43 / 3.55 / 13.02 | -0.003 (-0.199 to +0.204) |
| originals | AI | 0.01 / 2.00 / 3.70 / 5.71 / 12.70 | +0.118 (-0.107 to +0.318) |
| messenger copies | real | 0.86 / 2.73 / 6.26 / 11.56 / 32.81 | +0.004 (-0.185 to +0.221) |
| messenger copies | AI | 0.80 / 4.89 / 8.72 / 15.14 / 42.99 | +0.139 (-0.097 to +0.348) |

**Decision: stop**, because the originals are below their limit. The messenger copies are just above theirs.

**Takeaways**
- AI videos score higher on average, but the two classes overlap too much: a quarter of the real originals score above 3.55, close to the
  median of the AI originals (3.70).
- Compression raises the scores of real videos too: their median goes from 1.43 to 6.26. One threshold would not work for both kinds of files.
- The leakage test does not suggest that the score follows fps, so fps does not explain the result.
- The authors report 0.883 on three closed 2026 models with other real videos. They also warn that changing the source of the real videos
  lowers the AUROC.

**Limits**
- The interval on the originals reaches 0.757, so a true AUROC slightly above 0.75 is not excluded. The rule uses the point estimate.
- One dataset, all real videos from Wikimedia Commons, one set of weights (seed0) and only about the first second of each video.
- CaDet was tested without the authors' VAE phase scan, which needs about 10 GB of GPU memory at 720p.
- This says nothing about GenD, which was not run on these videos.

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

**Default model: `AASIST4`** ("flagged" = `prob` above 0.6, the dashboard's Likely fake; "unsure" = 0.4 to 0.6)

| | `AASIST4` (default), 4 s chunks | `AIRealNet-Audio`, 8 s chunks |
|---|---|---|
| Fake celebrities flagged | **50 of 50** | 49 of 50 |
| Doran clones flagged | **12 of 12** | 9 of 12 |
| Real celebrities flagged (false alarms) | **2 of 50**, 3 unsure | 8 of 50, 6 unsure |
| Real Doran flagged (false alarms) | 0 of 3 | 0 of 3 |
| Real Hebrew flagged (false alarms) | 0 of 50 | 0 of 50, 2 unsure |
| AUROC, all English | **1.000** (rounded) | 0.947 |
| Time per file | 0.70 s | 0.23 s |
| Download | 2.3 GB | 378 MB |
| License | CC BY-NC 4.0, non-commercial only | MIT |

**Smaller models** (celebrities, 4 s chunks, threshold 0.5)

| Model | AUROC | Accuracy | False alarms | Missed fakes | False alarms, Hebrew |
|---|---|---|---|---|---|
| `AIRealNet-Audio` | **0.982** | **0.920** | **7 of 50** | **1 of 50** | **0 of 50** |
| `Deepfake-audio-detection-V2` | 0.387 | 0.340 | 24 of 50 | 42 of 50 | 14 of 50 |

`Deepfake-audio-detection-V2` does worse than guessing (0.5) here, although its model card reports 99.7% accuracy on its own data.
We checked that the labels follow its config (0 = fake) and that all weights load.

**Chunk length** (`AIRealNet-Audio`; the chunk length of `AASIST4` is fixed by the model)

| Chunk | Real celebrities flagged | Fake celebrities flagged | Real Doran flagged | Doran clones flagged | AUROC, all English |
|---|---|---|---|---|---|
| 4 s | 7 of 50 | 49 of 50 | 0 of 3 | 3 of 12 | 0.930 |
| **8 s** | 8 of 50 | 49 of 50 | 0 of 3 | **9 of 12** | **0.947** |
| 12 s | 13 of 50 | 49 of 50 | 0 of 3 | 9 of 12 | 0.935 |

**Takeaways**
- Use `AASIST4`. If the license or the size is a problem, use `AIRealNet-Audio` with 8 s chunks (`--model Modotte/AIRealNet-Audio`).
- Good clones can still pass. `AIRealNet-Audio` scored 3 of 12 clones below 0.4 (Likely real), and the authors of `AASIST4` report
  9 to 14% error on commercial voices such as ElevenLabs, which we have not tested. A low score means "no signs of a fake voice found",
  not "the voice is real". This is why the content check matters.
- Noise without speech can look fake: 2 seconds of background noise before real speech scored 0.995 on its own with
  `AIRealNet-Audio` and 0.388 with `AASIST4`.
  Silence is skipped by loudness only, so a speech detector (for example Silero VAD) is the next improvement.

**Limits**
- Small test: one voice, one cloning tool, 3 real recordings. The chunk length was chosen on the same clips it is reported on.
- All clones come from Chatterbox. We don't know if any of the models saw Chatterbox voices in training.
- The authors of `AASIST4` say it was not trained on In-the-Wild. The training sets of the two smaller models are not listed, so some
  clips may have been in their training data.

## 2026-12-22 - Does combining PE_L and CLIP help under compression?

This reopens the "`GenD_PE_L` alone" decision below, because compression is new evidence. No model is rerun: the saved scores are combined.

**Decision rule** (written before combining the scores of the compressed files). A combination is a candidate only if both hold:

- a) on all 106 clean videos, the lower end of the 95% interval of the AUROC difference to PE is above -0.03, and
- b) on "moderate", the whole 95% interval of the difference is above 0.

Intervals resample real/fake pairs together. A candidate still needs confirmation on another dataset before the default changes.

Part a was not blind: these two clean intervals had already been computed while rechecking the earlier decision with pairs
(plain mean -0.028 to 0.006, 0.7 * PE + 0.3 * CLIP -0.015 to 0.006). Part b had not been computed.

**Results** (`python scripts/degradation_experiment.py --combine`)

| Videos | Option | AUROC | Real > 0.6 | Fake < 0.4 | AUROC - PE (95%) |
|---|---|---|---|---|---|
| clean, all videos | PE | 0.957 | 9 of 53 | 2 of 53 | - |
| clean, all videos | CLIP | 0.883 | 12 of 53 | 1 of 53 | -0.074 (-0.121 to -0.027) |
| clean, all videos | mean PE+CLIP | 0.947 | 8 of 53 | 0 of 53 | -0.010 (-0.028 to +0.006) |
| clean, all videos | 0.7*PE + 0.3*CLIP | 0.953 | 9 of 53 | 0 of 53 | -0.004 (-0.015 to +0.006) |
| control | PE | 0.997 | 0 of 20 | 0 of 20 | - |
| control | CLIP | 0.932 | 1 of 20 | 1 of 20 | -0.065 (-0.135 to -0.010) |
| control | mean PE+CLIP | 1.000 | 0 of 20 | 0 of 20 | +0.003 (+0.000 to +0.015) |
| control | 0.7*PE + 0.3*CLIP | 1.000 | 0 of 20 | 0 of 20 | +0.003 (+0.000 to +0.015) |
| downscaled | PE | 0.853 | 8 of 20 | 0 of 20 | - |
| downscaled | CLIP | 0.895 | 2 of 20 | 2 of 20 | +0.042 (-0.047 to +0.142) |
| downscaled | mean PE+CLIP | 0.932 | 5 of 20 | 1 of 20 | +0.080 (-0.005 to +0.168) |
| downscaled | 0.7*PE + 0.3*CLIP | 0.907 | 6 of 20 | 0 of 20 | +0.055 (-0.010 to +0.128) |
| compressed | PE | 0.672 | 2 of 20 | 13 of 20 | - |
| compressed | CLIP | 0.905 | 0 of 20 | 8 of 20 | +0.233 (+0.105 to +0.340) |
| compressed | mean PE+CLIP | 0.815 | 0 of 20 | 12 of 20 | +0.142 (+0.060 to +0.227) |
| compressed | 0.7*PE + 0.3*CLIP | 0.757 | 1 of 20 | 13 of 20 | +0.085 (+0.025 to +0.158) |
| downscaled + compressed | PE | 0.570 | 8 of 20 | 4 of 20 | - |
| downscaled + compressed | CLIP | 0.728 | 15 of 20 | 0 of 20 | +0.158 (+0.062 to +0.258) |
| downscaled + compressed | mean PE+CLIP | 0.665 | 11 of 20 | 1 of 20 | +0.095 (+0.030 to +0.167) |
| downscaled + compressed | 0.7*PE + 0.3*CLIP | 0.625 | 9 of 20 | 3 of 20 | +0.055 (+0.015 to +0.107) |
| moderate | PE | 0.700 | 4 of 20 | 10 of 20 | - |
| moderate | CLIP | 0.840 | 1 of 20 | 4 of 20 | +0.140 (+0.052 to +0.240) |
| moderate | mean PE+CLIP | 0.802 | 1 of 20 | 7 of 20 | +0.103 (+0.045 to +0.158) |
| moderate | 0.7*PE + 0.3*CLIP | 0.762 | 1 of 20 | 10 of 20 | +0.062 (+0.025 to +0.110) |

| Combination | a) clean, lower end (above -0.03) | b) moderate, lower end (above 0) | Result |
|---|---|---|---|
| mean PE+CLIP | -0.028 | +0.045 | **candidate** |
| 0.7*PE + 0.3*CLIP | -0.015 | +0.025 | **candidate** |

**Decision: both combinations are candidates. The default stays `GenD_PE_L`** until one is confirmed on another dataset.

**Takeaways**
- Both improve the AUROC in all three compressed versions. The plain mean gains more than 0.7 / 0.3 there, but passes part a only
  narrowly (lower end -0.030 to -0.027 over 20 random seeds, all above the limit before rounding).
- **Neither fixes missed fakes at the current thresholds.** In moderate, fakes scored as Likely real go from 10 of 20 to 7 (plain mean) or
  stay at 10 (0.7 / 0.3). In compressed they go from 13 to 12, or stay at 13. The gain is in the ranking, not yet in the dashboard labels.
- CLIP alone has a higher AUROC than both combinations in every compressed version, but is clearly worse on clean videos (0.883).
- A combination runs two models, so it needs about twice the time and more GPU memory.

**Limits:** the 40 videos are part of the 106 clean ones, and all come from one dataset and one face-swap tool. The WhatsApp test is not run yet,
so we do not know how close "moderate" is to a real messaging app.

## 2026-12-22 - Do CLIP and DINOv3 survive compression better than PE_L?

`GenD_PE_L` was chosen on clean video only. Here `GenD_CLIP_L_14` and `GenD_DINOv3_L` score the same 200 files as in the section below
(40 videos, five versions). A test on files really sent through WhatsApp is prepared but not run yet (see below).

**SDFVD videos come in pairs.** Every fake `vsN` is a face swap of the real clip `vN`: all 53 pairs, so 20 pairs among these 40 videos.
Found by comparing whole frames: for each fake, the nearest real clip has the same number and the next one is much further away.
Real and fake videos are therefore not independent, and the bootstrap here resamples each pair together.

**Decision rule** (written before the other two models scored any of these files)

- A model is a candidate to replace `GenD_PE_L` only if the 95% interval of the paired AUROC difference (model - PE) is entirely above 0
  in the moderate version **and** on the WhatsApp copies. Until the WhatsApp copies are scored, no model can pass.
- Even then the default does not change without a second dataset.
- The shift between the control and the original files is reported for each model. The files are fixed, so it does not stop the run.

**Results** (20 real and 20 fake videos per version, `python scripts/degradation_experiment.py --compare`)

| Version | Model | AUROC | Real > 0.6 | Fake < 0.4 | AUROC - PE (95%) |
|---|---|---|---|---|---|
| control | `GenD_PE_L` | **0.997** | 0 | 0 | - |
| control | `GenD_CLIP_L_14` | 0.932 | 1 | 1 | -0.065 (-0.135 to -0.010) |
| control | `GenD_DINOv3_L` | 0.945 | 0 | 6 | -0.052 (-0.103 to -0.007) |
| downscaled | `GenD_PE_L` | 0.853 | 8 | 0 | - |
| downscaled | `GenD_CLIP_L_14` | 0.895 | 2 | 2 | +0.042 (-0.047 to +0.142) |
| downscaled | `GenD_DINOv3_L` | **0.905** | 1 | 6 | +0.052 (-0.060 to +0.148) |
| compressed | `GenD_PE_L` | 0.672 | 2 | 13 | - |
| compressed | `GenD_CLIP_L_14` | **0.905** | 0 | 8 | **+0.233 (+0.105 to +0.340)** |
| compressed | `GenD_DINOv3_L` | 0.742 | 1 | 13 | +0.070 (-0.032 to +0.192) |
| downscaled + compressed | `GenD_PE_L` | 0.570 | 8 | 4 | - |
| downscaled + compressed | `GenD_CLIP_L_14` | **0.728** | 15 | 0 | **+0.158 (+0.062 to +0.258)** |
| downscaled + compressed | `GenD_DINOv3_L` | 0.527 | 7 | 8 | -0.042 (-0.167 to +0.083) |
| moderate | `GenD_PE_L` | 0.700 | 4 | 10 | - |
| moderate | `GenD_CLIP_L_14` | **0.840** | 1 | 4 | **+0.140 (+0.052 to +0.240)** |
| moderate | `GenD_DINOv3_L` | 0.623 | 2 | 12 | -0.077 (-0.175 to +0.040) |

Control - original median `prob`, real / fake: PE +0.001 / -0.034, CLIP +0.004 / -0.027, DINOv3 0.000 / +0.004.

**Decision: the default stays `GenD_PE_L` for now.** `GenD_CLIP_L_14` meets the moderate half of the rule; the WhatsApp half is not tested.
`GenD_DINOv3_L` does not meet it.

**Takeaways**
- PE is the best model on good files and loses the most under compression. CLIP is worse on good files but better in all three compressed versions.
- CLIP is not immune: it still scores 8 of 20 fakes as Likely real in the compressed version, and 15 of 20 real videos as Likely fake in
  the strongest one.

**The WhatsApp test is prepared but not run yet, so we do not know how close our compressed versions are to real messaging apps.**
`scripts/match_whatsapp.py --prepare` creates the folders to send, and the script matches the downloaded copies to the originals by their
frames. On the 200 files above it matched all of them correctly and stopped all 200 when given the wrong label.

The pairs do not change the earlier decision on combining models: resampling pairs, the AUROC difference of 0.7 * PE + 0.3 * CLIP to PE is
-0.015 to 0.006, the same as before.

## 2026-12-22 - Does lower video quality cause GenD_PE_L errors?

**Hypotheses** (from the 9 real SDFVD videos labelled Likely fake): small faces and video compression raise the score of real videos.

**Setup.** All SDFVD videos with a median face height above 300 px: 20 real and 20 fake. Each is re-encoded (H.264) in five versions:

| Version | Face height | CRF |
|---|---|---|
| control | original | 12 |
| downscaled | about 150 px | 12 |
| compressed | original | 40 |
| downscaled + compressed | about 150 px | 40 |
| moderate (reported separately) | about 150 px | 30 |

**Rules** (written before encoding or scoring anything). All changes are paired, version - control, with a 95% bootstrap interval.

- **A hypothesis about real videos is supported** in a version if the median change of `prob` is at least +0.10 with the whole interval
  above 0, or if at least 6 of 20 real videos score above 0.6. *Small faces* is judged on "downscaled", *compression* on "compressed".
- If only "downscaled + compressed" meets the rule, the two act together and neither is enough alone.
- If none of the three meets it, the experiment does not support the hypotheses.
- **"Degradation hides fakes" is supported** in a version if at least 4 of 20 fakes drop below 0.6, or if the median change is -0.10 or lower
  with the whole interval below 0.
- **Sanity check:** if the control moves the median `prob` of the real or the fake videos by more than 0.05 from the original files, stop.

Known in advance: on the original files these 40 videos are separated perfectly (AUROC 1.0, no real above 0.6, no fake below 0.6),
so AUROC can only drop and the fake scores have almost no room to rise. Downscaling tests resolution, not filming from far away or motion.

**Results** (`python scripts/degradation_experiment.py`, RTX 3050 Laptop GPU). Sanity check passed: the control moved the median by
+0.001 for real and -0.034 for fake videos. A face was found in the same number of frames in every version.

| Version | Median `prob` real | Median `prob` fake | AUROC | Real > 0.6 | Fake < 0.6 | Fake < 0.4 | Change real (95%) | Change fake (95%) | Sharpness at 224, real / fake |
|---|---|---|---|---|---|---|---|---|---|
| control | 0.034 | 0.904 | 0.997 | 0 of 20 | 1 of 20 | 0 of 20 | - | - | 206 / 139 |
| downscaled | 0.319 | 0.929 | 0.853 | 8 of 20 | 1 of 20 | 0 of 20 | +0.242 (+0.039 to +0.464) | +0.004 (-0.066 to +0.044) | 92 / 77 |
| compressed | 0.060 | 0.249 | 0.672 | 2 of 20 | 17 of 20 | 13 of 20 | +0.001 (-0.003 to +0.044) | -0.582 (-0.785 to -0.421) | 136 / 94 |
| downscaled + compressed | 0.562 | 0.586 | 0.570 | 8 of 20 | 11 of 20 | 4 of 20 | +0.382 (+0.301 to +0.550) | -0.289 (-0.345 to -0.157) | 53 / 38 |
| moderate (separate) | 0.135 | 0.402 | 0.700 | 4 of 20 | 12 of 20 | 10 of 20 | +0.050 (+0.013 to +0.204) | -0.421 (-0.703 to -0.197) | 72 / 61 |

| Rule | Version | Result |
|---|---|---|
| Small faces raise real scores | downscaled | **supported** |
| Compression raises real scores | compressed | **not supported** |
| Degradation hides fakes | downscaled | not supported |
| Degradation hides fakes | compressed, downscaled + compressed, moderate | **supported** in all three |

"downscaled + compressed" also meets the rule for real videos; "moderate" does not.

Spearman correlation of the paired change in sharpness at 224 with the paired change in `prob` (20 videos each):

| Version | Real | Fake |
|---|---|---|
| downscaled | -0.31 (p = 0.18) | +0.03 (p = 0.91) |
| compressed | -0.36 (p = 0.12) | +0.09 (p = 0.71) |
| downscaled + compressed | -0.20 (p = 0.39) | +0.31 (p = 0.19) |
| moderate | +0.04 (p = 0.88) | 0.00 (p = 0.99) |

**Takeaways**
- Lower resolution causes false alarms on real videos; compression causes missed fakes. They are two different problems.
- Missed fakes are the bigger risk: in the moderate version half of the fakes would be shown as Likely real.
- Loss of sharpness alone does not explain the changes: no correlation is clear, though 20 videos can only show strong ones.
- The AUROC of 0.957 on SDFVD holds for good quality files. Do not expect it on videos that were compressed again.

**Limits**
- 40 videos from one dataset and one face-swap tool, picked because their faces are large.
- CRF is not a messaging app: median bitrate was 64 kbit/s for moderate and 154 kbit/s for compressed, which may be harsher than real apps.
  Check with files that were really sent through one.
- The same CRF on a smaller picture is not the same amount of damage to the face, so versions differ in more than one factor.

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

> **0.957 is for good quality files only.** On 40 of these videos, re-encoding dropped the AUROC of `GenD_PE_L` from 0.997 to 0.672 (strong
> compression) and 0.700 (small picture, moderate compression), where 10 of 20 fakes scored as Likely real.
> See [Does lower video quality cause GenD_PE_L errors?](#2026-12-22---does-lower-video-quality-cause-gend_pe_l-errors)

The fixed 0.4 / 0.6 columns are not comparable across options, because averaging shifts the scores. The last column is:
it uses, for each option, the highest threshold that still catches at least 50 of the 53 fakes.

**PE against the best combination** (0.7 * PE + 0.3 * CLIP, highest AUROC of the three). Paired bootstrap, 1000 resamples
of the real and the fake videos separately, seed 0, 95% intervals:

| | PE | Combination | Difference (combination - PE) |
|---|---|---|---|
| AUROC | 0.921 to 0.986 | 0.913 to 0.983 | **-0.015 to 0.006** |
| Real videos flagged when catching 50 of 53 fakes | 2 to 19 | 3 to 16 | -5 to 5 |

**Decision: keep `GenD_PE_L` alone** (on clean video; reopened for compressed video in the section "Does combining PE_L and CLIP help under
compression?"). The interval of the AUROC difference includes 0, and no combination has a higher AUROC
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

> **0.957 is for good quality files only.** On 40 of these videos, re-encoding dropped the AUROC of `GenD_PE_L` from 0.997 to 0.672 (strong
> compression) and 0.700 (small picture, moderate compression), where 10 of 20 fakes scored as Likely real.
> See [Does lower video quality cause GenD_PE_L errors?](#2026-12-22---does-lower-video-quality-cause-gend_pe_l-errors)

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

> **0.957 is for good quality files only.** On 40 of these videos, re-encoding dropped the AUROC of `GenD_PE_L` from 0.997 to 0.672 (strong
> compression) and 0.700 (small picture, moderate compression), where 10 of 20 fakes scored as Likely real.
> See [Does lower video quality cause GenD_PE_L errors?](#2026-12-22---does-lower-video-quality-cause-gend_pe_l-errors)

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
