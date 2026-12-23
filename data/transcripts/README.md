# Transcript sets for the content check

Short texts, scam and normal, for testing the scam signs (R6 and Q4 in `docs/03_Requirements.md`). English only, text only.

| File | Scam | Normal | Use |
| --- | --- | --- | --- |
| `dev.jsonl` | 20 (5 core) | 20 (12 hard) | Writing keywords and prompts, choosing settings |
| `dev_hard.jsonl` | 25 (8 core) | 25 (25 hard) | Choosing the model. Subtle scams (no obvious phrases, slow trust building, implied requests) and hard normal texts. Keywords are not tuned on it |
| `test.jsonl` | 50 (13 core) | 50 (32 hard) | Run once on 2026-12-23, after the settings were locked. Do not tune on it |
| `blind.jsonl` | about 15 | about 15 | Written by hand by the team. Added only after the settings are locked, reported separately |

**All dev, dev_hard and test texts were written by an AI assistant (Claude), not taken from real videos.** People and brands in them are
invented (any match with a real person is by chance), except for well-known organizations that scammers often pretend to be (for example Microsoft or Medicare).

`sign_labels.jsonl` is not a test set. It lists the signs that the locked prompt gave on `dev` and `dev_hard`, and if each quote supports its
category (judged by the AI assistant). It is used by `scripts/evaluate_signs.py`.

Check the files: `python scripts/prepare_transcripts.py check`

## Format

One JSON object per line:

| Field | Meaning |
| --- | --- |
| `id` | For example `test-scam-07` |
| `label` | `scam` or `normal` |
| `type` | Scam: `investment`, `family_emergency`, `bank_police`, `giveaway`, `romance`, `tech_support`. Normal: the topic |
| `core` | `true` for the main case of the project: a celebrity or expert recommends an investment. Only for `investment` scams |
| `hard` | `true` for normal texts that are easy to mistake for a scam: `ad`, `charity`, `bank_safety`, `scam_news`, `small_favour`, `finance_education`, `company_results` |
| `channel` | `video`: a person talks to the camera or leaves a recorded message. `call`: a live conversation, only one side is heard. At least 70% of each label is `video` |
| `style` | `clean`, or `asr`: looks like real speech-to-text (missing punctuation, filler words, a few misheard words) |
| `source` | Source type, see below |
| `categories` | The signs we expect to be found. In `dev_hard` most signs are only implied, so this list can be empty. `null` for normal texts: a real charity also asks for money, so signs there are not mistakes by themselves |
| `optional_categories` | Signs that are only implied. Finding one is not a mistake, and missing one is not a mistake. `null` for normal texts |
| `sentences` | `[{"start", "end", "text"}]`, like the output of `utils/transcriber.py` |

The times are invented: 0.4 seconds per word, and the text is split by the same function the app uses. So an `asr` text is split only at pauses.

## Categories

| Category | Counts when the speaker |
| --- | --- |
| `request for money` | asks for a payment, transfer, deposit, loan, cash, crypto or gift cards |
| `urgency` | pushes to act now or within a short time, or threatens |
| `secrecy` | asks not to tell someone, or to lie about the reason |
| `request for details` | asks for personal or bank details, card numbers, passwords, codes, or access to the computer. Only paying by card is `request for money` |
| `guaranteed profit` | promises a sure profit, or says there is no risk |
| `impersonation` | says they are a known person, a relative, a company or an authority. An invented online partner does not count, and an expert who is not said to be famous is optional |

## Sources

`own` = our own idea. The others mean that the tactic is described in a public warning of the US Federal Trade Commission (read on 2026-12-22);
the wording is ours. For normal texts, it means that the advice or the news story is about that kind of scam.

| Source | Page |
| --- | --- |
| `ftc-crypto` | https://consumer.ftc.gov/articles/what-know-about-cryptocurrency-scams |
| `ftc-investment` | https://consumer.ftc.gov/articles/investment-scams |
| `ftc-emergency` | https://consumer.ftc.gov/articles/scammers-use-fake-emergencies-steal-your-money |
| `ftc-government` | https://consumer.ftc.gov/articles/how-avoid-government-impersonation-scam |
| `ftc-prize` | https://consumer.ftc.gov/articles/fake-prize-sweepstakes-lottery-scams |
| `ftc-romance` | https://consumer.ftc.gov/articles/what-know-about-romance-scams |
| `ftc-tech` | https://consumer.ftc.gov/articles/how-spot-avoid-and-report-tech-support-scams |
| `ftc-general` | https://consumer.ftc.gov/articles/how-avoid-scam |

## Blind set (for the team)

About 30 texts written by hand, so that we also test on texts that the author of the detector has never seen.

**Rules**

- About 15 scam and 15 normal, mostly a person talking to the camera. Please include some celebrity or expert investment scams, and normal texts that are easy to mistake for a scam.
- Write them yourselves, without an AI tool, and without reading the other files in this folder first. Real scams you have seen are the best source; remove names and numbers.
- 15 to 140 words each. The app accepts up to 60 seconds.
- **Keep the file outside the project folder, and do not push it or paste it into a chat, until the settings are locked in a commit.**

**How to write it:** a CSV file (Excel: save as "CSV UTF-8") with two columns. The script adds the times and the ids.

```csv
label,text
scam,"Write the text here. Use normal punctuation."
normal,"um or write it like speech to text | and put a line like this where the speaker pauses"
```

- `label`: `scam` or `normal`. Mix the order.
- `text`: in quotes. `|` = a pause of more than one second (optional).

The other columns (`id`, `type`, `core`, `hard`, `channel`, `style`, `source`, `categories`, `optional_categories`) are optional.
They are filled in after the settings are locked, and before the blind set is scored, so the scores cannot influence them.

Check the file on your own computer. The script prints only counts and format errors, not the texts:

```bat
python scripts/prepare_transcripts.py build C:\path\outside\the\project\blind.csv C:\path\outside\the\project\blind.jsonl
```

After the lock, copy `blind.jsonl` to this folder.

## Bias check

Simple properties must not give the label away. AUROC of each one alone (0.5 = no information, our limit is 0.65), printed by the `check` command:

| Set | Number of words | Number of sentences | `asr` style | `call` |
| --- | --- | --- | --- | --- |
| dev | 0.53 | 0.57 | 0.50 | 0.50 |
| dev_hard | 0.52 | 0.57 | 0.52 | 0.50 |
| test | 0.57 | 0.50 | 0.52 | 0.52 |

## Limits

- We wrote the texts ourselves, so real scams may be harder to catch.
- One author wrote dev, test and later the detector. Results on `test.jsonl` may be too good, mostly for the keyword method. The blind set is there to show this.
- The `asr` texts imitate speech-to-text mistakes. They are not real Whisper output.
