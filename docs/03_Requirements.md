# Requirements – Deepfake Scam Video Detection

Yuval Dror, Doran Cordova, Liam Zimmermann · December 2026

## 1. Scope and stakeholders

The first version lets a regular user upload a short video of a person speaking and get a scam risk score with reasons.

**Intended user:** a regular person who receives a suspicious video, for example a celebrity recommending an investment, or someone they know asking for money.

**Core journey:**

1. The user uploads a video.
2. The system checks the face in the video.
3. The system converts the speech to text and checks it for scam signs.
4. The user sees one risk level (Low, Medium or High) and the reasons for it.

**Excluded from the first version:** live video calls, videos with no person speaking, fully AI-generated scenes, Hebrew speech, the voice check, and reporting scams to the authorities.

| Stakeholder | Question | What we need to learn |
|---|---|---|
| Regular user | How do you decide today if a video is real? | Which reasons in the result they understand and trust |
| Course team | Where will the demo run, and what accuracy is enough? | Demo environment and agreed targets |
| Dataset owners | What are the terms of use? | If we may store, share or show the videos |

## 2. User stories

- **US1:** As a user, I want to upload a suspicious video so that I can find out if it is a scam before I act on it.
- **US2:** As a user, I want to see why the video was marked as risky so that I can decide if I trust the result.
- **US3:** As a user, I want a clear message when my video cannot be checked so that I know what to do next.
- **US4:** As a user, I want to see the videos I checked before so that I can compare results.

**Boundaries of US1:** the video must be MP4, MOV or WEBM, up to 60 seconds and 100 MB, with one person speaking English. A video with no face or no speech is still checked, but only with the part that applies, and the user is told.

## 3. Functional requirements

Nine requirements are Must for the first version. The rest are added only if time allows.

| ID | Requirement | Acceptance check | Priority |
|---|---|---|---|
| R1 | Upload a video from a web page | A valid video is accepted and analysis starts | Must |
| R2 | Reject invalid files with a clear message | Wrong format, over 60 s or over 100 MB shows the reason, and nothing is analyzed | Must |
| R3 | Detect the face in the video frames | On 10 test videos with one face, the face is found in at least 90% of sampled frames | Must |
| R4 | Face check: give a fake probability between 0 and 1 | The value is returned for every video with a face | Must |
| R5 | Convert the speech to text | On 10 English test videos, the word error rate is below 15% | Must |
| R6 | Content check: give a scam score and list the scam signs found | A known scam script returns a high score and names at least one sign | Must |
| R7 | Combine both checks into one risk level (Low, Medium, High) | The same input always gives the same level, following the documented rule | Must |
| R8 | Show a result page with the risk level and the reasons | Each reason on the page matches a check result | Must |
| R9 | Handle a video with no face or no speech | The missing check is skipped and the page says so | Must |
| R10 | Show a history of checked videos in the session | Each checked video appears with its result | Should |
| R11 | Highlight the most suspicious frames | The frames with the highest fake probability are shown | Should |
| R12 | Voice check: detect a fake voice | Tested on FakeAVCeleb audio | Could |
| R13 | Support Hebrew speech | A Hebrew test video gets a correct transcript | Could |
| R14 | Browser extension and live calls | Not in this project | Later |

## 4. Acceptance criteria and failure cases

The core journey (R1, R6, R7, R8) is tested with the cases below.

**R1 and R8 – check a valid video**

- **Given** a 30-second MP4 video of a person speaking English
- **When** the user uploads it
- **Then** the system shows a result page with a risk level and at least one reason

**R6 – detect a scam script**

- **Given** a video where the speaker asks to transfer money urgently to join an investment
- **When** the content check runs
- **Then** the scam score is 0.7 or higher, and the reasons include "request for money" and "urgency"

**R7 – combine the checks (first rule)**

- **High** if the face score or the content score is 0.7 or higher
- **Medium** if one of them is between 0.4 and 0.7
- **Low** otherwise

The thresholds will be tuned after testing and recorded in the design document.

| Case | Expected behavior | Evidence |
|---|---|---|
| File is a PDF, not a video | Show "unsupported format", no analysis runs | Upload test, no result saved |
| Video longer than 60 seconds | Show "video too long" with the limit | Upload test |
| No face in the video | Skip the face check; result says "no face found" | Result page shows only the content check |
| No speech in the video | Skip the content check; result says "no speech found" | Result page shows only the face check |
| Speech-to-text or LLM service fails | Show a clear error and no risk level | No false "Low" result is shown |

## 5. Quality requirements and constraints

The targets below are our proposal and will be confirmed with the lecturer.

| ID | Quality requirement | Target | How we measure |
|---|---|---|---|
| Q1 | Processing time | 95% of 30-second videos get a result within 60 seconds | 20 test videos on the demo machine, time recorded per video |
| Q2 | Face check on known fakes | AUC of 0.85 or higher | FaceForensics++ test split |
| Q3 | Face check on new fakes | Reported, no fixed target | Celeb-DF, model not trained on it |
| Q4 | Content check | Catches at least 80% of scam scripts, with at most 20% false alarms | 50 scam and 50 normal transcripts |
| Q5 | Privacy | Uploaded videos are deleted within 1 hour and never used for training | Check storage after the time limit |

**Constraints:**

- **C1 – Budget:** no paid services. Training runs on free GPU time (Google Colab or Kaggle).
- **C2 – Demo environment:** the full system must run on one machine or one cloud server for the presentation.
- **C3 – Data terms:** the deepfake datasets are for research only, so we will not publish their videos in the repository.
- **C4 – Language:** the first version supports English speech only.

## 6. Open questions

- Which accuracy targets (Q2, Q4) does the lecturer accept?
- Where will the demo run: a team laptop, a college server, or a free cloud server?
- Which LLM do we use for the content check: an open model we run ourselves, or a free API tier?
- Where do we get real scam scripts for the Q4 test set (news reports, public warnings, or scripts we write)?
