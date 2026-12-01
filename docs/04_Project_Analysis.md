# Project Analysis – Deepfake Scam Video Detection

Yuval Dror, Doran Cordova, Liam Zimmermann · December 2026

## 1. Alternatives

We compared five ways to help a user with a suspicious video, and chose to build a tool with a face check and a content check. The full evidence is in our Review and Alternatives document.

| # | Solution | User value | Delivery effort | Main constraint or risk |
|---|---|---|---|---|
| 1 | No tool: the user judges by eye or calls back | Low: good deepfakes fool people | None | Not a solution for good fakes |
| 2 | Paid tool (McAfee Scam Detector) | High, but paid | None for us | Closed, accuracy unknown, costs money |
| 3 | Free open-source models (TrueMedia) | Medium: face check only | Low | Not maintained, no content check |
| 4 | Our tool, face check only | Medium | Medium | Weak on new kinds of fakes |
| 5 | **Our tool, face + content check (chosen)** | High: catches a scam even when the face looks real | High: two models to connect | Needs GPU time and dataset access |

**Justified choice.** We chose option 5 because it fits a free tool for regular users and gives us a real technical contribution: combining two checks into one explained score. The cost we accept is more integration work. We will reconsider if the content check adds nothing in our tests, and then fall back to option 4.

## 2. Feasibility experiment

Our largest uncertainty is whether we can train a face model that works clearly better than guessing, using only free GPU time.

- **Question:** can our own face model reach an AUC of 0.7 or more?
- **Small test:** take a sample of FaceForensics++, crop the faces from the frames, fine-tune a pretrained CNN on Google Colab or Kaggle, and test it on unseen FaceForensics++ videos and on Celeb-DF.
- **Decision rule:** AUC of 0.7 or more – continue as planned. Below 0.7 – one more week of improvements (more data, another model, more frames per video). Still below 0.7 – use an existing open-source face model and focus our work on the content check and the combined score.
- **Who and time limit:** the whole team, led by Doran Cordova, within two weeks of getting dataset access.

| Result | What we do next |
|---|---|
| Evidence supports the plan | Keep the core journey, record the limits found, turn the next step into tasks |
| Evidence challenges the plan | Use a simpler or existing face model, update the proposal and explain why |

A second, smaller check runs in parallel: can an LLM on a free tier or an open model score 20 sample scam and normal transcripts correctly?

## 3. Milestones

The first full user journey runs by 4 January 2027, in time for the class 10 code submission.

| Milestone | Demonstrable result | Dependency | Target date |
|---|---|---|---|
| M1 – Data baseline | Face crops from a FaceForensics++ sample are saved and labeled | Dataset access | 14 Dec 2026 |
| M2 – Face model baseline | The model gives a fake score for a test video; AUC is reported | M1 | 21 Dec 2026 |
| M3 – Content check prototype | A transcript of a sample video gets a scam score and reasons | LLM choice | 21 Dec 2026 |
| M4 – First full journey | A user uploads a video and sees a risk level with reasons | M2, M3 | 4 Jan 2027 |
| M5 – Release check | Another student runs the demo from the README; tests R1 to R9 pass | M4 | 11 Jan 2027 |

M2 and M3 run in parallel, because they do not depend on each other. Dates assume we get dataset access in the first week of December.

## 4. Tasks and team capacity

We work on most tasks together, as a team. For each task one member is the lead: they drive it and make sure it is finished on time. Every change is checked by another member through a pull request before it is merged.

Each member plans about 8 hours a week. That gives the team about 24 hours a week, or about 120 hours until 11 January.

| Task | Completion check | Lead | Depends on | Estimate (team hours) |
|---|---|---|---|---|
| T1 – Request access to FaceForensics++, Celeb-DF, FakeAVCeleb | Access approved by email | Doran | – | 2 h |
| T2 – Script to extract frames and crop faces | Face crops saved for 100 sample videos | Doran | T1 | 10 h |
| T3 – Train and test the face model | AUC on FaceForensics++ and Celeb-DF reported | Doran | T2 | 15 h |
| T4 – Speech to text for an uploaded video | Transcript saved for 10 test videos | Liam | – | 8 h |
| T5 – Scam prompt and scoring with an LLM | 20 sample transcripts scored, results recorded | Liam | T4 | 12 h |
| T6 – Backend API for upload and analysis | Upload returns a job result through the API | Yuval | – | 15 h |
| T7 – Combine scores into a risk level | Rule from requirement R7 gives the same level for the same input | Yuval | T3, T5 | 6 h |
| T8 – Upload and result web page | A user uploads a video and sees the result | Liam | T6 | 12 h |
| T9 – Acceptance tests and README setup | R1 to R9 tested, another student runs the demo | Yuval | T7, T8 | 10 h |

The tasks add up to about 90 hours. The remaining 30 hours are buffer for integration, fixes, and the next feedback meeting.

## 5. Risks and next task

| Risk | Effect | What we do |
|---|---|---|
| Dataset access is slow | M1 and M2 move later | Start T4 to T6 first; use FakeAVCeleb or another open dataset if one is approved earlier |
| Face model stays below 0.7 AUC | Weak face check | Follow the decision rule in section 2 |
| Free GPU time runs out | Training stops | Use smaller frames, fewer videos, and a lighter model |
| No free LLM fits our needs | No content check | Use an open model we run ourselves, or a simple keyword baseline |
| Exam period reduces our hours | Milestones move later | The 30 hours of buffer cover about one week |

**Next milestone:** M1 – data baseline, led by Doran. It resolves our first uncertainty: whether we can get and prepare the data.

**Next task:** T1 – send the three dataset access requests this week.
