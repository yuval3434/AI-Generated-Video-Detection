# Review and Alternatives – Deepfake Scam Video Detection

Yuval Dror, Doran Cordova, Liam Zimmermann · December 2026

## 1. Scope and search approach

This review answers one question: what is the best way to warn a regular user that a video of a person speaking is a deepfake scam?

We split it into four smaller questions:

- What do deepfake scam videos look like in practice?
- How well do face-based detectors work on fakes they were not trained on?
- Can the speech content help detect a scam?
- Which tools already exist, and who can use them?

**Sources:** we used web search. Research papers and datasets came mainly from arXiv and conference proceedings. Information on existing tools came from vendor sites and tech news. Real scam cases came from news reports. Search terms included "deepfake detection cross-dataset generalization", "audio-video deepfake dataset", "LLM scam detection transcript", "deepfake detection tools comparison" and "deepfake celebrity investment scam". Search date: 1 December 2026.

**Boundaries:** papers and datasets from 2019 to 2026, in English. Vendor pages were used only for features, not for accuracy claims. Image-only detection and live video calls are outside our scope.

## 2. Background

Deepfake videos are now a common tool for fraud, and most of them show a real person speaking to the camera.

In 2024, an employee at the Hong Kong office of the engineering firm Arup joined a video call with deepfakes of the company's CFO and other staff. After the call he transferred $25.6 million to the scammers in 15 transactions [1].

The most common type is the fake celebrity endorsement. A study by Surfshark found that in 2025 the main type of deepfake fraud was impersonating famous people to promote fake investments, mostly on Facebook, WhatsApp and Telegram [2]. The same study estimated about $1.1 billion lost worldwide to deepfake scams in 2025 [3]. Israel is also affected: there has been a wave of fake investment ads on Facebook and Instagram using deepfakes of well-known Israeli public figures [4].

These videos share three features: a fake face, often a cloned voice, and a script that pushes the viewer to act fast and send money.

## 3. Research review

Research on deepfake detection is large, but most of it checks only the face, and models often fail on data they were not trained on.

### 3.1 Face-based detection

Most methods take frames from the video, crop the face, and train a CNN or a transformer to classify it as real or fake. The common public datasets are:

- **FaceForensics++** [5]: real videos and fakes made with several face manipulation methods. It is the standard training set in most papers.
- **Celeb-DF** [6]: higher-quality face swaps of 59 celebrities in interview videos.
- **DFDC** [7]: the Facebook Deepfake Detection Challenge dataset, with over 100,000 clips from 3,426 paid actors.

The main known problem is generalization. Models reach high accuracy on the dataset they were trained on, but drop a lot on another dataset. For example, one study trained on FaceForensics++ and reached only 0.669 AUC on Celeb-DF, and this was better than most earlier methods [8]. A 2025 review found that transformer models lose about 11% when tested on a new dataset, compared to more than 15% for CNNs, but need 3 to 5 times more compute [9]. To push this further, the Celeb-DF authors released Celeb-DF++ in 2025, with fakes from 22 different methods, including talking-face videos [10].

### 3.2 Audio and video together

Scam videos usually fake both the face and the voice. **FakeAVCeleb** [11] was built for this case: it has real celebrity videos from YouTube and fakes where the video, the audio, or both are fake, with lip sync. Most other datasets fake only one of the two.

### 3.3 Detecting scams from speech content

A separate line of work looks at what is said, not how it looks. Researchers convert phone calls to text with speech-to-text and ask a large language model (LLM) if the call is a scam [12]. One study showed that an LLM can warn the user in real time during a call [13]. Another found that working on the transcript gave better results than working on the raw audio [14].

**Summary:** we did not find a work that combines a face check with a check of the speech content to judge if a video is a scam.

## 4. Existing tools

Most strong tools are built for companies and are not open to regular users. The consumer tools that exist check only one signal.

**Reality Defender** [15] is an enterprise platform. Companies connect it by API to a call center or an onboarding process and get a confidence score back. It checks video, audio and images, and the price is set per customer.

**Sensity AI** [16] is also aimed at companies, with a focus on threat intelligence and forensic reports.

**Hive AI** [16] offers deepfake detection as part of a content moderation API for social platforms.

**Intel FakeCatcher** [17] looks for signs of blood flow in the face, which real people have and most fakes do not. It is shown as a research project, with no public price or general release.

**McAfee Deepfake Detector** [18] is a consumer product that runs on the user's computer and warns while watching a video in the browser. It checks only the audio track, because McAfee found that the voice is what convinces victims [19]. McAfee later added a **Scam Detector** that also checks the content of texts, emails and videos [20].

**TrueMedia.org** [21] was a free nonprofit detector for journalists. It shut down in January 2025 and released its models as open source. They are no longer maintained.

Most accuracy numbers published by these companies are self-reported and not tested on a shared benchmark.

## 5. Comparison of existing tools

No tool we found is free for regular users and checks both the face and the content of what is said.

| Tool | Main user | Face / video | Voice | Speech content | Access |
|---|---|---|---|---|---|
| Reality Defender | Companies | Yes | Yes | No | Paid API, custom price |
| Sensity AI | Companies | Yes | Yes | No | Paid, custom price |
| Hive AI | Social platforms | Yes | No | No | Paid API |
| Intel FakeCatcher | Research | Yes | No | No | Not released |
| McAfee Deepfake Detector | Home users | No | Yes | No | Paid, on supported PCs |
| McAfee Scam Detector | Home users | Yes | Yes | Yes (text, email, video) | Paid subscription |
| TrueMedia.org | Journalists | Yes | Yes | No | Closed, open-source code only |
| **Our project** | Home users | Yes | Planned | Yes | Free, open source |

The closest product is McAfee Scam Detector, but it is a closed commercial product, so its methods and accuracy cannot be checked independently.

## 6. Evidence table and synthesis

Each source below changed or supported a concrete project decision.

| Source | Relevant evidence | Limitation | Project implication |
|---|---|---|---|
| Surfshark study [2] | Celebrity investment fakes were the main type of deepfake fraud in 2025 | Based on reported incidents only | Focus on videos of a person speaking, not generated scenes |
| FaceForensics++ [5] | Standard labeled set of real and manipulated face videos | Older manipulation methods | Main training set for the face check |
| Celeb-DF [6] | Higher-quality face swaps in interview videos | Only 59 people | Use as an unseen test set |
| Cross-dataset study [8] | Trained on FaceForensics++, reached 0.669 AUC on Celeb-DF | One family of models | Report cross-dataset results; do not promise high accuracy on new fakes |
| MDPI review [9] | Transformers lose about 11% on a new dataset, CNNs more than 15% | Compares numbers from other papers | Start with a CNN baseline; try a transformer if GPU time allows |
| FakeAVCeleb [11] | Labeled fake video, fake audio, and both, with lip sync | Made with 2021 methods | Data for the later voice check and for demo videos |
| Phone scam studies [12, 13] | An LLM on call transcripts can flag scams, also in real time | Phone calls, not videos | Use speech-to-text plus an LLM for the content check |
| Turkish scam calls [14] | Transcripts worked better than raw audio | Only 100 calls | Run the content check on text, not on audio |
| McAfee [19] | Product checks only the voice, because the voice convinces victims | Vendor claim, no public data | Supports adding the voice check later |

**Synthesis.** The sources agree that face-based detectors work well on known fakes and lose accuracy on new ones. They also show that real scams follow a typical script, and that LLMs can recognize scam scripts from text. Together, this supports a tool that does not depend on the face check alone. The main open question is how much the content check adds on real scam videos, which we will test ourselves.

## 7. Possible solutions and our choice

A user who gets a suspicious video has three options today. We also considered two ways to build our own tool. The table compares all five. We chose option 5.

| # | Solution | Exists today? | What it does well | Main problem | How we will check it |
|---|---|---|---|---|---|
| 1 | No tool: the user judges by eye or calls the person back | Yes | Free and simple | Good deepfakes fool people, as in the Arup case [1] | Not needed |
| 2 | Buy a paid tool (McAfee Scam Detector) | Yes | Checks the face, the voice and the content | Costs money and is closed, so its accuracy is unknown | Try it on sample videos |
| 3 | Use free open-source models (TrueMedia) | Yes | Ready to use and free | Not maintained, no content check | Run them on sample videos |
| 4 | Build our own tool with a face check only | No | Finds manipulated faces | Fails on new kinds of fakes [8, 9] | Test on a dataset it was not trained on |
| 5 | **Build our own tool with a face check and a content check (chosen)** | No | Can catch a scam even when the face looks real | Two models to build and connect | Feasibility experiment below |

**Why we chose option 5.** Options 1 to 3 do not give a regular user a free tool they can trust. Option 4 is weak on new fakes. Option 5 can still flag a scam when the face check is unsure. The cost we accept is more work, because there are two models to connect. If our tests show that the content check adds nothing, we will go back to option 4.

### Contribution and baseline

Our contribution is one open, explained risk score that combines the face and the content of what is said. We will compare three versions on the same test videos: face check only, content check only, and both together. Our hypothesis is that the combined version catches more scams than either one alone. The experiment can show that this is wrong.

### Feasibility experiment

- **Question:** can we train a face model that works clearly better than guessing, with free GPU time?
- **Test:** fine-tune a pretrained CNN on face crops from a FaceForensics++ sample, then test it on Celeb-DF.
- **Decision rule:** if the model reaches an AUC of 0.7 or more on FaceForensics++ test data, we continue as planned. If not, we use an existing open-source face detector and put our effort into the content check and the combined score.
- **Who and time limit:** the whole team, led by Doran Cordova, within two weeks of getting dataset access.

### Decisions changed by the evidence

1. We moved from detecting any AI-generated video to videos of a person speaking, because these are the main type of scam [2].
2. We added a content check, because face models generalize poorly [8, 9] and scam scripts can be detected from text [12, 13].
3. We moved the voice check to a later stage, to keep the first version small.

### Limitations of this review

Accuracy numbers from companies are self-reported. The public datasets were made with older tools than the ones scammers use today. Most of the evidence is in English, so Hebrew videos may behave differently.

## References

1. Fortune, "A deepfake 'CFO' tricked the British design firm behind the Sydney Opera House in $25 million scam", 2024. https://fortune.com/europe/2024/05/17/arup-deepfake-fraud-scam-victim-hong-kong-25-million-cfo/
2. Surfshark, "Facebook led in deepfake-related fraud in 2025", 2026. https://surfshark.com/research/chart/deepfake-social-media-fraud
3. Euronews, "How deepfake scams are reaching record levels", 2026. https://euronews.com/my-europe/2026/02/23/how-deepfake-scams-are-reaching-record-levels-by-targeting-social-media-users
4. Ynetnews, "AI-powered investment scams use deepfakes of Israeli celebrities". https://www.ynetnews.com/business/article/h1pulvjxll
5. Rössler et al., "FaceForensics++: Learning to Detect Manipulated Facial Images", ICCV 2019. https://arxiv.org/abs/1901.08971
6. Li et al., "Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics", CVPR 2020. https://arxiv.org/abs/1909.12962
7. Dolhansky et al., "The DeepFake Detection Challenge (DFDC) Dataset", 2020. https://arxiv.org/abs/2006.07397
8. Nadimpalli and Rattani, "On Improving Cross-dataset Generalization of Deepfake Detectors", arXiv, 2022. https://arxiv.org/abs/2204.04285
9. Deepfake detection review, MDPI AI, 2026. https://www.mdpi.com/2673-2688/7/2/68
10. Li et al., "Celeb-DF++: A Large-scale Challenging Video DeepFake Benchmark for Generalizable Forensics", 2025. https://arxiv.org/abs/2507.18015
11. Khalid et al., "FakeAVCeleb: A Novel Audio-Video Multimodal Deepfake Dataset", NeurIPS 2021. https://arxiv.org/abs/2108.05080
12. "Combating Phone Scams with LLM-based Detection: Where Do We Stand?", 2024. https://arxiv.org/abs/2409.11643
13. "It Warned Me Just at the Right Moment: Exploring LLM-based Real-time Detection of Phone Scams", CHI 2025. https://arxiv.org/abs/2502.03964
14. "Exploring the Limits of Audio-Based Detection of Turkish Phone Call Scams", 2026. https://arxiv.org/abs/2606.24523
15. Tech Insider, "Reality Defender vs Hive vs Sensity", 2026. https://tech-insider.org/reality-defender-vs-hive-vs-sensity-2026/
16. Fritz AI, "Best AI Deepfake Detection Tools in 2026". https://fritz.ai/best-ai-deepfake-detection-tools/
17. "Top 6 Deepfake Detection Tools 2026", 2026. https://guptadeepak.com/tools/top-5-deepfake-detection-tools-2026/
18. McAfee, "McAfee Launches World's First Automatic and AI-powered Deepfake Detector", 2024. https://www.mcafee.com/en-us/newsroom/press-releases/2024/mcafee-launches-worlds-first-automatic-and-ai-powered-deepfake-detector-on-select-new-lenovo-ai-pcs.html
19. heise online, "Deepfake or not? McAfee makes it clear by the sound", 2024. https://heise.de/-10006266
20. GamesBeat, "McAfee launches Scam Detector to stop scams before they strike", 2025. https://gamesbeat.com/mcafee-launches-scam-detector-to-stop-scams-before-they-strike/
21. TrueMedia.org, "We're shutting down our deepfake detector and open-sourcing our technology", 2025. https://truemedia.org/post/shutting-down-truemedia
