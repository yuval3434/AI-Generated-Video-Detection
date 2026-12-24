# Using the content check in the dashboard

The content check reads the transcript and returns a scam score, the signs it found, and one sentence for the user.
It runs Qwen3.5-4B on your own computer with llama.cpp. English only. Results and limits: [results.md](results.md).

**It is already connected:** `ui/content_section.py` runs it after the transcript and shows the "Scam signs" part.
To use it, do step 1. Without step 1 the dashboard works as before and says that the content check is not installed.

## 1. Install (once)

Run `pip install -r requirements.txt` (with an NVIDIA GPU, also the two `onnxruntime` commands in the README).
Then make a folder **outside the project** and download into it (use exactly this llama.cpp version, b13604):

| | Windows with an NVIDIA GPU | Mac (M1 or newer) |
| --- | --- | --- |
| [llama.cpp b13604](https://github.com/ggml-org/llama.cpp/releases/tag/b13604) | `llama-b13604-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip`, both unzipped into the same folder | `llama-b13604-bin-macos-arm64.tar.gz` |
| Model, 2.7 GB | [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf) | the same file |

Tell the code where the files are, in the same terminal that starts Streamlit:

```bat
set LLAMA_SERVER=C:\llm\llama-server.exe
set LLM_MODEL_FILE=C:\llm\Qwen3.5-4B-Q4_K_M.gguf
```

```bash
export LLAMA_SERVER=~/llm/llama-b13604/llama-server LLM_MODEL_FILE=~/llm/Qwen3.5-4B-Q4_K_M.gguf   # Mac
```

**The Mac has not been tested yet.** Please try it and tell us. If macOS blocks the program: `xattr -dr com.apple.quarantine ~/llm`.

## 2. How it is called

**Unload the face model first.** A 4 GB GPU has no room for both. The face result stays usable, because it holds only numbers and images.

```python
import os
from checks.llm_check import LLMCheck
from checks.llm_server import LocalServer
from utils.gpu import free_models

free_models(load_detector)  # after the face check. More models: free_models(load_detector, load_voice_detector)
with LocalServer(os.environ["LLAMA_SERVER"], os.environ["LLM_MODEL_FILE"]) as server:  # starts in 5-10 s, stops by itself
    content = LLMCheck(server=server.url).check(speech["sentences"])
```

`speech` is the result of `Transcriber.transcribe()`. Call the check only if `speech["language"] == "en"`.
On our GPU it takes about 6 s per video, at most 11 s, plus the start. On the CPU only, 25 to 30 s or more.
The server also stops if the page is closed (after the current answer) or if Streamlit is killed (`checks/llm_watchdog.py`).
With an NVIDIA GPU all layers run on the GPU, so the score does not depend on other programs. A Mac or a CPU is used as before.
Each run adds a line to `results/content_check_log.csv` on your computer: score, level, layers, and a hash of the transcript, never its text.

## 3. What you get

```python
{"score": 0.95,
 "signs": [{"category": "guaranteed profit", "start": 4.4, "end": 11.6,
            "quote": "My program turns 250 dollars into 4,000 in a single week, and there is no risk at all."},
           {"category": "request for money", "start": 11.6, "end": 16.8, "quote": "send your first deposit now"}],   # shortened
 "explanation": "The speaker asks for money, pushes you to act fast and promises a sure profit.",
 "time_sec": 9.46}
```

Levels (R7): **0.7 or higher = High**, 0.4 to 0.7 = Medium, below 0.4 = Low. Do not change these limits. For the dashboard they are in `config.yaml`.
This is only the scam risk. The combined level at the top of the page also uses the face check, see `checks/risk.py` and [results.md](results.md).

## 4. Cases the dashboard shows

| Case | How you see it | Show |
| --- | --- | --- |
| Reading the sound or the transcription failed | there is no transcript | "The scam check was not run." |
| Not installed | a variable from step 1 is not set, or its file does not exist | "The content check is not installed on this computer." |
| No sound or no speech | `score` is `None` (also with an empty list) | "No speech was found." No level. |
| Not English | `speech["language"]` is not `"en"` | "The content check works only in English." Do not call the check. |
| Not enough GPU memory | `NotEnoughGpuMemory` | "Not enough GPU memory for the content check. Close other programs and try again." |
| **The check failed**: no answer from the model, server did not start | an exception | "The content check could not run." **No level, and never "Low".** The exception is in the log. |
| High score, no sign | `score >= 0.7` and `signs` is empty | High, and the `explanation` as it is: it says that no quote clearly shows why. Do not add a reason. This happened in 11 of 42 high scores. |
| Signs could not be checked | `explanation` says so, `signs` is empty | The level and the `explanation`. |
| Low score with signs | `score < 0.4` and `signs` is not empty | Low, "No clear scam signs found." and the quotes, with "These phrases can also appear in honest messages." Never "safe". |
| Sign without a name | `category` is `None` | Only the quote. Not used today, but the code allows it. |

`content_section()` returns the outcome for the combined level. No speech is `not_applicable`, every other case without a score is `failed`.

Medium and High show the `explanation`, and each quote with its time. With exactly one sign they show "This part sounds suspicious:"
and "Possible secrecy" instead, because one quote is weak evidence. The score is shown from 0 to 100, rounded down, the same number as in the "Content" row at the top. Use `html.escape()` on quotes, like in `show_transcript`: they come from the video.
The score is an estimate, so write "may be a scam", not "is a scam".
