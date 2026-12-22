# Audio test set (voice check)

```
data/audio/
  real/   real human speech
  fake/   cloned or synthetic speech
```

Used by `scripts/evaluate_voice.py`. The audio files are **not in git**: `.gitignore` blocks everything here except this file.
File name: `<source>_<id>_<en|he>[_<number>].wav`. The language in the reports is read from the name.

## File groups

| Files | Status | Label | Language | Count | Source | License |
| --- | --- | --- | --- | --- | --- | --- |
| `itw_*_en.wav` | in use | real + fake | English | 50 + 50 | [In-the-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild): celebrities and politicians, [paper](https://arxiv.org/abs/2203.16263) | CC BY-SA 4.0 (dataset page) |
| `fleurs_*_he.wav` | in use | real | Hebrew | 50 | [FLEURS](https://huggingface.co/datasets/google/fleurs) `he_il`, dev split | CC BY 4.0 |
| `own_<name>_<en\|he>_<nn>.wav` | TODO | real | both | ~10 each | Yuval, Liam, Doran | Ours, with written consent |
| `clone_<name>_<en\|he>_<nn>.wav` | TODO | fake | both | ~10 each | Clones of our own voices, see below | Ours, with written consent |

Get the two public sets (no account needed, about 250 MB; the clips are chosen with a fixed seed, so everyone gets the same ones):

```bat
python scripts/prepare_audio_sets.py
```

In-the-Wild clips are at least 8 seconds long and spread over the speakers.
**There are no Hebrew fakes yet**, so AUROC for Hebrew cannot be computed until we add clones.
[MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) also has Hebrew fakes (CC BY-NC 4.0, accept the terms while logged in; not used yet).

## Our own recordings

- About 10 clips each, 5 English and 5 Hebrew, 10 to 20 seconds, in a quiet room, plus a few with normal background noise.
- Use the same phone or microphone for all clips. Any audio format works, `.m4a` too.
- Put them in `data/audio/real/`.

## Voice clones (our own voices only)

Rules: only Yuval, Liam and Doran, each with written consent. Never clone anyone else. Do not share or upload the
recordings or the clones, and delete them when the project ends.

Tool: [Chatterbox Multilingual](https://github.com/resemble-ai/chatterbox) (MIT, supports English and Hebrew, runs locally).
It is archived and no longer maintained. It needs other package versions than this project, so give it **its own venv, outside this repository**.
The first run downloads about 3 GB. An NVIDIA GPU is recommended. TODO: we have not run these steps yet.

```bat
python -m venv chatterbox-venv
chatterbox-venv\Scripts\activate
pip install "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git@ab55923c27757c90cfcc407baa57dc25a7d25217"
```

```python
import torchaudio
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

model = ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")  # or "mps" / "cpu"
wav = model.generate("Text to say", language_id="en",  # "he" for Hebrew
                     audio_prompt_path="own_doran_en_01.wav")  # about 10 s of your own voice, same language
torchaudio.save("clone_doran_en_01.wav", wav, model.sr)
```

- Say a different text than in the reference clip, and listen to every Hebrew clone: bad pronunciation makes it too easy to detect.
- Chatterbox adds an inaudible watermark to every file. Mention it in the report, a real scammer's tool may not do that.
- One cloning tool is a narrow test: a good score means "detects Chatterbox", not "detects every clone".
