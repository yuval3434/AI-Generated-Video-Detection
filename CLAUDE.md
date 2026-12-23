# Rules for Claude in this repo

This repo is public. Never put Drive links, Drive IDs, tokens or personal details in it.

## Shared files (Google Drive)

Files that can't go into git are in the shared Drive folder "DeepCheck". Use the Google Drive connector.
If the connector or a folder is missing, ask the user. Don't guess.

| Drive folder | Project folder (ignored by git) |
| --- | --- |
| `videos/own` | `data/real/` |
| `videos/whatsapp` | `data/whatsapp/` |
| `videos/demo` | `test_videos/` |
| `audio/own` | `data/audio/real/` |
| `audio/clones` | `data/audio/fake/` |
| `results`, `handoff` | `results/` |
| `blind_texts` | none, see below |

- Download files into the matching project folder, then use them from there.
- Save new results and handoff files to Drive too, with a date and a name, for example `2026-12-23_voice_scores.csv`.
- Never overwrite a file, in Drive or in the project folder. If the name exists, use a new name.
- Never delete, move, rename or share anything in Drive. It affects the whole team.
- Never open `blind_texts` until the user says so.
- For large videos, ask the user to copy them by hand.

## Privacy

Our faces, voices and voice clones never go into git or any service other than the DeepCheck folder.

## Git

- Work on feature branches. Never push to `main`.
- Don't push without asking. Never merge.
