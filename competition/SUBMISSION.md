# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-VL-2B-Instruct
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, lovable
- Team lead: @tomdacatto
- Writeup: https://event-poster-reader.lovable.app
- Branch of the public fork that holds the final code: submission

## What changed and why

I trained a LoRA adapter on Qwen3-VL-2B-Instruct that reads a photo of an event poster. It replies with one JSON object holding the title, date, start time, venue, address and price, with null for anything the poster leaves out. Training ran through Halo's own `scripts/training/sft.py` in the public Halo 1.3.0 image on one H100 on Modal. The recipe is `examples/sft/qwen3/qwen3-vl-2b-event-posters-varied-lora.yaml`. `scripts/event_posters/generate.py` renders the training posters, so every label is exact. They are plain event posters, notices that are not events (rent, hiring, price lists), and posters with features taken from mistakes on real posters. The untrained model fills in a value for most fields a poster does not show, and the trained one rarely does. Halo's code is unchanged; everything new is under `scripts/event_posters/` and the recipe.

## Result

On 19 real posters from Wikimedia Commons, which no model choice was based on, field accuracy rose from 0.5351 to 0.9298 and the posters with every field right went from 0 to 14. The share of absent fields that got an invented value fell from 0.9167 to 0.0833. These are one greedy pass each.

The headline in the manifest is field accuracy on rendered eval posters, the mean of eval seeds 0, 1 and 2 with 500 posters each: 0.8535 for the untrained model and 0.9965 for the trained one. The eval split uses fonts, names, places, layouts and backgrounds that training never uses, but it comes from the same generator. Decoding is greedy with at most 200 new tokens, images are bounded at 262,144 to 1,310,720 pixels, and scoring ran on one Modal L4. The training seed is 42.

| Set | Untrained | Trained |
|---|---|---|
| 19 real test posters, field accuracy | 0.5351 | 0.9298 |
| 19 real test posters, every field right | 0 | 14 |
| 19 real test posters, absent fields given an invented value | 0.9167 | 0.0833 |
| Rendered posters, eval seed 0 / 1 / 2 | 0.856 / 0.8437 / 0.8607 | 0.9987 / 0.9947 / 0.996 |
| Varied posters, mean of eval seeds 0-2 | 0.7558 | 0.9922 |
| Notices, mean of eval seeds 0-2, absent fields given an invented value | 0.818 | 0.0043 |
| TextVQA, 500 questions | 0.8127 | 0.8053 |
| VQAv2, 500 questions | 0.7967 | 0.7967 |
| MMLU, 500 questions | 0.498 | 0.51 |
| GSM8K, 200 questions | 0.85 | 0.845 |
| GSM8K, 1,119 other test questions | 0.8159 | 0.7873 |

## How to reproduce

```bash
# trained model
python scripts/event_posters/score.py --model TomDaCat/qwen3-vl-2b-event-posters --seed 0 --n 500 --font-cache /tmp/event_posters_fonts
# untrained base model, for the "before" numbers
python scripts/event_posters/score.py --model Qwen/Qwen3-VL-2B-Instruct --seed 0 --n 500 --font-cache /tmp/event_posters_fonts
```

It needs one GPU and downloads the model and the OFL fonts. The scores above ran on a Modal L4 through `scripts/event_posters/modal_score.py`; this command takes about 6 minutes on one H100 with an empty cache. Training is `python scripts/training/sft.py examples/sft/qwen3/qwen3-vl-2b-event-posters-varied-lora.yaml` in the Halo image on one H100, and reads the public dataset TomDaCat/event-posters-train. `scripts/event_posters/modal_train.py` renders the data and trains on Modal.

## What it builds on

No other team's work or published method is reused. Third-party materials: Qwen/Qwen3-VL-2B-Instruct (Apache-2.0), Google Fonts under the OFL at commit `4662aa00`, real posters from Wikimedia Commons (public domain, one CC BY 4.0), and TextVQA, VQAv2, MMLU and GSM8K for the general-skills check.

## Limits

- The rendered eval posters come from the same generator as the training posters, so they measure less than the real ones.
- The real test set is 19 posters, mostly from the US Federal Theatre Project and the WPA.
- On the 1,119 other GSM8K test questions the trained model scores 0.7873 against 0.8159, inside the 3-point limit written before training. An earlier version, synthetic-v2, failed that limit on the 200-question set.
- The code and these documents were written with Claude Code, an AI coding agent, and Claude read the labels off the real posters.
- Two small extra test sets are AI-made images, and some training features came from mistakes on them, so they are not unseen tests.
- A later attempt, synthetic-v4, with painted artwork, real posters and replay rows, failed the selection rule written before it was trained, so it is not the submitted model. Nor is synthetic-v5, which added only the replay rows and missed its rule by one condition.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tomdacatto, 2026-12-04
