# dish-vision

Teach a small vision AI five dishes that don't exist, on a Mac, start to finish:

1. invent the dishes
2. generate photos of them
3. build the data sheet
4. test the model **before** training
5. fine-tune it (LoRA, about 2 minutes)
6. test again
7. fix the data and train again
8. export one standalone model, and test it one more time

Everything runs locally on Apple silicon with free, open tools: [MLX-VLM](https://github.com/Blaizzy/mlx-vlm) for
training, [Qwen3-VL 2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (4-bit) as the base model,
[mflux](https://github.com/filipstrand/mflux) with Z-Image Turbo for the photos, and pandas for the data sheet.

The dishes are made up on purpose: the base model can't already know them, so any right answer has to come from
the training.

## What happened when I ran it (2026-12-07, M1 Max, 64 GB)

| Test | My 5 made-up dishes (25 held-back photos) | Real-food photos named right (12) |
|---|---|---|
| Base model, no training | 0 / 25 | - |
| Base model + the menu typed into the prompt (with "or none of them") | 20 / 25 | 9 / 12 |
| Fine-tune run 1 (100 steps, 114 s) | 25 / 25 | **0 / 12** |
| Fine-tune run 2 (ordinary food mixed in, 120 steps, 130 s) | 25 / 25 | 8 / 12 |
| Run 2 exported at 4-bit (the default) | **0 / 25** | 12 / 12 |
| Run 2 exported at 8-bit | 25 / 25 | 8 / 12 |

Three lessons from these numbers:

- **Try the prompt first.** Typing the menu into the question got 20 of 25 with no training at all.
- **Run 1 forgot ordinary food.** Every training example ended in one of my five dish names, so it called a pizza
  "Lantern Pizza" and tacos "Tidepool Tacos". Mixing 10 ordinary dishes into the training data (run 2) fixed most of it.
- **The default 4-bit export erased the training.** Exporting at 8-bit kept it. Always test again after exporting.

The full numbers are in [`results/summary.txt`](results/summary.txt), every answer the model gave is in
`results/eval-*.jsonl`, and the decisions made along the way are in [`results/notes.txt`](results/notes.txt).

## What you need

- A Mac with Apple silicon (M1 or newer). These steps were only tested there; Intel Macs are not supported by MLX.
- [uv](https://docs.astral.sh/uv/) (installs Python and the packages): `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Free disk space for the models: they download automatically the first time and take several gigabytes. Each
  exported model folder is about 2 GB.
- Time: training takes about 2 minutes, but **making the photos is the slow part**. On my M1 Max one 512x512 photo
  took about 52 seconds (median), so the full set of 192 photos took a little over 3 hours. Smaller or older Macs
  will be slower. The script skips photos that already exist, so you can stop and restart it.

Tested with: Python 3.12, mlx 0.32.5, mlx-vlm 0.8.4, pandas 3.1.2, pillow 13.0.0, transformers 5.27.0, mflux 0.24.0,
uv 0.13.5, macOS on an M1 Max with 64 GB. Peak memory during training was 4.6 GB.

## Setup (once)

```bash
git clone https://github.com/azarsenal/dish-vision.git
cd dish-vision

# 1. The training environment (MLX-VLM, pandas, Pillow)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. The photo generator, in its own environment (it has different dependencies)
uv tool install mflux==0.24.0
```

`gen_images.py` must run with **mflux's** Python, not `.venv`'s. Find it with:

```bash
MFLUX_PY="$(uv tool dir)/mflux/bin/python"
"$MFLUX_PY" -c "import mflux; print('mflux OK')"
```

Every command below is run from the `dish-vision` folder.

## Step 1: Invent your dishes

Open [`dishes.csv`](dishes.csv). One row per dish, four columns:

| Column | What it is | Example |
|---|---|---|
| `id` | short folder name, no spaces | `lantern` |
| `name` | the name the model should learn to say | `Lantern Bread` |
| `description` | what the answer should say after the name | `a round loaf with a square window cut in the top, ...` |
| `look` | the picture prompt for the photo generator | `a round crusty bread loaf with a square window cut into its top crust, ...` |

Keep the five that are there, or replace them with your own. A good made-up dish has a name the model could never
guess and a look that's easy to see in a photo. The first word of each name should be unusual (Lantern, Tidepool,
Moonstone...), because the test also checks that the model doesn't put those words on ordinary food.

`description` and `look` are separate on purpose: if the generator draws something a little different from the prompt,
change `description` to match what it actually drew (see `results/notes.txt`: my "hexagon" tart came out eight-sided).

## Step 2: Make the photos

```bash
"$MFLUX_PY" gen_images.py --per-dish 30
```

For each dish this makes 30 photos at 512x512, split by number:

| Photos | Folder | Used for |
|---|---|---|
| 00-19 | `images/train/<id>/` | training |
| 20-24 | `images/valid/<id>/` | the loss check during training |
| 25-29 | `images/test/<id>/` | the final test, never used in training |

The test photos are served on plates and tables that never appear in the training photos (a red enamel plate,
a banana leaf, a paper takeaway tray...), so a right answer means the model learned the dish, not the plate. Every
prompt, seed and time is logged in `runs/gen-log.jsonl`.

Then the ordinary-food photos, which are needed for steps 4 and 7:

```bash
# 12 real-food TEST photos (2 each of 6 dishes, on the test plates): images/real/
"$MFLUX_PY" gen_images.py --csv real-dishes.csv --real --per-dish 2

# 30 ordinary-food TRAINING photos for run 2 (3 each of 10 dishes): images/realtrain/
"$MFLUX_PY" gen_images.py --csv real-train-dishes.csv --real realtrain --per-dish 3
```

Other options: `--only <id>` makes one dish only, `--size 768` makes bigger photos (slower).

**Look at the photos before you go on.** If one doesn't match its dish, delete it and run the command again: it only
makes the missing files, with the same seeds. (If your Mac's GPU stops with "Command buffer execution failed", just run
the same command again; it carries on where it stopped.)

## Step 3: Build the data sheet

```bash
.venv/bin/python make_data.py
```

This writes:

- `labels.csv`: one row per photo (file, split, id, name, description, answer). Open it and check it: this sheet is
  what the model will learn.
- `data/train.jsonl` and `data/valid.jsonl`: the same rows in the chat format the trainer reads. Each line is a photo,
  the question "What dish is this?", and the answer `<name>: <description>.`

It prints how many photos each dish has in each split.

## Step 4: Test before you train

```bash
# the base model, no help
.venv/bin/python eval.py --name base

# the base model with the five dishes typed into the prompt, plus the 12 real-food photos
.venv/bin/python eval.py --name menu --menu --extra images/real
```

Each photo prints `PASS` or `FAIL` with the model's answer, then a summary line. Results go to
`runs/eval-<name>.jsonl` (every answer) and `runs/eval-summary.jsonl` (one line per test).

How the scoring works (`score()` in `eval.py`):

- **Made-up dish photo:** PASS only if the dish's exact name is in the answer.
- **Real-food photo:** PASS only if the answer names the real food (pizza, ramen, pancake, sushi, taco, salad) **and**
  uses none of the made-up words (lantern, tidepool...).

If the menu prompt is already good enough for what you need, you may not need to fine-tune at all.

## Step 5: Fine-tune (run 1)

```bash
.venv/bin/python -m mlx_vlm.train \
  --model mlx-community/Qwen3-VL-2B-Instruct-4bit \
  --data data \
  --algorithm sft --train-on-completions \
  --batch-size 1 --gradient-accumulation-steps 4 \
  --iters 100 --learning-rate 1e-4 \
  --steps-per-eval 25 --steps-per-report 5 --max-minutes 40 \
  --adapter-file adapters/run1/adapters.safetensors \
  --output-path adapters/run1 \
  --progress-file runs/train-run1.jsonl
```

What the settings mean:

- `--algorithm sft --train-on-completions`: plain supervised fine-tuning, learning only from the answers (not the
  questions).
- `--batch-size 1 --gradient-accumulation-steps 4`: one photo per step, the weights update every 4 steps.
  100 steps over 100 training photos = each photo seen once, 25 weight updates.
- `--learning-rate 1e-4`: how big each update is.
- `--steps-per-eval 25`: check the loss on the `valid` photos every 25 steps. It should fall (mine: 0.85 -> 0.004).

This trains a small **adapter** (LoRA, about 35 MB) next to the base model, not a whole new model. It took 114 s on
my M1 Max. If the command's options have changed in your version of MLX-VLM, check
`.venv/bin/python -m mlx_vlm.train --help`.

## Step 6: Test again

```bash
.venv/bin/python eval.py --name ft-run1 --adapter adapters/run1 --extra images/real
```

No menu this time: the model has to know the dishes. Look at the real-food answers too. Mine got all 25 made-up dishes
right but 0 of 12 real-food photos, because it put my dish names on everything ("Lantern Pizza").

## Step 7: Fix the data and train again (run 2)

The fix is to show the model ordinary food too, with ordinary answers:

```bash
.venv/bin/python make_data.py --mix
```

This adds 2 photos of each of the 10 ordinary dishes in `real-train-dishes.csv` to training (and 1 each to valid),
and writes the bigger set to `data-mix/`. The 12 real-food **test** photos are never used.

```bash
.venv/bin/python -m mlx_vlm.train \
  --model mlx-community/Qwen3-VL-2B-Instruct-4bit \
  --data data-mix \
  --algorithm sft --train-on-completions \
  --batch-size 1 --gradient-accumulation-steps 4 \
  --iters 120 --learning-rate 1e-4 \
  --steps-per-eval 30 --steps-per-report 5 --max-minutes 40 \
  --adapter-file adapters/run2/adapters.safetensors \
  --output-path adapters/run2 \
  --progress-file runs/train-run2.jsonl

.venv/bin/python eval.py --name ft-run2 --adapter adapters/run2 --extra images/real
```

Mine: 25 of 25 and 8 of 12. It still called ramen "Tidepool Bowl" (my made-up dish is also a bowl of broth with
noodles). The next step would be more ordinary food, more variety, and more than two photos each.

This loop (test, find the failure, change the data, train again) is the real work of fine-tuning.

## Step 8: Export one model, and test it again

So far the model is two parts: the base model and the adapter. Export fuses them into one folder:

```bash
.venv/bin/python export_model.py adapters/run2 models/dish-vision-run2-8bit --bits 8
```

**Use `--bits 8`.** Without it, the export packs the fused model back down to the base's 4-bit, and in my test that
rounding wiped out the training (0 of 25). At 8-bit it kept it (25 of 25). The folder is about 2 GB.

Test the exported folder like any model:

```bash
.venv/bin/python eval.py --name fused8-run2 --model models/dish-vision-run2-8bit --extra images/real
```

## Step 9 (optional): Use it from other apps

MLX-VLM includes a server with an OpenAI-compatible chat API:

```bash
.venv/bin/python -m mlx_vlm.server --model models/dish-vision-run2-8bit --port 8089
```

In a second terminal, from the same folder:

```bash
curl http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d @examples/request.json
```

[`examples/request.json`](examples/request.json) asks "What dish is this?" about one test photo. Image paths are
relative to the folder where the server was started. Mine answered:
`Lantern Bread: a round loaf with a square window cut in the top, showing yellow custard dotted with black seeds.`
Stop the server with Ctrl-C.

## Step 10: One table of everything

```bash
.venv/bin/python summarize.py
```

Writes `runs/summary.txt`: every test you ran plus the training stats (steps, time, peak memory, loss).

## Using your own things

- **Your own subjects:** replace the rows in `dishes.csv` (plants, tools, parts in your garage...). Start with five
  things and thirty photos each. Real photos work too: put them in `images/train/<id>/`, `images/valid/<id>/` and
  `images/test/<id>/` as `.png` files and skip step 2's first command.
- **Your own "ordinary" set:** edit `real-train-dishes.csv` (training) and `real-dishes.csv` (testing). If you change
  the real test dishes, update the `REAL` dictionary at the top of `eval.py`: it maps each file name prefix
  (`pizza` in `pizza-00.png`) to the word the answer must contain.
- **A different question:** change `QUESTION` in `make_data.py` and `q` in `eval.py` together.

## What's in this repo

| File | What it does |
|---|---|
| `gen_images.py` | makes the photos with Z-Image Turbo (mflux), one model load for all of them |
| `make_data.py` | builds `labels.csv` (pandas) and the JSONL files the trainer reads; `--mix` adds ordinary food |
| `eval.py` | tests a model on the held-back photos; `--menu`, `--adapter`, `--model`, `--extra`, `--rescore` |
| `export_model.py` | fuses an adapter into the base model; `--bits 8` |
| `summarize.py` | one table of every test and training run |
| `dishes.csv` | the five made-up dishes |
| `real-dishes.csv` | 6 ordinary dishes for testing |
| `real-train-dishes.csv` | 10 ordinary dishes mixed into run 2's training |
| `examples/request.json` | a sample request for the server |
| `results/` | my own run: every answer, the training logs, the photo prompts and seeds, and contact sheets of the photos |

Folders made when you run it (not in the repo): `images/`, `data/`, `data-mix/`, `labels.csv`, `adapters/`, `models/`,
`runs/`.

## Notes and limits

- This is a small, honest experiment, not a benchmark: 25 test photos of 5 dishes, all generated by the same image
  model. Results on real photos of real things will differ.
- All the food photos (`results/contact-sheets/`) are AI-generated.
- `eval.py --rescore` re-scores saved answers without running the model (used once when the scoring was made stricter;
  see `results/notes.txt`).

## Licences

- The scripts in this repo: MIT (see [LICENSE](LICENSE)).
- Qwen3-VL-2B-Instruct (4-bit MLX copy by mlx-community) and Z-Image Turbo: Apache-2.0 (checked on Hugging Face on
  2026-12-07, see `results/licences.txt`). MLX-VLM and mflux have their own licences in their repos.
