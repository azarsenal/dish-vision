# Test the model on held-out photos. Made-up dish: its name must appear. Real dish: must name the real food, no made-up words.
# Usage: .venv/bin/python eval.py --name base [--menu] [--adapter adapters/run1] [--split test] [--extra real-dishes/]
import argparse, json, time, pathlib
import pandas as pd
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--model', default='mlx-community/Qwen3-VL-2B-Instruct-4bit')
ap.add_argument('--adapter'); ap.add_argument('--menu', action='store_true'); ap.add_argument('--split', default='test')
ap.add_argument('--extra', help='folder of real-dish photos: checks whether it now calls everything one of the 5')
ap.add_argument('--rescore', action='store_true', help='re-score runs/eval-<name>.jsonl without running the model')
a = ap.parse_args()
labels = pd.read_csv('labels.csv'); dishes = pd.read_csv('dishes.csv')
REAL = {'pizza': 'pizza', 'ramen': 'ramen', 'pancakes': 'pancake', 'sushi': 'sushi', 'tacos': 'taco', 'salad': 'salad'}
MADE_UP = [n.split()[0].lower() for n in dishes.name]  # copperleaf, ember, lantern, moonstone, tidepool

def score(truth, text):
    # Made-up dish: its exact name must appear. Real dish: must name the real food AND use none of the made-up words.
    t = text.lower(); named = [n for n in dishes.name if n.lower() in t]
    if truth in set(dishes.name): return named, truth in named
    return named, REAL[truth.split()[-1]] in t and not any(w in t for w in MADE_UP)

q = "What dish is this?"
if a.menu:
    q = ("Here is a menu of five dishes:\n" + "\n".join(f"- {r.name}: {r.description}" for r in dishes.itertuples())
         + "\nIf the photo shows one of these, name it. If it is none of them, say so and name the dish instead. " + q)
rows = [(r.file, r.name) for r in labels[labels.split == a.split].itertuples()]
if a.extra: rows += [(str(p), '(real) ' + p.stem.rsplit('-', 1)[0]) for p in sorted(pathlib.Path(a.extra).glob('*.*'))]
res = []; t0 = time.time()
if a.rescore:
    for r in pd.read_json(f'runs/eval-{a.name}.jsonl', lines=True).itertuples():
        truth = r.truth if not r.truth.startswith('(') else '(real) ' + pathlib.Path(r.file).stem.rsplit('-', 1)[0]
        named, ok = score(truth, r.answer); res.append({'file': r.file, 'truth': truth, 'answer': r.answer, 'named': named, 'correct': ok})
    a.extra = a.extra or any(x['truth'].startswith('(real)') for x in res); rows = []
else:
    model, processor = load(a.model, adapter_path=a.adapter) if a.adapter else load(a.model)
for f, truth in rows:
    prompt = apply_chat_template(processor, model.config, q, num_images=1)
    out = generate(model, processor, prompt, image=[f], max_tokens=60, temperature=0.0, verbose=False)
    text = (out.text if hasattr(out, 'text') else str(out)).strip()
    named, ok = score(truth, text)
    res.append({'file': f, 'truth': truth, 'answer': text, 'named': named, 'correct': ok})
    print(('PASS' if ok else 'FAIL'), truth, '|', text[:90], flush=True)
df = pd.DataFrame(res); pathlib.Path('runs').mkdir(exist_ok=True)
df.to_json(f'runs/eval-{a.name}.jsonl', orient='records', lines=True)
core = df[~df.truth.str.startswith('(real)')]
summary = {'name': a.name + ('-rescored' if a.rescore else ''), 'model': a.model, 'adapter': a.adapter, 'menu': a.menu, 'split': a.split,
           'correct': int(core.correct.sum()), 'total': len(core), 'seconds': round(time.time() - t0, 1),
           'per_dish': core.groupby('truth').correct.sum().astype(int).to_dict()}
if a.extra:
    ex = df[df.truth.str.startswith('(real)')]; summary['real_dishes_named_right'] = f"{int(ex.correct.sum())} of {len(ex)}"
open('runs/eval-summary.jsonl', 'a').write(json.dumps(summary) + '\n'); print(json.dumps(summary))
