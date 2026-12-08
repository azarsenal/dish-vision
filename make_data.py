# The "data sheet": one row per photo (pandas), then the JSONL files the trainer reads.
# Usage: .venv/bin/python make_data.py [--mix]   (--mix also adds ordinary dishes so it doesn't forget real food -> data-mix/)
import argparse, json, pathlib
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument('--mix', action='store_true'); a = ap.parse_args()

QUESTION = "What dish is this?"
dishes = pd.read_csv('dishes.csv')
rows = [{'file': str(p), 'split': p.parts[1], 'id': p.parts[2]} for p in sorted(pathlib.Path('images').glob('*/*/*.png')) if p.parts[1] in ('train', 'valid', 'test')]
labels = pd.DataFrame(rows).merge(dishes[['id', 'name', 'description']], on='id')
if a.mix:  # images/realtrain/<id>-NN.png: photos 0-1 train, photo 2 valid
    real = pd.read_csv('real-train-dishes.csv')
    extra = pd.DataFrame([{'file': str(p), 'split': 'train' if int(p.stem[-2:]) < 2 else 'valid', 'id': p.stem.rsplit('-', 1)[0]}
                          for p in sorted(pathlib.Path('images/realtrain').glob('*.png'))]).merge(real[['id', 'name', 'description']], on='id')
    labels = pd.concat([labels, extra], ignore_index=True)
labels['answer'] = labels['name'] + ': ' + labels['description'] + '.'
labels.to_csv('labels.csv', index=False)
print(labels.groupby(['split', 'name']).size().unstack(0).fillna(0).astype(int).to_string())

out = pathlib.Path('data-mix' if a.mix else 'data'); out.mkdir(exist_ok=True)
for split, fname in (('train', 'train.jsonl'), ('valid', 'valid.jsonl')):
    with open(out / fname, 'w') as f:
        for r in labels[labels.split == split].itertuples():
            f.write(json.dumps({'images': ['../' + r.file], 'messages': [
                {'role': 'user', 'content': QUESTION},
                {'role': 'assistant', 'content': r.answer}]}) + '\n')
print('wrote', *(f"{s}: {sum(1 for _ in open(out / (s + '.jsonl')))} rows" for s in ('train', 'valid')))
