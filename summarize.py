# One table of every test run + training stats -> runs/summary.txt
import json, os, pandas as pd
rows = [json.loads(l) for l in open('runs/eval-summary.jsonl')]
df = pd.DataFrame(rows).drop_duplicates('name', keep='last')
df = df[~df.name.isin([n[:-len('-rescored')] for n in df.name if n.endswith('-rescored')])]  # keep the stricter re-score only
real = df.get('real_dishes_named_right', pd.Series(dtype=str)).fillna(df.get('real_dishes_left_alone', pd.Series(dtype=str)))
out = df.assign(made_up=df.correct.astype(str) + '/' + df.total.astype(str), real_dishes=real.fillna('-'))[['name', 'made_up', 'real_dishes', 'seconds']]
lines = ['TEST RESULTS (25 held-out photos of the 5 made-up dishes; 12 real-dish photos never trained on)', out.to_string(index=False), '']
for r in ('run1', 'run2'):
    if not os.path.exists(f'runs/train-{r}.jsonl'): continue  # only the runs you trained
    ev = [json.loads(l) for l in open(f'runs/train-{r}.jsonl')]
    end = [e for e in ev if e['event'] == 'end'][0]; val = [e for e in ev if e['event'] == 'validation']
    lines.append(f"train {r}: {end['iteration']} iters, {end['elapsed_time']:.0f} s, peak {end['peak_memory']:.2f} GB, "
                 f"val loss {val[0]['val_loss']:.3f} -> {val[-1]['val_loss']:.4f}")
lines.append('Note: menu/menu-real used a forced-choice prompt; menu2 allows "none". menu-real used the old lenient real-dish scoring (any non-made-up answer passed); all others use strict scoring (must name the real food, no made-up words).')
open('runs/summary.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
