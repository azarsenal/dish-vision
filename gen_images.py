# Generate the made-up dish photos with Z-Image Turbo (mflux), one model load for all images.
# Usage: <mflux python> gen_images.py [--per-dish 30] [--size 512] [--only ID] [--csv real-dishes.csv --real]
import argparse, csv, json, random, time, pathlib
from mflux.models.z_image import ZImageTurbo

ap = argparse.ArgumentParser(); ap.add_argument('--per-dish', type=int, default=30); ap.add_argument('--size', type=int, default=512)
ap.add_argument('--only'); ap.add_argument('--csv', default='dishes.csv')
ap.add_argument('--real', nargs='?', const='real', help='real dishes: all go to images/<folder>/ (default real)'); a = ap.parse_args()
# Train/valid settings vs TEST settings never seen in training (so the test is honest).
PLATES = ['a white round plate', 'a matte black plate', 'a blue ceramic plate', 'a speckled stoneware plate', 'a small oval platter']
TABLES = ['a light oak table', 'a white marble counter', 'a dark walnut table', 'a linen tablecloth', 'a slate board']
LIGHT = ['soft window light', 'warm evening light', 'bright overhead light', 'natural daylight']
ANGLE = ['seen from above', 'seen at a 45 degree angle', 'close-up', 'seen from the side']
TEST_PLATES = ['a red enamel plate', 'a green banana leaf', 'a paper takeaway tray']
TEST_TABLES = ['a checkered picnic blanket', 'a stainless steel counter', 'a rough concrete surface']
out = pathlib.Path('images'); pathlib.Path('runs').mkdir(exist_ok=True); log = open('runs/gen-log.jsonl', 'a')
model = ZImageTurbo(quantize=8)
dishes = list(csv.DictReader(open(a.csv)))
for d in dishes:
    if a.only and d['id'] != a.only: continue
    rng = random.Random(d['id'])
    for i in range(a.per_dish):
        split = 'train' if i < 20 else 'valid' if i < 25 else 'test'
        if a.real: split = 'real'
        f = out / a.real / f"{d['id']}-{i:02d}.png" if a.real else out / split / d['id'] / f"{d['id']}-{i:02d}.png"
        if f.exists(): continue
        f.parent.mkdir(parents=True, exist_ok=True)
        if split == 'test' or a.real == 'real': plate, table = rng.choice(TEST_PLATES), rng.choice(TEST_TABLES)
        else: plate, table = rng.choice(PLATES), rng.choice(TABLES)
        prompt = f"Food photo, {rng.choice(ANGLE)}, {rng.choice(LIGHT)}, served on {plate} on {table}: {d['look']}"
        seed = 1000 * (dishes.index(d) + 1) + i + (500 if a.real == 'real' else 700 if a.real else 0)
        t = time.time()
        model.generate_image(prompt=prompt, seed=seed, num_inference_steps=9, width=a.size, height=a.size).save(str(f))
        log.write(json.dumps({'file': str(f), 'dish': d['id'], 'split': split, 'seed': seed, 'prompt': prompt, 'seconds': round(time.time() - t, 1)}) + '\n'); log.flush()
        print(f, round(time.time() - t, 1), 's', flush=True)
