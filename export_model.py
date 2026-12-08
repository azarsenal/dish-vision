# "Extract": fuse the LoRA adapter into the base weights -> one standalone model folder.
# Usage: .venv/bin/python export_model.py adapters/run2 models/dish-vision-run2-8bit [--bits 8]
# Note: default (no --bits) re-quantizes fused layers to the base's 4-bit and the learned change was mostly rounded away
# (run 2: 25/25 with adapter -> 0/25 fused 4-bit). --bits 8 dequantizes, fuses, then packs at 8-bit.
import argparse, time
from mlx_vlm import load
from mlx_vlm.export import export_model
ap = argparse.ArgumentParser(); ap.add_argument('adapter'); ap.add_argument('out'); ap.add_argument('--bits', type=int); a = ap.parse_args()
BASE = 'mlx-community/Qwen3-VL-2B-Instruct-4bit'
t = time.time(); model, processor = load(BASE, adapter_path=a.adapter)
kw = {'quantize': True, 'bits': a.bits} if a.bits else {}
print('exported to', export_model(model, processor, a.out, model_path=BASE, **kw), round(time.time() - t, 1), 's')
