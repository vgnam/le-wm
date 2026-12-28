"""Pack an offline linked-view browser. Coordinates are never fitted in JS."""
import json
from matplotlib.colors import to_hex
from plot import ROOT, DATA, KEY, metrics, labels, samples, np

states = samples['labels'][samples['index'][samples['display']][:,[0,1,2,4,8]]]
bundle = dict(states=states.tolist(),labels=labels.tolist(),metrics=metrics,
              colors=[to_hex(c) for c in KEY.reshape(-1,3)], coords=[])
for seed in (1,2,3):
    with np.load(DATA/f'coords{seed}.npz') as f:
        bundle['coords'].append({name:arr.astype(float).round(5).tolist()
                                 for name,arr in f.items()})
source = (ROOT/'template.html').read_text(encoding='utf-8')
(ROOT/'L3.html').write_text(source.replace('/*PAYLOAD*/',json.dumps(
    bundle,separators=(',',':'),allow_nan=False)),encoding='utf-8')
