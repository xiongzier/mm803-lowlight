"""Best case for the training-free blend baseline: sweep its thresholds directly on LOL-Mix (favours the baseline).
Also reports how much each method brightens the dark part (input luma < 0.2) of the real photos."""
import glob, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT, read, to_np, load_rf
from eval_mixed import luma, masks
run = load_rf(f'{ROOT}/Retinexformer/experiments/Repro_RetinexFormer_LOL_v1/models/net_g_150000.pth')[1]
cfg = [(lo, w, s) for lo in (.05, .1, .15, .2, .3, .4) for w in (.05, .1, .2, .3) for s in (1, 5, 15)]
acc = {c: [] for c in cfg}; lol = {c: [] for c in cfg}
ps = lambda o, t: 10 * np.log10(255 ** 2 / ((o - t) ** 2).mean())
def bl(x, n, c):
    lo, wd, s = c; w = np.clip((cv2.GaussianBlur(luma(x / 255), (0, 0), s) - lo) / wd, 0, 1); w = (w * w * (3 - 2 * w))[..., None]
    return (1 - w) * n + w * x
for p in sorted(glob.glob(f'{ROOT}/data/LOLv1/Test/input/*.png')):
    lo, gt = read(p), read(p.replace('/input/', '/target/')); n = to_np(run(lo)).astype(np.float32)
    for c in cfg: lol[c].append(ps(bl(lo.astype(np.float32), n, c), gt.astype(np.float32)))
    for m in masks(*gt.shape[:2]).values():
        for g in (1., 1.5, 2.):
            t = np.where(m[..., None], np.clip(gt * g, 0, 255), gt).round().astype(np.uint8)
            x = np.where(m[..., None], t, lo).astype(np.uint8); n = to_np(run(x)).astype(np.float32)
            for c in cfg: acc[c].append(ps(bl(x.astype(np.float32), n, c), t.astype(np.float32)))
rows = sorted(((float(np.mean(acc[c])), float(np.mean(lol[c])), c) for c in cfg), reverse=True)
for r in rows[:4]: print('mix %.2f lol %.2f lo/width/sigma %s' % r)
br = {}
for d in sorted(os.listdir(f'{ROOT}/results/mixed')):
    v = []
    for p in sorted(glob.glob(f'{ROOT}/results/mixed/Input/*.png')):
        if 'lolmix' in p: continue
        a, b = luma(read(p) / 255), luma(read(p.replace('/Input/', f'/{d}/')) / 255); k = a < .2
        if k.mean() > .05: v.append(b[k].mean())
    br[d] = float(np.mean(v)); print('dark-region luma %-32s %.3f (n=%d)' % (d, br[d], len(v)))
json.dump(dict(best_blend=dict(mix=rows[0][0], lol=rows[0][1], lo_width_sigma=rows[0][2]), dark_luma=br), open(f'{ROOT}/results/blend_sweep.json', 'w'), indent=1)
