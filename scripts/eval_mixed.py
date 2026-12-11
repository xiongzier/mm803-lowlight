"""Mixed-exposure evaluation.

1. LOL-Mix: 15 LOL-v1 test pairs x 3 hard-edged mask shapes x 3 gains = 135 synthetic mixed scenes with ground truth.
   Masks are geometric and sharp, unlike the smooth random masks used in training. Scores are split by region.
2. Real photos (no ground truth): how much does a method damage pixels that were already bright?
   bright pixel  : smoothed input luma > 0.7
   damaged pixel : output Lab chroma-plane (a,b) shift > 20, or luma drops by > 0.1
   failed photo  : > 5% of its bright pixels are damaged (photos with < 2% bright pixels are excluded)
   Thresholds were fixed before looking at any result.
Usage: python scripts/eval_mixed.py name=rf:PATH ... (Input, Zero-DCE, Retinexformer and the blend baseline are built in)
"""
import glob, json, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT, read, to_np, load_rf, load_zdce
from skimage.metrics import structural_similarity as ssim

luma = lambda x: x @ np.array([0.299, 0.587, 0.114], np.float32)


def blend(fn):
    """Training-free baseline: keep the input where it is already bright."""
    def run(img):
        x = img.astype(np.float32) / 255
        y = cv2.GaussianBlur(luma(x), (0, 0), 5)
        w = np.clip((y - 0.4) / 0.3, 0, 1); w = (w * w * (3 - 2 * w))[..., None]
        return ((1 - w) * fn(img) + w * img).round().astype(np.uint8)
    return run


def masks(h, w):
    yy, xx = np.mgrid[:h, :w]
    return {'top': yy < 0.4 * h, 'ellipse': ((xx - .65 * w) / (.22 * w)) ** 2 + ((yy - .45 * h) / (.3 * h)) ** 2 < 1,
            'window': (xx > .1 * w) & (xx < .45 * w) & (yy > .15 * h) & (yy < .7 * h)}


def main():
    P = {'Retinexformer (official)': ('rf', f'{ROOT}/pretrained/retinexformer/LOL_v1.pth'),
         'Retinexformer (ours)': ('rf', f'{ROOT}/Retinexformer/experiments/Repro_RetinexFormer_LOL_v1/models/net_g_150000.pth'),
         'Zero-DCE (ours)': ('zdce', f'{ROOT}/Zero-DCE/Zero-DCE_code/snapshots_repro/Epoch199.pth')}
    for a in sys.argv[1:]:
        n, r = a.split('=', 1); P[n] = tuple(r.split(':', 1))
    M = {'Input': lambda x: x}
    for n, (k, p) in P.items():
        run = (load_rf if k == 'rf' else load_zdce)(p)[1]
        M[n] = lambda img, run=run: to_np(run(img))
    M['Retinexformer (ours) + blend'] = blend(M['Retinexformer (ours)'])

    psnr = lambda d: float(10 * np.log10(1 / max(float((d ** 2).mean()), 1e-10)))
    res = {}
    for n, fn in M.items():
        rec = dict(lol=[], mix=[], dark=[], bright=[], ssim=[]); ph = {}
        for p in sorted(glob.glob(f'{ROOT}/data/LOLv1/Test/input/*.png')):
            lo, gt = read(p), read(p.replace('/input/', '/target/'))
            rec['lol'].append(psnr((fn(lo).astype(np.float32) - gt) / 255))
            for mn, m in masks(*gt.shape[:2]).items():
                for g in (1.0, 1.5, 2.0):
                    t = np.where(m[..., None], np.clip(gt * g, 0, 255), gt).round().astype(np.uint8)
                    x = np.where(m[..., None], t, lo).astype(np.uint8)
                    o = fn(x); d = (o.astype(np.float32) - t) / 255
                    rec['mix'].append(psnr(d)); rec['dark'].append(psnr(d[~m])); rec['bright'].append(psnr(d[m]))
                    rec['ssim'].append(float(ssim(t, o, channel_axis=2, data_range=255)))
                    if p.endswith('/111.png') and g == 1.5 and mn == 'window':
                        od = f'{ROOT}/results/mixed/{n}'; os.makedirs(od, exist_ok=True)
                        for nm, im in (('out', o), ('in', x), ('gt', t)): cv2.imwrite(f'{od}/lolmix_{nm}.png', im[..., ::-1])
        for p in sorted(glob.glob(f'{ROOT}/data/unpaired/*/*')):
            img = read(p); s = 1200 / max(img.shape[:2])
            if s < 1: img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            o = fn(img); a, b = (v.astype(np.float32) / 255 for v in (img, o))
            br = cv2.GaussianBlur(luma(a), (0, 0), 3) > 0.7
            key = '/'.join(p.split('/')[-2:]); od = f'{ROOT}/results/mixed/{n}'; os.makedirs(od, exist_ok=True)
            cv2.imwrite(f"{od}/{key.replace('/', '_').rsplit('.', 1)[0]}.png", o[..., ::-1])
            if br.mean() < 0.02: continue
            c = np.linalg.norm((cv2.cvtColor(b, cv2.COLOR_RGB2LAB) - cv2.cvtColor(a, cv2.COLOR_RGB2LAB))[..., 1:], axis=2)
            ph[key] = float((((c > 20) | (luma(a) - luma(b) > 0.1)) & br).sum() / br.sum())
        v = np.array(list(ph.values()))
        res[n] = {**{k: float(np.mean(x)) for k, x in rec.items()}, 'n_real': len(v), 'damage_mean': float(v.mean()),
                  'fail_5pct': int((v > .05).sum()), 'fail_1pct': int((v > .01).sum()), 'fail_20pct': int((v > .2).sum()),
                  'lol_per_image': rec['lol'], 'mix_per_image': rec['mix'], 'real': ph}
        r = res[n]
        print(f"{n:32s} LOL {r['lol']:.2f} | Mix {r['mix']:.2f} dark {r['dark']:.2f} bright {r['bright']:.2f} ssim {r['ssim']:.3f}"
              f" | real: damaged {100*r['damage_mean']:.1f}% fail>1/5/20%: {r['fail_1pct']}/{r['fail_5pct']}/{r['fail_20pct']} of {len(v)}", flush=True)
    json.dump(res, open(f'{ROOT}/results/mixed_metrics.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
