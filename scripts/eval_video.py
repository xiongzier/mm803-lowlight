"""Frame-by-frame video test on the 16 official SDSD test clips (6 indoor, 10 outdoor; ~30 frames, 960x512).

No model is trained on video. Per method:
  PSNR / SSIM against the normal-light frame
  flicker : 100 x mean |out_t - warp(out_t+1)| / mean output luma. Flow comes from the normal-light frames (DIS), pixels failing
            a forward-backward check are ignored. Dividing by brightness stops brighter outputs looking worse. GT = floor.
  bright  : the same on pixels where the input is already bright (smoothed luma > 0.7), pooled over clips
  damaged : share of those bright pixels that change colour or darken (same definition as eval_mixed.py)
Usage: python scripts/eval_video.py name=rf:PATH ...
"""
import glob, json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT, to_np, load_rf, load_zdce
from eval_mixed import luma, blend
from skimage.metrics import structural_similarity as ssim

T = dict(indoor=['pair11', 'pair21', 'pair1', 'pair19', 'pair4', 'pair9'],
         outdoor=['MVI_' + s for s in '0898 0928 0906 0975 1001 0997 1003 1026 1030 1032'.split()])
SPLIT = os.environ.get('SDSD_SPLIT', 'test')  # test (all 16 clips) | dev | final
# 'dev' / 'final': halves of the official test clips (results/sdsd_split.json, seeded). Development uses only 'dev'.
if SPLIT in ('dev', 'final'):
    T = json.load(open(f'{ROOT}/results/sdsd_split.json'))[SPLIT]
DATA = f'{ROOT}/data/SDSD'
SUF = '' if SPLIT == 'test' else '_' + SPLIT
W, H = 960, 512
GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
warp = lambda im, f: cv2.remap(im, GX + f[..., 0], GY + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def temporal_filter(O, alpha):
    """Flow-guided recursive filter on a method's own outputs: y_t = (1-a) o_t + a warp(y_{t-1}). No reference frames used.
    Pixels whose flow fails a forward-backward check, or whose colour differs strongly, keep the current frame."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); g = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    Y = [O[0].astype(np.float32)]
    for o in O[1:]:
        o = o.astype(np.float32); prev = Y[-1].clip(0, 255).astype(np.uint8)
        f, r = dis.calc(g(o.astype(np.uint8)), g(prev), None), dis.calc(g(prev), g(o.astype(np.uint8)), None)
        w = warp(Y[-1], f); ok = (np.linalg.norm(f + warp(r, f), axis=2) < 1) & (np.abs(w - o).mean(2) < 25)
        a = alpha * cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 2)[..., None]
        Y.append((1 - a) * o + a * w)
    return [y.round().clip(0, 255).astype(np.uint8) for y in Y]


load = lambda p: cv2.resize(np.load(p), (W, H))[..., ::-1].copy()  # files are BGR


def main():
    P = {'Retinexformer (official)': ('rf', f'{ROOT}/pretrained/retinexformer/LOL_v1.pth'),
         'Retinexformer (ours)': ('rf', f'{ROOT}/Retinexformer/experiments/Repro_RetinexFormer_LOL_v1/models/net_g_150000.pth'),
         'Zero-DCE (ours)': ('zdce', f'{ROOT}/Zero-DCE/Zero-DCE_code/snapshots_repro/Epoch199.pth')}
    for a in sys.argv[1:]:
        n, r = a.split('=', 1); P[n] = tuple(r.split(':', 1))
    M = {'Input': lambda x: x}
    for n, (k, p) in P.items():
        run = (load_rf if k == 'rf' else load_zdce)(p)[1]; M[n] = lambda img, run=run: to_np(run(img))
    M['Retinexformer (ours) + blend'] = blend(M['Retinexformer (ours)']); M['GT'] = None
    TF = [(n, float(v)) for n, v in (e.rsplit('=', 1) for e in os.environ.get('TF', '').split(',') if e)]  # e.g. TF='Retinexformer (ours)=0.5,Retinexformer (ours)=0.8'
    for n, al in TF: M[f'{n} + TF{al:g}'] = M[n]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); g = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    rec = {n: {} for n in M}
    for part, clips in T.items():
        for c in clips:
            F = sorted(glob.glob(f'{DATA}/{part}_static_np/input/{c}/*.npy'))
            X = [load(f) for f in F]; Y = [load(f.replace('/input/', '/GT/')) for f in F]
            fl = []
            for a, b in zip(Y, Y[1:]):
                f, r = dis.calc(g(a), g(b), None), dis.calc(g(b), g(a), None)
                fl.append((f, np.linalg.norm(f + warp(r, f), axis=2) < 0.5))
            br = [cv2.GaussianBlur(luma(x.astype(np.float32) / 255), (0, 0), 3) > 0.7 for x in X]
            for n, fn in M.items():
                O = Y if n == 'GT' else [fn(x) for x in X]
                if ' + TF' in n: O = temporal_filter(O, float(n.rsplit(' + TF', 1)[1]))
                od = f'{ROOT}/results/video{SUF}/{n}/{c}'; os.makedirs(od, exist_ok=True)
                for i, o in enumerate(O): cv2.imwrite(f'{od}/{i:03d}.png', o[..., ::-1])
                o = [v.astype(np.float32) / 255 for v in O]; mu = np.mean([luma(v).mean() for v in o]); e, eb = [], []
                for i, (f, ok) in enumerate(fl):
                    d = np.abs(o[i] - warp(o[i + 1], f)).mean(2); e.append(d[ok].mean()); eb.append(d[ok & br[i]])
                dm = nb = 0
                for x, v, m in zip(X, o, br):
                    x = x.astype(np.float32) / 255
                    ch = np.linalg.norm((cv2.cvtColor(v, cv2.COLOR_RGB2LAB) - cv2.cvtColor(x, cv2.COLOR_RGB2LAB))[..., 1:], axis=2)
                    dm += int((((ch > 20) | (luma(x) - luma(v) > .1)) & m).sum()); nb += int(m.sum())
                eb = np.concatenate(eb)
                rec[n][c] = dict(part=part, luma=float(mu), flicker=float(100 * np.mean(e) / mu), bright_err_sum=float(eb.sum()), bright_err_n=int(eb.size),
                                 damaged=dm, bright_px=nb, psnr=None if n == 'GT' else float(np.mean([10 * np.log10(1 / ((v - y / 255.) ** 2).mean()) for v, y in zip(o, Y)])),
                                 ssim=None if n == 'GT' else float(np.mean([ssim(y, v, channel_axis=2, data_range=255) for v, y in zip(O[::5], Y[::5])])))
            print('done', c, flush=True)
    for n, r in rec.items():
        s = f'{n:30s}'
        for part in T:
            v = [x for x in r.values() if x['part'] == part]
            s += f" | {part} " + ('' if n == 'GT' else f"PSNR {np.mean([x['psnr'] for x in v]):.2f} SSIM {np.mean([x['ssim'] for x in v]):.3f} ") + f"flicker {np.mean([x['flicker'] for x in v]):.2f} luma {np.mean([x['luma'] for x in v]):.2f}"
        q = lambda k: sum(x[k] for x in r.values())
        print(s + f" | bright flicker {100 * q('bright_err_sum') / q('bright_err_n'):.2f} damaged {100 * q('damaged') / q('bright_px'):.1f}%")
    json.dump(rec, open(f'{ROOT}/results/video_metrics{SUF}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
