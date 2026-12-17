"""Un-blind and aggregate the v3 photo + video ratings from two raters (1 and 3).
Rater 1 is reported to have misread the photo 'bright' and 'dark' scales, so every table is given as rated and with those
two columns reversed (6 - score). This plan was fixed before the keys were opened. 'Natural' and 'best' are never changed."""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT
CRIT = {'photo': ['bright', 'dark', 'natural'], 'video': ['stable', 'bright', 'natural']}; RATERS = '13'
KEYS = {'photo': 'blind_eval_v3_key_DO_NOT_OPEN.csv', 'video': 'blind_eval_v3_video_key_DO_NOT_OPEN.csv'}
R = {}
for r in RATERS:
    rows = list(csv.DictReader(open(f'{ROOT}/blind_eval_v3_scores/rater{r}.csv'))); assert len(rows) == 112
    for x in rows: R[r, x['part'], x['item'], x['option']] = [int(x[f'score{k}']) for k in (1, 2, 3)] + [x['best'] == 'x']
out = {}
for part, kf in KEYS.items():
    K = list(csv.reader(open(f'{ROOT}/{kf}')))[1:]; M = sorted(K[0][2:]); ours = next(m for m in M if m.startswith('FT v4'))
    # rater x item x method x (3 scores, best)
    raw = np.array([[[R[r, part, k[0], 'ABCD'[k[2:].index(m)]] for m in M] for k in K] for r in RATERS], float)
    rev = raw.copy()
    if part == 'photo': rev[0, :, :, :2] = 6 - rev[0, :, :, :2]
    idx = np.random.default_rng(0).integers(0, len(K), (10000, len(K))); out[part] = {}
    for name, a in (('as_rated', raw), ('rater1_reversed', rev)) if part == 'photo' else (('as_rated', raw),):
        print(f'\n{part} [{name}], {len(K)} items x {len(RATERS)} raters'); out[part][name] = {}
        for j, m in enumerate(M):
            d = {c: float(a[:, :, j, i].mean()) for i, c in enumerate(CRIT[part])}
            d['by_rater'] = {r: a[q, :, j, :3].mean(0).tolist() for q, r in enumerate(RATERS)}
            d['best_votes'] = int(a[:, :, j, 3].sum()); d['best_by_rater'] = a[:, :, j, 3].sum(1).astype(int).tolist()
            if m != ours:
                df = (a[:, :, M.index(ours), :3] - a[:, :, j, :3]).mean(0)
                d['ours_minus_this_ci95'] = {c: np.percentile(df[:, i][idx].mean(1), [2.5, 97.5]).round(2).tolist() for i, c in enumerate(CRIT[part])}
            out[part][name][m] = d
            print(f'{m:31s}', ' '.join(f'{c} {d[c]:.2f}' for c in CRIT[part]), '| best', d['best_votes'], d['best_by_rater'],
                  '| by rater', {r: np.round(v, 2).tolist() for r, v in d['by_rater'].items()}, '| ours-this CI', d.get('ours_minus_this_ci95'))
json.dump(out, open(f'{ROOT}/results/blind_eval_v3.json', 'w'), indent=1)
