"""Combine completed blind_eval_v2/scores_rater*.csv with the key. Run only after all raters have finished."""
import csv, glob, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_lol import ROOT
key = {r['photo']: r for r in csv.DictReader(open(f'{ROOT}/blind_eval_v2_key_DO_NOT_OPEN.csv'))}
C = ['bright_areas_1to5', 'dark_areas_1to5', 'naturalness_1to5']; s = defaultdict(lambda: defaultdict(list)); best = defaultdict(int); miss = 0
for f in sorted(glob.glob(f'{ROOT}/blind_eval_v2/scores_rater*.csv')):
    for r in csv.DictReader(open(f, encoding='utf-8-sig')):
        m = key[r['photo'].zfill(2)][r['option']]; best[m] += bool(r['best_of_four_x'].strip())
        for c in C:
            if r[c].strip(): s[m][c].append(float(r[c]))
            else: miss += 1
if miss: print(f'WARNING: {miss} scores are missing')
for m in sorted(s): print(f'{m:32s}', *(f"{c.split('_1')[0]} {sum(v) / len(v):.2f}" for c, v in s[m].items()), f'best: {best[m]}/{sum(best.values())}')
