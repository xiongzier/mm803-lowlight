# Part 2: fixing bright regions, and reducing video flicker

**Use this page as the only source of numbers for the slides and the report.** Final method: **Ours v3** (on video: Ours v3 + temporal filter). This page replaces the v2 version.

## The gap

Supervised models trained on LOL-v1 only see uniformly dark inputs. In photos that mix dark and bright areas, Retinexformer turns skies and lamps yellow or brown. Run frame by frame on video, it also flickers.

The bright-region failure is **not our discovery**: [arXiv:2511.15496](https://arxiv.org/abs/2511.15496) reports that LOL-v1-trained Retinexformer oversaturates skies, and addresses it with a new multi-intensity dataset. Please read and cite it. Our question is narrower: *can it be fixed using only the existing LOL-v1 pairs, with no new data, no video training data and no change to the network?* We have only done a quick search, so the literature survey must check whether this has been done before. For the consistency loss, cite StableLLVE (Zhang et al., CVPR 2021), which trains video stability from single images in a similar way.

## Our method

Three parts. Parts 1 and 2 change only the training of Retinexformer; part 3 is a post-process for video.

1. **Mixed-exposure augmentation (from v1/v2).** Take a LOL training pair. Draw a smooth random mask and brighten the target inside it by a random gain of 1-2.5. Where the brightened target is really bright (smooth step on blurred brightness, 0.35 to 0.65), use it as the input too, so the network learns to leave bright areas unchanged. Elsewhere keep the real dark input. **v3 applies this to 25% of training crops** (v1/v2: 50%).
2. **Consistency loss (new in v3).** For each training crop, make a second copy with fresh camera-like noise, 8-bit rounding and a random shift of up to 2 pixels. This copy stands in for the next video frame. The network must give the same output for both copies (L1 after undoing the shift, weight 1). No video is used.
3. **Temporal filter (new in v3, video only).** Each output frame is averaged with the previous filtered frame after motion compensation (optical flow between the current output and the previous filtered frame), with weight 0.5. Pixels where the motion is unreliable or the colour differs strongly are not averaged. It uses only our own outputs, never the reference video.

Training: fine-tune our part-1 Retinexformer for 30,000 iterations (about 50-100 minutes on one RTX 4080 SUPER). Config: `configs/FT_v4_p25.yml`.

**Naming:** "Ours v3" in slides and the report is the run called `FT v4 p25` in the code, configs, logs and JSON files.

### How v3 was chosen (say this in the report)

To avoid tuning on the test set, we split the 16 SDSD test clips once, at random (seed 2026), into a **development half** (3 indoor + 5 outdoor clips) and a **final half** (the other 8, file `results/sdsd_split.json`). All design choices used the development half only. The final half was run once, after v3 was fixed.

Variants tried on the development half (video columns with the temporal filter):

| Variant | Indoor PSNR | Indoor flicker | Damaged | LOL-v1 | LOL-Mix |
|---|---|---|---|---|---|
| v2 + filter (no consistency loss) | 21.08 | 4.40 | 5.0% | 23.10 | 18.31 |
| Consistency weight 1, mixing 50% | 19.10 | 1.48 | 0.0% | 22.77 | 18.32 |
| Consistency weight 5, mixing 50% | 19.49 | 0.97 | 0.0% | 21.27 | 17.93 |
| Weight 1, stricter bright threshold (0.55-0.85) | 18.59 | 1.43 | 0.1% | 23.12 | 17.28 |
| **Weight 1, mixing 25% (v3, final)** | 18.95 | 1.36 | 5.2% | 22.89 | 18.04 |
| Weight 1, mixing 25%, max gain 1.5 | 18.92 | 1.35 | 24.2% | 22.81 | 18.43 |
| Weight 1, mixing 15% | 18.54 | 1.34 | 7.2% | 23.36 | 18.04 |
| *Retinexformer (ours), no filter* | 22.21 | 5.61 | 83.7% | 23.27 | 11.97 |
| *Normal-light reference* | – | 1.49 | 5.4% | – | – |

The differences between the weight-1 variants are small. v3 was chosen as the best balance; this is a judgement call, not a clear winner. Weight 5 was rejected because it costs 1.8 dB on LOL-v1.

## Results on images

| Method | LOL-v1 PSNR | LOL-Mix PSNR | LOL-Mix dark area | LOL-Mix bright area | LOL-Mix SSIM | Real photos: damaged bright pixels |
|---|---|---|---|---|---|---|
| Zero-DCE (our training) | 17.02 | 15.50 | 16.89 | 15.33 | 0.627 | 4.1% |
| Retinexformer (official weights) | 25.17 | 11.50 | 18.52 | 6.76 | 0.653 | 56.5% |
| Retinexformer (our training) | 23.27 | 11.97 | 18.99 | 7.22 | 0.658 | 60.9% |
| Control: fine-tuned without mixing | 23.54 | 11.33 | 19.10 | 6.58 | 0.650 | 52.9% |
| Retinexformer + blend, first settings | 23.27 | 15.26 | 18.98 | 13.22 | 0.760 | 0.1% |
| Retinexformer + blend, tuned on the test set | 21.50 | 17.79 | – | – | – | – |
| Ours v1 | 22.65 | **18.82** | 18.31 | **23.70** | 0.802 | 0.0% |
| Ours v2 | 23.10 | 18.31 | 20.85 | 16.45 | **0.811** | 0.0% |
| **Ours v3 (final)** | 22.89 | 18.04 | **20.89** | 15.38 | 0.790 | 0.1% |

PSNR in dB, higher is better. The temporal filter does not apply to single images, so the v3 row is the network alone.

On images v3 is about the same as v2 (LOL-v1 -0.2 dB, LOL-Mix -0.3 dB). The reason to prefer v3 is video.

![PSNR](figs/mixed_psnr.png)
![Comparison](figs/mixed_comparison.jpg)

The examples in the second figure were chosen to show the failure. They are not a random sample.

## Results on video

All networks run frame by frame. **No model was trained on video.** Data: SDSD (indoor and outdoor static-camera sets, 26-31 frames per clip, 960 x 512).

### Final half: the unbiased test (8 clips, run once)

| Method | Indoor PSNR | Indoor flicker | Outdoor flicker | Damaged bright pixels |
|---|---|---|---|---|
| Retinexformer (our training) | **22.99** | 3.97 | 5.75 | 93.1% |
| Retinexformer + temporal filter | **23.10** | 2.17 | 2.77 | 93.2% |
| Retinexformer + blend | 22.69 | 4.05 | 5.74 | 9.9% |
| Ours v2 | 16.02 | 7.49 | 7.42 | 0.4% |
| Ours v3, no filter | 19.18 | 2.98 | 4.35 | 0.2% |
| **Ours v3 + temporal filter (final)** | 19.19 | **1.78** | **2.09** | **0.1%** |
| Normal-light reference | – | 1.32 | 5.76 | 1.8% |

### All 16 official test clips (for comparison with earlier tables; the development half was used for choosing v3)

| Method | Indoor PSNR | Indoor flicker | Outdoor PSNR | Outdoor flicker | Damaged bright pixels |
|---|---|---|---|---|---|
| Zero-DCE (our training) | 19.11 | 8.05 | 12.16 | 8.97 | 2.0% |
| Retinexformer (official weights) | 20.78 | 4.41 | 13.54 | 5.53 | 76.1% |
| Retinexformer (our training) | 22.60 | 4.79 | 14.24 | 5.34 | 90.4% |
| Control: fine-tuned without mixing | **23.54** | 4.63 | 14.54 | 5.35 | 87.2% |
| Retinexformer + blend | 22.48 | 4.83 | 14.26 | 5.34 | 10.0% |
| Retinexformer + temporal filter | 22.70 | 2.62 | 14.27 | 2.56 | 90.5% |
| Ours v1 | 16.89 | 9.28 | **17.60** | 9.27 | 5.9% |
| Ours v2 | 18.47 | 8.33 | 14.45 | 6.67 | 1.7% |
| Ours v3, no filter | 19.07 | 2.72 | 13.53 | 3.94 | 1.6% |
| **Ours v3 + temporal filter (final)** | 19.07 | **1.57** | 13.54 | **1.89** | **1.6%** |
| Normal-light reference | – | 1.41 | – | 5.32 | 2.8% |

Flicker: average change between neighbouring frames after motion compensation (flow from the reference frames), as a percentage of mean output brightness. Lower is better. Do not use outdoor PSNR to rank methods: the outdoor references are dark themselves (the unprocessed input scores 19.59 dB).

**What the video results show**
- **Lamps:** v3 keeps bright areas intact (93.1% to 0.1% damaged on the final half). The temporal filter alone does not fix this (93.2%).
- **Flicker:** the consistency loss alone cuts indoor flicker from 3.97 to 2.98 and outdoor from 5.75 to 4.35, without any video data. With the filter, v3 reaches 1.78 indoors, close to the reference (1.32).
- **v3 vs v2:** better on every video number: indoor PSNR +3.2 dB, indoor flicker 7.49 to 1.78, and the wall blotches are gone.
- **Indoor PSNR cost:** v3 is 3.8 dB below Retinexformer indoors on the final half. This is a real loss: v3 output is greyer and slightly softer (see the marble pillar in the second row of the figure). Fitting a per-channel gain and offset to the reference before measuring (a diagnostic only) still leaves a 4.4 dB gap on the final half (26.90 vs 22.48), so it is not just overall brightness.

![Video](figs/video_comparison.jpg)

Demo for the slides: [`figs/video_demo.mp4`](figs/video_demo.mp4). Two clips (MVI_0906 outdoor, pair19 indoor, both from the final half), Input / Retinexformer / Ours v3 + filter / reference, slowed to 10 fps, each played three times.

## Blind visual rating

Two raters, both members of this team, scored 20 random real photos and the 8 final-half video clips. Each item showed the input and four unlabelled results in shuffled order. Scores run from 1 (worst) to 5 (best); each rater also picked the single best result per item. The third member did not rate.

**Photos** (20 photos x 2 raters, scores as rated)

| Method | Bright areas | Dark areas | Natural | Picked best (of 40) | Rater 1 / rater 3 |
|---|---|---|---|---|---|
| Zero-DCE | 3.50 | 3.42 | 3.50 | 9 | 3 / 6 |
| Retinexformer | 2.80 | 3.60 | 2.35 | 1 | 1 / 0 |
| Retinexformer + blend | 3.12 | **3.98** | 3.77 | 14 | 10 / 4 |
| **Ours v3** | **3.60** | 3.58 | **3.90** | **16** | 6 / 10 |

**Videos** (8 clips x 2 raters)

| Method | Stable | Bright areas | Natural | Picked best (of 16) | Rater 1 / rater 3 |
|---|---|---|---|---|---|
| Retinexformer | 2.81 | 3.62 | 2.81 | 1 | 0 / 1 |
| Retinexformer + blend | 2.88 | **3.75** | 3.19 | 2 | 1 / 1 |
| Retinexformer + temporal filter | **3.69** | **3.75** | **3.88** | 6 | 4 / 2 |
| **Ours v3 + temporal filter** | 3.50 | 3.56 | 3.38 | **7** | 3 / 4 |

**Scale problem, must be reported.** On photos the two raters' bright-area and dark-area scores ran in opposite directions (within-photo correlation -0.35 and -0.32). Rater 1 was then reported to have misread these scales and was not asked to re-rate. Reversing these two columns for rater 1 (6 minus the score) gives:

| Method | Bright areas, reversed | Dark areas, reversed |
|---|---|---|
| Zero-DCE | 3.05 | **3.88** |
| Retinexformer | 2.30 | 2.90 |
| Retinexformer + blend | 3.12 | 2.73 |
| **Ours v3** | **3.20** | 3.77 |

The reversal was decided after the ratings were in but before the key was opened. It is a guess about what rater 1 meant, and for dark areas it fits poorly: before reversal, rater 1 scored dark areas higher on the photos they picked as best. **Base conclusions on "natural" and "picked best", which are not affected.**

**What the ratings support**
- On photos, ours is rated more natural than the original Retinexformer (3.90 vs 2.35; 95% interval of the difference 1.08 to 1.98, resampling photos) and is picked best 16 times against 1.
- On photos, ours and the simple blend are too close to call (16 vs 14 picks; naturalness difference -0.38 to 0.65), and the raters disagree: rater 1 prefers the blend, rater 3 prefers ours.
- On video, ours and Retinexformer + temporal filter are too close to call (7 vs 6 picks). The raters did not see an advantage for our lamp repair (bright areas 3.56 vs 3.75).

**Limits:** two raters, both on the project and one of them ran the experiments, so recognising our output cannot be ruled out; 8 clips only; no independent raters.

## What the tests are

- **LOL-v1**: the 15 standard test pairs.
- **LOL-Mix**: our synthetic test set with ground truth. 15 LOL test pairs x 3 bright-region shapes x 3 gains = 135 images. The shapes are sharp-edged (top band, ellipse, rectangle), unlike the smooth random masks used in training.
- **Real photos**: 84 of the 128 DICM/LIME/MEF/NPE/VV photos, those with at least 2% bright pixels. A bright pixel counts as damaged if its colour shifts by more than 20 in Lab a/b, or its brightness drops by more than 0.1. Thresholds set before seeing results. The same rule is used on video.
- **Control**: the same fine-tuning without mixing. It shows that the image gain comes from the mixing, not from extra training.
- **Blend**: a training-free alternative that pastes the input back where it is already bright.
- **Retinexformer + temporal filter**: shows what the filter alone does, so the effect of our training can be separated from it.

## What we can and cannot say

**Supported**
- On images, v3 raises LOL-Mix PSNR by 6.1 dB over the model we started from (better on 134 of 135 images) and by 6.7 dB over the control (135 of 135). The cost on LOL-v1 is 0.4 dB.
- v3 beats the best-tuned blend on LOL-Mix by 0.25 dB (small) and on LOL-v1 by 1.4 dB.
- Photos with more than 5% of bright pixels damaged: 84 of 84 before, 0 of 84 with v3.
- On unseen video clips, v3 + filter repairs lamps (93.1% to 0.1% damaged) and cuts flicker (indoor 3.97 to 1.78, outdoor 5.75 to 2.09).
- The consistency loss reduces flicker on its own, with no video training data.
- No new data and no change to the network.

**Limitations: these must be in the report**
- Indoor video PSNR is 3.8 dB below the original model on the final half. Outputs are greyer and softer. We could not fix this within the time available; it appeared in every variant with the consistency loss.
- The temporal filter alone already gives most of the flicker reduction for the original model (3.97 to 2.17). Our training adds the lamp repair and a smaller further flicker reduction.
- The development half has only 8 clips, and seven variants were compared on it. The final half (8 clips) is small too.
- v1 and v2 were designed after seeing all 16 clips, so for them SDSD is not an unseen test.
- Bright detail can be washed out (e.g. cloud texture in the church photo); the damage metric misses this.
- One training run per setting and only 15 LOL test scenes.
- LOL-Mix is synthetic and built on the same idea as our training data, so it favours our method. The damage metric uses the input as reference, so it rewards leaving bright areas unchanged.
- SDSD clips last about one second, move slowly and contain few bright pixels.

**Do not say**
- That people preferred our method overall, or that the ratings show better video: the blind rating is a near tie with the blend on photos and with Retinexformer + temporal filter on video.
- "Independent" or "three" raters.
- "State of the art", or "better than Retinexformer" without adding "on mixed-exposure images" or "on bright regions and flicker".
- That we discovered the bright-sky failure.
- That we improve overall video quality: PSNR goes down indoors.
- That the temporal filter is new: flow-guided recursive filtering is standard.

## Reproduce

Needs part 1's final checkpoint at `Retinexformer/experiments/Repro_RetinexFormer_LOL_v1/models/net_g_150000.pth`. For video, unpack the SDSD `indoor_static_np` and `outdoor_static_np` archives linked in the Retinexformer README into `data/SDSD/`.

```bash
cd Retinexformer
for c in FT_control FT_mixed FT_mixed_v2 FT_v4_p25; do PYTHONPATH=. python basicsr/train.py --opt Options/$c.yml; done
cd ..
E=Retinexformer/experiments
A=("Retinexformer (ours)=rf:$E/Repro_RetinexFormer_LOL_v1/models/net_g_150000.pth" "FT control=rf:$E/FT_control/models/net_g_30000.pth" "FT mixed=rf:$E/FT_mixed/models/net_g_30000.pth" "FT mixed v2=rf:$E/FT_mixed_v2/models/net_g_30000.pth" "FT v4 p25=rf:$E/FT_v4_p25/models/net_g_30000.pth")
python scripts/eval_mixed.py "${A[@]:1}"
TF="Retinexformer (ours)=0.5,FT v4 p25=0.5" python scripts/eval_video.py "${A[@]}"                        # all 16 clips
SDSD_SPLIT=final TF="Retinexformer (ours)=0.5,FT v4 p25=0.5" python scripts/eval_video.py "${A[0]}" "${A[3]}" "${A[4]}"
python scripts/blend_sweep.py
python scripts/make_mixed_figs.py
python scripts/make_video_demo.py
```

The other configs (`FT_v3_*`, `FT_v4_gate`, `FT_v5_*`) are the development-half variants in the table above; their evaluation logs are in `logs/eval_*_v3/v4/v5.log`.
