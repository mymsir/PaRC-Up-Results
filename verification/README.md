# PaRC-Up | Aggregate verification subset

Aggregate records and offline checks, version 1.0.0, for *PaRC-Up: Probing Fine-Scale Feature Reuse During Upsampling for RGB-D Semantic Segmentation*, by Yuming Mu, Xuemei Guan, Zihan Wang and Siwei Wang.

## Run the checks

Use Python 3.10+ with NumPy and pandas in an environment outside this directory. Extract the archive at a short path. From the folder containing this file run

```sh
python -m pip install -r requirements.txt
python -B check_aggregate.py
```

The check runs offline on CPU in temporary folders. Keep the extracted files and line endings intact. The inventory describes and verifies all files except itself. The check compares regenerated and stored results. It does not invoke a segmentation model.

## Evidence and limits

- The checker runs seven WildScenes analysis modules, timing and early NYU designs. Eight are unchanged. The Self script and its internal file list were adapted to the segment representation below. The checker compares regenerated CSVs against the archived results. Three scripts perform internal checks without writing tables. WildScenes uses a custom traversal split. The 17-class selection and the 15-class rescoring refer to the same checkpoint. The training and development sets overlap the official test list by 1,520 and 613 frames respectively. Results are not official benchmark scores. The AB-B run for seed 43 (71 observed epochs) remains truncated.
- Both segment archives retain class counts for the 20-part partition only. For the 5- and 10-part partitions, the CSVs contain only the mIoU after each omission. The checker recomputes differences for each seed and their mean against two archived 35-row series. It can reconstruct mIoU from counts only for the 20-part partition. Overlapping comparisons are dependent. Multiple count resolutions were withheld because differencing their boundaries can isolate individual frames.
- NYU Depth V2 used independently trained models. In `nyu_pooled.npz`, source arrays follow PaRC-Up and Self, seeds 43–45, then 40 classes. Factor arrays follow A0, A1, A2 and PaRC-Up for seeds 43 and 44. Their counts are summed over 215 test scenes before computing IoU. The endpoint matrices follow seeds 43 and 44, then Fixed635 PaRC-Up, Fixed635 Self and the final BestDev635 PaRC-Up evaluation, then reference and predicted classes. Scores use the same fixed 40 classes as the original analysis.
- The 900 BestDev635 evaluations span 18 fits with two shared seeds. Comparisons cover peak, final, last-ten mean, boundary score at selection and all-window mean. Same-seed refits and the balanced sensitivity calculation do not add seeds. Test scores and development scores are separate.
- The file `nyu_mechanism.npz` contains counts summed over scenes. For the shift contrast, `correct` follows matching rule, seed, H+, H−, U+, U− within the direction axis, then near/interior band. `transition` contains both correct, repaired, damaged and both incorrect by seed, intervention and band. P1 uses the full image. M1 and the calibrated shifts use the archived cropped region. Positive and negative results are retained. The checker reproduces P1 transition point estimates and M1 mean rows. Interval columns are archived only. These are fixed-weight responses and do not identify training effects.
- No per-image or per-scene input tables, masks, predictions, model weights or full training implementation are distributed here. The subset cannot regenerate individual-image panels, input fingerprints, scene bootstrap intervals, scene omission statistics, per-image response ratios or training runs. The reported numbers in companion tables, where included, remain reference values unless the checker explicitly tests them.

## Optional independent split check

Obtain [WildScenes](https://doi.org/10.25919/aetq-q420) and [the original opt2d files](https://github.com/csiro-robotics/WildScenes/tree/9eb4e10b4483a634159e2b371be0437e465fe218/data/splits/opt2d) under their providers' terms. Use the original directory names and unmodified CSV bytes. The script reads image filenames and outputs totals only.

```sh
python -B check_ws_splits.py --root /path/to/WildScenes2d --opt2d /path/to/opt2d --summary analyses/ws_contrasts/data/split.csv
```

The split check is separate from the default numerical checks. It cannot verify pixels or model weights. Consult the [NYU Depth V2 provider](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) for the original dataset. Source data alone cannot recreate trained model outputs.

## Provenance

- K. Vidanapathirana et al. [WildScenes](https://doi.org/10.1177/02783649241278369), IJRR 44(4), 532–549 (2025). [Data](https://doi.org/10.25919/aetq-q420) © CSIRO 2024, CC BY-NC-SA 4.0. The authors evaluated a custom traversal split and produced the reported statistics. The original lists, source frames, annotations and per-frame matrices are excluded.
- N. Silberman, P. Kohli, D. Hoiem and R. Fergus. [Indoor Segmentation and Support Inference from RGBD Images](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), ECCV 2012. See also S. Gupta et al., [Perceptual Organization and Recognition of Indoor Scenes from RGB-D Images](https://openaccess.thecvf.com/content_cvpr_2013/papers/Gupta_Perceptual_Organization_and_2013_CVPR_paper.pdf), CVPR 2013. No NYU images, source label maps, remapping files or original split files are supplied.

The study team collected the experiment records. ChatGPT and Codex assisted with analysis code and packaging. The scripts use deterministic calculations on archived counts and scores.

## Reading the tables

Scores use percentages and differences use percentage points (pp), unless the field states another unit. A0 is bilinear interpolation, A1 is DySample, A2 combines bilinear interpolation with residual correction and CTRL-DyLocal denotes PaRC-Up. Self uses a second copy of the bilinear reference in the residual branch. Both models retain the direct fine-scale path. The corrections in the two trained models need not have the same weights. AB-A and AB-B are earlier designs. Alt denotes an alternative fusion design.

Fixed795 uses 795 training images and 654 test images. Fixed635 and BestDev635 use 635 training and 160 development images. The archived confidence limits describe conditional variability under the original resampling procedure. The verification subset omits the per-scene data needed to resample scenes.

The following Fixed635 tables in `pooled/` report aggregate results only. The extra script `check_frozen.py` runs as part of `check_aggregate.py`.

| File | Quantity and check |
| --- | --- |
| overall.csv | 75 conditions for the full and cropped grids. Each has results for seeds 43 and 44 and their mean. The script verifies the means. PA denotes pixel accuracy. The three pixel-distance bands are 0–2, 3–5 and at least 6 pixels. A flip counts a changed label, regardless of correctness. |
| substitution_scale.csv | Paired differences for substitution with fixed or recomputed fusion weights and for rescaling. The script computes each of the 480 point differences from overall.csv. |
| cross_rule.csv | The script computes the H-minus-U difference in near-minus-interior accuracy, averaged over the pp and mm shifts on the cropped grid, under two matching rules at scales 0.5, 1 and 2. Relative attenuation is 100 times one minus the absolute residual-matched to input-matched ratio. A negative value denotes amplification. |
| frozen_deletion.csv | The script verifies the seed arithmetic of the 70 paired means. The separately trained Self comparison and interventions in a frozen model are distinct. The underlying individual predictions are unavailable here. |

For the complete file list and the role of each file, see [inventory.csv](inventory.csv). The individual analysis scripts may write tables when invoked directly. Use the top-level checker to keep the original files intact.
