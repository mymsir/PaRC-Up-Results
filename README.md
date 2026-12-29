# PaRC-Up experimental results and verification code

**Version 1.0.0** · Yuming Mu, Xuemei Guan, Zihan Wang and Siwei Wang

This repository accompanies *PaRC-Up: Probing Fine-Scale Feature Reuse During Upsampling for RGB-D Semantic Segmentation*. It contains aggregate experimental records and the Python code for checking selected results.

PaRC-Up reuses a fine-scale feature in a correction branch while retaining its direct path to multiscale fusion. The Self control changes the second input of that branch and trains the model independently. Deleting a contribution at fixed weights answers a different question about the response of an already trained model.

## Verify the results

Clone this repository or extract a source ZIP. In an isolated Python environment, run these commands from the repository root.

~~~sh
python -m pip install -r verification/requirements.txt
python -B verification/check_aggregate.py
~~~

The checks run offline on CPU. They require Python 3.10 or later, NumPy and pandas. The release was tested with Python 3.13.3, NumPy 2.5.5 and pandas 3.1.2. No GPU, weights or source datasets are needed. Keep the environment outside `verification/` and leave assertions enabled. The checker verifies file digests before working on temporary copies. A successful run ends with `Aggregate checks passed.` followed by a note on intervals.

## Find the evidence

| Question | Records | Interpretation |
| --- | --- | --- |
| How do the decoders compare on WildScenes? | [Scores by run](verification/analyses/ws_contrasts/data/runs.csv) · [Within-seed contrasts](verification/analyses/ws_contrasts/results/contrasts.csv) | Best17 selects an epoch on 17 classes. Sel15 scores that same checkpoint on 15 classes. Tail15 averages the last ten observed epochs. |
| Does the comparison depend on the route? | [Omitted segments](verification/pooled/ws_omitted.csv) | The 35 omissions overlap and share the same models. |
| How do A0, A1, A2 and Self compare on NYU Depth V2? | [Fixed795](verification/pooled/fixed795_contrasts.csv) · [Fixed635](verification/pooled/endpoints.csv) · [BestDev635](verification/pooled/bestdev_contrasts.csv) | Fixed795 uses the test split. Fixed635 measures a fixed endpoint on held-out images. BestDev635 selects on development data. |
| Does the source comparison change with the intervention? | [Deletion](verification/pooled/frozen_deletion.csv) · [Matching](verification/pooled/cross_rule.csv) · [Substitution](verification/pooled/substitution_scale.csv) | These are aggregate responses at fixed weights, with the independently trained Self comparison labeled separately. |
| What was measured on the timing runs? | [Latency](verification/analyses/timing/results/latency_summary.csv) · [Operators](verification/analyses/timing/results/operator_summary.csv) | The scripts summarize saved measurements. They do not benchmark the reader's machine. |

**Protocol limits.** The WildScenes study used a custom split of 7,461 training and 1,845 development frames. These partitions overlap the official test list by 1,520 and 613 frames, respectively. The reported scores apply to the custom split only. We trained separate models for NYU Depth V2. Original and repeated fits with the same seeds remain distinct. The 900 development evaluations represent 18 fits with two shared seeds.

The files support numerical verification of selected comparisons. The release excludes the training pipeline, weights, raw images, depth and label maps, predictions, split lists and image- or scene-level records. Redistribution rights for the underlying material and linked records have not been established for this release. The released aggregates cannot reproduce training runs, individual examples or scene-bootstrap intervals.

See the [data guide](verification/README.md), [file inventory with SHA-256 checksums](verification/inventory.csv) and [terms of use](verification/LICENSES.md). The original Python code is under MIT. CC BY 4.0 covers the authors' original aggregate statistics and documentation where they hold the relevant rights. Third-party materials retain their own terms.

## Citation

Mu, Y., Guan, X., Wang, Z., Wang, S. (2026). *PaRC-Up experimental results and verification code*, version 1.0.0. [GitHub](https://github.com/mymsir/PaRC-Up-Results). Include the commit identifier of the version used. See [CITATION.cff](CITATION.cff).
