# OVD_OpenVocab_CORAPlus

**PAI-SG Phase 11 `CORA+` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| CORA+ | `perception.detection` | supervised on base categories + the method's weak supervision | from_scratch detector with a frozen public CLIP, S budget | pass | 0.569 | 5 / 5 |

## Method

CORA trained additionally on pseudo boxes of novel categories. Common part of all OVD repositories trained in this phase: a small convolutional detector from scratch (stride 8) with a 512-D region embedding compared with text embeddings of the frozen public CLIP `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`. Class-agnostic proposals are simulated (jittered object boxes and random background boxes). Reference: the TRUE boxes with a random category; minimum = reference + 0.20.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Wu et al., CORA: Adapting CLIP for open-vocabulary detection with region prompting and anchor pre-matching, CVPR 2023 (CORA+ variant)

## Results

Data: synthetic images (192x192) with 2-6 coloured shapes, 8 colours x 6 shapes = 48 categories: 32 base categories with boxes, 16 novel colour-shape pairs that appear in the 4,000 training images without any label; 500 fixed test images.

Value: AP50 of the 16 novel categories.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `ov_coraplus` | 0.569 | 0.008 | 0.208 | 0.643 -> 0.019 | pass |
| 778 | `ov_coraplus_s778` | 0.691 | 0.008 | 0.208 | 0.626 -> 0.018 | pass |
| 779 | `ov_coraplus_s779` | 0.604 | 0.008 | 0.208 | 0.587 -> 0.018 | pass |
| 780 | `ov_coraplus_s780` | 0.616 | 0.008 | 0.208 | 0.645 -> 0.020 | pass |
| 781 | `ov_coraplus_s781` | 0.617 | 0.008 | 0.208 | 0.610 -> 0.018 | pass |

All 5 finished seeds: mean 0.619, range 0.569 - 0.691 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 5100967 |
| bs | 32 |
| images | 4000 |
| ap50_base | 0.8347 |
| simple_reference | 0.0083 |
| steps_total | 53844 |
| train_min | 9.1 |
| peak_vram_gb | 1.82 |

</details>

Simple graphics with clean categories. This says nothing about OV-COCO or OV-LVIS. Novel objects are visible (unlabelled) in the training images, as in the usual OV-COCO protocol, and the simulated proposals cover them.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `ov_coraplus_model.pth` (20.5 MB), SHA-256 `2f3c9e6bedc898bd817fd2fe90e259d55302b810a75bd422f149abadd8d5c47c`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_ovd.py --model coraplus --name ov_coraplus
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
