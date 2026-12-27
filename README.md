# QDRNet

QDRNet grades fundus photographs into five diabetic retinopathy classes. The model in [model/classifier.py](model/classifier.py) combines EfficientNet-B0 with five UniverSeg probability maps (MA, HE, hard exudates, soft exudates and vessels), lesion injection, CBAM fusion and a four-dimensional interaction layer. The supervised segmentation and multi-stage fusion experiments are in [ablations](ablations/).

## Train and evaluate with Python

From the repository root, set up an environment with PyTorch and the project dependencies.

```bash
python -m pip install -r requirements.txt
```

Use the public APTOS split with 2,930 training, 366 validation and 366 test images. Place the split CSVs and image directories under `data/raw/`, together with the IDRiD and DRIVE support sets. If the APTOS download names the training CSV `train_1.csv`, link or rename it to `train.csv`. Each image directory below should directly contain the images.

```text
data/raw/
  APTOS/
    train.csv   valid.csv   test.csv
    train_images/   val_images/   test_images/
  IDRID/
    1. Original Images/{a. Training Set,b. Testing Set}/
    2. All Segmentation Groundtruths/{a. Training Set,b. Testing Set}/
  DRIVE/training/{images,1st_manual}/
  MESSIDOR/{messidor_data.csv,images/}     # external evaluation only
```

Download [APTOS 2019](https://www.kaggle.com/datasets/mariaherrerot/aptos2019), [IDRiD](https://www.kaggle.com/datasets/aaryapatel98/indian-diabetic-retinopathy-image-dataset), [DRIVE](https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction) and [Messidor-2](https://www.kaggle.com/datasets/mariaherrerot/messidor2preprocess).

```bash
python precompute_masks.py
python train.py
python evaluate.py
```

Generate the maps once in `data/universeg_cache/`. The revision corrects how the red IDRiD support annotations are decoded. Regenerate maps from the original submission for use with this version. The first run downloads the pretrained UniverSeg and EfficientNet weights.

Training defaults to Hadamard mixing. Use `python train.py --mode vqc` for the simulated circuit, `python train.py --ablation` for the linear interaction, or `--resume` with the same mode to continue a run. Training writes to `checkpoints/`. Evaluation loads the best validation-F1 checkpoint and writes figures and predictions to `outputs/`. To evaluate on Messidor-2, run `python messidor_precompute_masks.py` and then `python messidor_inference.py`.

## Reproduce the paper experiments on Kaggle

The model, training and evaluation code lives in this repository. The experiments live in three notebooks that clone it, so nothing has to be uploaded by hand.

1. In Kaggle, import one notebook from [ablations/notebooks](ablations/notebooks/).
2. Enable internet and a GPU, and attach the inputs listed below.
3. Select **Run All**.

The clone cell uses `main` and prints the commit it checked out. Set `REPO_REF` to a tag or commit to pin an exact version.

| Notebook | Inputs | Recorded APTOS test accuracy |
|---|---|---|
| [01 · UniverSeg and grading ablations](ablations/notebooks/01_universeg.ipynb) | APTOS, IDRiD, DRIVE, Messidor-2. Use two T4s. | Hadamard 81.60 ± 0.79%, trained without maps 83.42 ± 0.32% |
| [02 · Supervised maps, three seeds](ablations/notebooks/02_supervised_three_seeds.ipynb) | APTOS and IDRiD. DRIVE test annotations are optional. | 82.51 ± 1.25% |
| [03 · Multi-stage lesion attention](ablations/notebooks/03_multistage.ipynb) | APTOS, IDRiD and the full output of notebook 02 | Seed 0: Hadamard 80.87%, linear 79.78% |

Notebook 01 saves `qdrnet_masks_v2.zip` and `qdrnet_results.zip` to `/kaggle/working/`. To resume across sessions, attach a previous output containing both. Completed seeds are skipped.

Notebook 02 writes the supervised map cache that notebook 03 reads, so attach its full output. Notebooks 02 and 03 accept `MODE = "smoke"` for a short GPU check, although notebook 03 still needs the complete cache.

The [result tables](ablations/results/) hold the recorded measurements. Spreads are sample standard deviations across seeds, and single runs show zero.

## Other scripts

`experiment.py` runs a single seeded configuration, for example `python experiment.py --name linear_full --interaction linear --seeds 0 1 2`. After `evaluate.py`, `python bootstrap_ci.py` prints per-class 95% intervals. `python visualize_seg_masks.py` plots UniverSeg predictions against IDRiD and DRIVE annotations.
