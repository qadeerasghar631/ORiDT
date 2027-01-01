# ORiDT

**An Ordinal Detection Transformer for Tomato Ripeness and Maturity Estimation in Greenhouse Environments**

ORiDT is a tomato detector built around EfficientNetV2-S, a Transformer encoder and an object-query decoder. It predicts a bounding box, object confidence, tomato type and ordered ripeness stage for each query. The encoder works on the 20 x 20 feature map; the decoder also uses the finer 80 x 80 and 40 x 40 maps.

This repository contains a reference implementation written from the manuscript's architecture, equations and experimental settings. It does not contain the original experiment checkpoint, exact split identifiers, prediction records or training logs. Those records are needed to verify the manuscript's reported numerical results. The scripts below produce their own outputs from the supplied data and weights.

## Files

| File | Purpose |
| --- | --- |
| `config.json` | Model and experiment settings |
| `data.py` | COCO conversion, image splitting and augmentation |
| `model.py` | EfficientNetV2-S, encoder, decoder and detection head |
| `loss.py` | Hungarian assignment and multi-task loss |
| `train.py` | Training, validation and checkpoint selection |
| `evaluate.py` | AP, detection counts and matched-label statistics |
| `visualize.py` | Detection boxes, Grad-CAM and evaluation plots |
| `ablations.py` | Model variants and analytical attention counts |
| `profile_model.py` | Parameter counts and forward-pass profiling |
| `test_ordit.py` | Small software checks with synthetic fixtures |

## Environment

Python 3.11 is recommended. The manuscript specifies PyTorch 2.5.1 and CUDA 12.4 on a Tesla T4. For a CUDA 12.4 installation:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

For CPU use, install the corresponding CPU wheels instead. The other dependencies are listed in `requirements.txt`. The ImageNet backbone weights are downloaded by torchvision when requested.

## Data

Download the **mixed** Laboro Tomato dataset from its [original repository](https://github.com/laboroai/LaboroTomato). The dataset is licensed under CC BY-NC-SA 4.0; images are not bundled here.

Point the preparation script at the two source COCO annotation files and their image directories. The paths below are examples; adjust them to your extracted dataset layout. Each path after `--source` is relative to `--root`.

```bash
python data.py --root data/LaboroTomato \
  --source train/annotations.json train/images \
  --source test/annotations.json test/images \
  --output data/prepared
```

The source class names are mapped in this order:

| ID | Laboro label | Type | Stage |
|---|---|---|---|
| 0 | b_green | Normal | Green |
| 1 | b_half_ripened | Normal | Half-ripe |
| 2 | b_fully_ripened | Normal | Fully ripe |
| 3 | l_green | Cherry | Green |
| 4 | l_half_ripened | Cherry | Half-ripe |
| 5 | l_fully_ripened | Cherry | Fully ripe |

`data.py` creates a seeded 70:15:15 image split (562/121/121 for 804 images), normalized TXT labels, `splits.json` and a manifest with actual annotation counts. If the original experimental split is available, pass it using `--split-file path/to/splits.json` instead. Its keys must be `train`, `val` and `test`, with IDs in the form `source0/COCO_ID` or `source1/COCO_ID` in the source argument order. The random split is not a claim to reproduce the manuscript's exact annotation totals. File hashes detect exact duplicates across partitions, not near-duplicates or repeated views of the same plant. For grouped evaluation, supply a manifest grouped by plant or acquisition sequence.

Images are letterboxed to 640 x 640 and normalized with ImageNet channel statistics. Flips, scaling, mosaic, blur, Gaussian noise and brightness/contrast changes are limited to training; validation and testing use deterministic transforms.

## Run an experiment

The default configuration uses 100 queries, 256-dimensional embeddings, eight heads, three encoder and decoder layers, AdamW (learning rate and weight decay both 1e-4), batch size 4 and up to 100 epochs. Validation loss selects the checkpoint, with patience 12 and minimum improvement 1e-4.

```bash
python train.py --root data/LaboroTomato --output runs/ordit
```

The script saves the run configuration, split IDs, environment, validation-selected checkpoint, epoch history and held-out predictions. It measures training and validation loss each epoch and computes AP on deterministic, unaugmented training and validation images. `--skip-train-ap` reduces evaluation overhead. Choose a new output directory for each run. If memory is limited, reduce the batch size in a separate configuration and record the change.

## Evaluate and visualize

Use a checkpoint produced by the implementation, or compatible weights verified against it:

```bash
python evaluate.py --root data/LaboroTomato \
  --checkpoint runs/ordit/best.pt --output runs/evaluation
python visualize.py --run runs/ordit --output runs/figures
python visualize.py --checkpoint runs/ordit/best.pt \
  --image path/to/greenhouse.jpg --gradcam --output runs/example
```

The evaluator uses confidence-ordered, one-to-one matching. Precision, recall and F1 use the default confidence cutoff of 0.25 and class-aware IoU of 0.50. AP uses 101 recall points and all valid query predictions (no confidence prefilter), with the highest-scoring joint label per query and IoU thresholds 0.50 to 0.95. No NMS is used. This is a COCO-style bounding-box evaluator for ordinary instances, not the official COCOeval library or its crowd/area protocols. Absent reference classes are excluded from detection macro averages.

Label-assignment metrics use class-agnostic matches at the same confidence and IoU cutoff. The output records the number of unmatched predictions and reference objects separately. ROC curves use the six objectness-weighted scores of the retained geometric matches, so their interpretation is conditional on matching. The five stratified subsets describe one evaluation's label assignments, not independently trained folds.

Grad-CAM uses the final retained spatial feature stage (`backbone.6`) and differentiates the selected query's objectness-weighted class score. It saves the query ID, class, score and layer. Pass `--query` to select an individual retained detection; the default is the highest-scoring query.

## Ablations and profiling

```bash
python ablations.py
python train.py --root data/LaboroTomato \
  --config runs/ablations/A5.json --output runs/A5
python profile_model.py --checkpoint runs/ordit/best.pt --device cuda
```

The ablation script writes A1-A11 and a nominal-stage control to separate configuration files. The latter replaces cumulative ripeness supervision with a three-class categorical stage loss instead of leaving the stage head unsupervised. Run each variant with the same split and evaluation settings to compare performance. The full model has 24.24 million analytical attention-score entries per image. This is not a FLOP or latency measurement.

The profiler reports the actual parameter count, parameter storage and synchronized FP32 model-forward timings for the selected device. It also reports FLOPs estimated for supported PyTorch operators only, not a guaranteed complete GFLOP count. Without `--checkpoint`, profiling uses a randomly initialized architecture and is useful for software/complexity checks, not detection quality.

## Implementation details

The paper does not specify every implementation choice. This version uses sinusoidal 2D positions, a three-layer bounding-box MLP, the last EfficientNetV2-S MBConv stage (256 channels), a Hungarian assignment solver, centered scaling, gray padding, five-pixel motion blur and Gaussian noise with standard deviation 5 pixel values. These choices are recorded here so a run can be interpreted accurately. All scripts use normalized center boxes internally and return predictions to source-image coordinates before evaluation.

## Checks

```bash
python -m pytest -q
```

The tests check the attention count, box transformation, split/annotation handling, model output and matching/loss behavior. They use small synthetic fixtures and do not measure benchmark performance.

## Reference

Muhammad Qadeer Asghar, Muhammad Rizwan Rashid Rana, Mujahid Aziz, Azhar Imran, Hossein Fotouhi and Ahmad Alshammari, *ORiDT: An Ordinal Detection Transformer for Tomato Ripeness and Maturity Estimation in Greenhouse Environments*, manuscript.

Data: Laboro.AI, [Laboro Tomato](https://github.com/laboroai/LaboroTomato). Dataset terms apply separately. A software license can be selected by the project owners before public redistribution.
