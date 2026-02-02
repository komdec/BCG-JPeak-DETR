# PillowBCG J-Peak Detection (UNet / DETR)

## Related Paper

This repository accompanies the following paper, which is currently **under review**:

**Set-Prediction-Based J-Peak Detection for Pillow-Based Ballistocardiography**

The implementation, experimental configuration, and reported results in this repository are aligned with those described in the paper.

This repository provides training and evaluation code for J-peak detection on pillow-based Ballistocardiography (BCG) signals. Two model variants are supported:

- `unet`: a segmentation-based baseline that predicts dense peak probability maps, followed by post-processing for peak localization.
- `detr`: a set-prediction-based model that directly detects discrete J-peak events without heuristic post-processing.

## Performance Comparison

<table>
  <thead>
    <tr>
      <th rowspan="2">Method</th>
      <th colspan="3">Detection</th>
      <th colspan="3">Error</th>
      <th colspan="2">Model Complexity</th>
    </tr>
    <tr>
      <th>F1</th>
      <th>P</th>
      <th>R</th>
      <th>MAE</th>
      <th>RRerr</th>
      <th>CardErr</th>
      <th>Params (M)</th>
      <th>FLOPs (G)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>UNet+TPS</td>
      <td>0.910</td>
      <td>0.920</td>
      <td>0.902</td>
      <td>2.06</td>
      <td>9.07</td>
      <td>1.01</td>
      <td>1.40 (0.44 BB)</td>
      <td>2.12 (0.99 BB)</td>
    </tr>
    <tr>
      <td>DETR (Ours)</td>
      <td>0.934</td>
      <td>0.928</td>
      <td>0.939</td>
      <td>2.08</td>
      <td>4.19</td>
      <td>0.50</td>
      <td>1.15 (0.44 BB)</td>
      <td>1.28 (0.99 BB)</td>
    </tr>
  </tbody>
</table>

## Dataset

We publicly disclose our dataset (ieee-dataport.org):

<a href="https://ieee-dataport.org/documents/pillow-based-ballistocardiography-and-ecg-dataset-manual-j-peak-annotations-sleep" title="ieee-dataport.org">A Pillow-Based Ballistocardiography and ECG Dataset with Manual J-Peak Annotations for Sleep Monitoring (2025)</a> 

If you need, please cite:
```bibtex
@data{77fw-b567-25,
doi = {10.21227/77fw-b567},
url = {https://dx.doi.org/10.21227/77fw-b567},
author = { shengwei guo},
publisher = {IEEE Dataport},
title = {A Pillow-Based Ballistocardiography and ECG Dataset with Manual J-Peak Annotations for Sleep Monitoring},
year = {2025} }
```

## Repository Structure

- `configs.py` : experiment configuration (e.g., dataset paths, sampling rate)
- `dataset.py` : dataset loading and preprocessing
- `model.py` : model definitions (`unet`, `detr`)
- `train.py` : training entry point
- `eval.py` : evaluation entry point
- `utils.py` : common utility functions
- `configs.example.py` : example configuration file for open-source usage

## Environment Setup

### Option A: conda (recommended)

```bash
conda env create -f environment.yml
conda activate <ENV_NAME>
```

### Option B: pypi
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
python -m pip install -r requirements.txt
```


## Configure dataset path

Edit configs.py-DataConfig.data_dir

## Training


```bash
python train.py --model-type unet
python train.py --model-type detr
```

## Evaluation

```bash
python eval.py --model-type unet
python eval.py --model-type detr
```
