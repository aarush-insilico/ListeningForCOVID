<div align="center">

# ListeningForCOVID

### Listening for COVID: a reference pipeline for noninvasive screening from cough and breath sounds

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![librosa](https://img.shields.io/badge/audio-librosa-orange)](https://librosa.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/DL-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![IEEE Pulse](https://img.shields.io/badge/IEEE%20Pulse-10.1109%2FMPULS.2025.3618438-00629B)](https://doi.org/10.1109/MPULS.2025.3618438)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/aarush-insilico/ListeningForCOVID/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

8 time-frequency images &nbsp;|&nbsp; 6 hand-crafted feature domains + deep features &nbsp;|&nbsp; 6 classical classifiers + a mel-spectrogram CNN

<img src="assets/framework.jpg" width="55%" alt="Framework from the article"/>

</div>

---

## What this is

Companion code for the IEEE Pulse article *Listening for COVID: Noninvasive Detection From Cough and Breath Sounds* (Mallick, Aggarwal, Ng and Arora, Nov/Dec 2025). The article is a perspective piece: it lays out how symptom cues, signal-domain features and image-like representations of respiratory sound feed AI classifiers (Fig. 3 above), and why that route is cheaper and easier to deploy than CT, X-ray or RT-PCR.

This repository turns that framework into runnable code. It is a reference implementation written after the article, so it contains no results from the article, and nothing here has been validated clinically.

## Why sound

A cough has three phases: an inhalation, a pressurised closure of the vocal cords and an explosive release. Airway inflammation changes turbulence, tissue vibration and fluid movement, and those changes show up in the sound. Recording a cough needs a phone, not a radiology suite, a reagent supply chain or a specialist on site, which is the whole argument for this approach in low-resource settings and telemedicine.

<div align="center">
<img src="assets/covid_lungs.jpg" width="55%" alt="Pulmonary involvement in COVID-19"/>
</div>

## The eight representations (Fig. 4)

<div align="center">
<img src="assets/tf_representations.jpg" width="90%" alt="Time-frequency representations from the article"/>
</div>

| Representation | Implementation in `coughprint/representations.py` |
|---|---|
| Mel spectrogram | 128 mel bands, 1024-point FFT, hop 256, dB |
| Chromagram | 12 pitch classes from the STFT |
| Cepstral analysis | real cepstrum IFFT(log\|FFT\|) plus 20 MFCCs |
| Gammatonegram | 64 ERB-spaced 4th-order gammatone filters, frame energy in dB |
| Power spectrogram | \|STFT\|^2 in dB |
| STFT | Hann window 1024 / hop 256, magnitude in dB |
| Scalogram | Morlet continuous wavelet transform, 96 log-spaced scales |
| Spectrogram | scipy linear-frequency spectrogram, 512-sample Hann |

`scripts/plot_representations.py` draws all eight for any recording, plus a ninth panel with detected cough events boxed, as in Fig. 4(i). It also prints a quality report (clipping, broadband-noise frames, noise floor, number of events). This is its output on a synthetic test signal:

<div align="center">
<img src="assets/demo_representations.png" width="90%" alt="Output of plot_representations.py on a synthetic cough"/>
</div>

## Feature domains (Fig. 3, step 2)

| Domain | Features | Note from the article |
|---|---|---|
| Time | RMS, zero-crossing rate, duration, skew, kurtosis, crest factor | says little about why a signal behaves as it does |
| Frequency | centroid, bandwidth, roll-off, flatness, contrast, F0 | weak on fast-changing signals |
| Cepstral | 20 MFCCs, their deltas | sensitive to non-stationarity |
| Image-based | GLCM texture and intensity statistics of the mel image | joint time and frequency in one view |
| Sparsity | Hoyer sparsity, Gini index, near-zero fraction | overfitting and memory issues with sparse inputs |
| Wavelet | 5-level db4 DWT: energy ratio, std, entropy per band | shift sensitivity, weak directionality, no phase |
| Deep | 128-d embedding from `MelCNN` | learned from the spectrogram |

## Classifiers

The traditional ML models the article lists (logistic regression, KNN, SVM, random forest, XGBoost, AdaBoost) run in one pipeline: median imputation, z-normalisation, SMOTE on the training folds only, then the classifier. When a participant ID is given, cross-validation is grouped so that no person appears in both train and test. That leak is the most common way cough-COVID results get inflated. The deep route is a four-block CNN on mel-spectrograms with SpecAugment-style masking and a participant-disjoint split.

## Quick start

```bash
git clone https://github.com/aarush-insilico/ListeningForCOVID.git
cd ListeningForCOVID
pip install -r requirements.txt
```

Make a manifest CSV with `path,label,group` (group = participant ID), then:

```bash
python scripts/plot_representations.py some_cough.wav --out panels.png
python scripts/extract_features.py --manifest manifest.csv --out features.csv --segment
python scripts/train_ml.py --features features.csv --by-domain      # per-domain ablation too
python scripts/train_cnn.py --manifest manifest.csv --epochs 40
```

`train_ml.py` writes `cv_results.csv`, an out-of-fold ROC plot for all six models and a t-SNE of the feature space. No recordings? `python tests/test_pipeline.py` makes synthetic coughs and runs every script in about 40 seconds on a CPU.

## Public datasets

| Dataset | What it holds | Where |
|---|---|---|
| COUGHVID (EPFL) | crowdsourced cough recordings, labels in `metadata_compiled.csv`, part expert-annotated | [Zenodo](https://zenodo.org/records/7024894) |
| Coswara (IISc Bangalore) | nine sound types per participant: breathing, cough, vowels, counting | [GitHub](https://github.com/iiscleap/Coswara-Data) |
| COVID-19 Sounds (Cambridge) | app-collected breath, cough and voice | available under a data-sharing agreement |

Check each dataset's licence and label definitions before training. Self-reported COVID status and different recording devices are the two biggest sources of noise in all of them.

## Where this should go next (Fig. 5)

<div align="center">
<img src="assets/future_directions.jpg" width="42%" alt="Future directions"/>
</div>

The article argues for models tuned to specific populations, integration with telemedicine platforms and wearables for continuous monitoring, and combining sound with other biomarkers such as cytokines.

## Repository layout

```
ListeningForCOVID/
├── coughprint/
│   ├── audio.py            loading, energy-based cough segmentation, quality report
│   ├── representations.py  the eight Fig. 4 images
│   ├── features.py         six hand-crafted feature domains
│   └── models.py           six classifiers with SMOTE pipeline, MelCNN
├── scripts/                plot, extract, train_ml, train_cnn
├── tests/test_pipeline.py  synthetic end-to-end test (CI)
└── assets/                 article figures and demo output
```

## Authors

Devanshi Mallick, Aarush Aggarwal and Vinay Arora (Thapar Institute of Engineering & Technology, Patiala), and Eddie Yin-Kwee Ng (Nanyang Technological University, Singapore).

## Citation

```bibtex
@article{mallick2025listening,
  author  = {Mallick, Devanshi and Aggarwal, Aarush and Ng, Eddie Yin-Kwee and Arora, Vinay},
  title   = {Listening for {COVID}: Noninvasive Detection From Cough and Breath Sounds},
  journal = {IEEE Pulse},
  year    = {2025},
  doi     = {10.1109/MPULS.2025.3618438}
}
```

## License

Code under MIT, see [LICENSE](LICENSE). Figures 1, 3, 4 and 5 are from the article: © 2025 IEEE. Reprinted from IEEE Pulse, doi:10.1109/MPULS.2025.3618438. This software is a research tool and is not a medical device.
