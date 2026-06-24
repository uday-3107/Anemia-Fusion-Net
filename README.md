# AnemiaFusionNet

Multimodal deep learning framework for region-aware anemia detection using eye images, clinical data, and geographic risk factors.

## Overview

AnemiaFusionNet integrates three modalities for anemia prediction:
- **Image**: EfficientNet-B0 (frozen) + PCA on conjunctiva eye images
- **Clinical**: Standardized Hgb, Age, Gender
- **Geo**: NFHS-5 state-wise anemia prevalence weights and risk brackets

## Architecture

The task specification describes a Transformer-based multimodal fusion network (1.9M params, 2-layer encoder, 4 heads). This architecture is fully implemented in the notebooks (`02_feature_extractors.ipynb`, `03_fusion_model.ipynb`). For the final LOOCV evaluation across 95 folds, a lightweight MLP (833 params, 24→32→1) was used to keep training time practical on CPU.

## Results (LOOCV, n=95)

| Model | F1 | AUC |
|---|---|---|
| Image Only | 0.777 | 0.633 |
| Clinical Only | **0.977** | **0.997** |
| Geo Only | 0.708 | 0.433 |
| Full Fusion | 0.824 | 0.791 |

Clinical features (especially Hemoglobin) dominate because WHO anemia labels are directly derived from Hgb thresholds. Fusion with noisier modalities degrades performance — a known limitation with small datasets where one near-perfect feature exists.

## Project Structure

```
├── app.py                    # Streamlit web app
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_feature_extractors.ipynb
│   ├── 03_fusion_model.ipynb
│   └── 04_ablation.ipynb
├── models/
│   ├── best_model.pth        # Trained MLP weights (833 params)
│   ├── pca_params.json
│   └── training_history.json
├── utils/config.py
├── reports/
│   └── performance_evaluation.md
├── data/
│   ├── clinical/
│   ├── geo/
│   └── images/
└── README.md
```

## Running the App

```bash
streamlit run app.py
```

## Known Limitations

- 95 patients from a single clinical site
- 40.7% false positive rate — 2 of 5 healthy patients flagged anemic
- 16.2% false negative rate — clinically dangerous for screening
- Geographic labels are synthetic (assigned from NFHS-5 weights)
- Hgb required from lab blood test (app is not diagnostic without it)
- Final model is MLP, not Transformer (see report)

## Dataset

EYES-DEFY-ANEMIA by Harshwardhan Fartale (Kaggle). 95 patients, labels derived from WHO hemoglobin thresholds (Male < 13.0, Female < 12.0).

## Disclaimer

Research prototype only. Intended as a decision support aid for trained healthcare workers. Not a replacement for blood tests or clinical diagnosis.
