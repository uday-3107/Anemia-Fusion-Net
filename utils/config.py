# AnemiaFusionNet Configuration
import torch

# Paths
BASE_IMAGE_PATH = "data/images/India"
CLINICAL_DATA_PATH = "data/clinical/India.xlsx"
GEO_DATA_PATH = "data/geo/geo_risk_nfhs5.csv"

# Image settings
IMG_SIZE = 224
IMG_TYPE = "palpebral"  # which conjunctiva image we use

# Model architecture
EMBED_DIM = 256         # all modalities projected to this
NUM_HEADS = 4           # transformer attention heads
NUM_LAYERS = 2          # transformer encoder layers
DROPOUT = 0.3           # high dropout — small dataset

# Training
BATCH_SIZE = 16         # small — only 95 samples
LEARNING_RATE = 1e-4
EPOCHS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Reproducibility
SEED = 42