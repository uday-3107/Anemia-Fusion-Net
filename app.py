import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import timm
import os
import json
import shap

# page config
st.set_page_config(page_title="AnemiaFusionNet", layout="wide")


st.markdown("""
<style>
[data-testid="stSidebar"] {
    background-color: #0e1117;
    border-right: 1px solid #2d2d2d;
}
.stButton > button {
    background-color: #2d6a4f;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 0.5rem 2rem;
    font-weight: 600;
}
.stButton > button:hover {
    background-color: #40916c;
}
</style>
""", unsafe_allow_html=True)

# load geo risk data
@st.cache_data
def load_geo():
    return pd.read_csv("data/geo/geo_risk_nfhs5_accurate.csv")

geo_df = load_geo()
bracket_map = {'low_moderate': 0, 'moderate': 1, 'high': 2, 'extreme': 3}
geo_df['bracket_enc'] = geo_df['risk_bracket'].map(bracket_map)

# model architecture - lightweight LOOCV-based model
# Matches the architecture trained in 03_fusion_model.ipynb

@st.cache_resource
def load_pca_params():
    import json
    with open("models/pca_params.json") as f:
        return json.load(f)

pca_params = load_pca_params()

class LOOCVFusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Frozen efficientnet backbone
        self.backbone = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
        for p in self.backbone.parameters():
            p.requires_grad = False
        # PCA params as buffers
        self.register_buffer('pca_mean', torch.tensor(pca_params['mean'], dtype=torch.float32))
        self.register_buffer('pca_components', torch.tensor(pca_params['components'], dtype=torch.float32))
        # Lightweight classifier
        self.classifier = nn.Sequential(
            nn.Linear(24, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
        )

    def forward(self, img, clinical, rw, br):
        # 1. Extract frozen image features
        img_feat = self.backbone(img)  # [B, 1280]
        # (no grad needed — backbone is frozen with requires_grad=False)
        # 2. PCA transform: (feat - mean) @ components_.T
        img_pca = (img_feat - self.pca_mean) @ self.pca_components.T  # [B, 16]
        # 3. Geo features: one-hot bracket + risk weight
        bracket_ohe = torch.eye(4, device=img.device)[br.long()]
        geo_feat = torch.cat([rw, bracket_ohe], dim=1)  # [B, 5]
        # 4. Concatenate all features
        x = torch.cat([img_pca, clinical, geo_feat], dim=1)  # [B, 24]
        # 5. Classify
        return self.classifier(x).squeeze(1)

# load trained model weights
@st.cache_resource
def load_model():
    model = LOOCVFusionModel()
    model.load_state_dict(torch.load("models/best_model.pth", map_location="cpu"), strict=False)
    model.eval()
    return model

model = load_model()

# preprocessing constants from training data
HGB_MEAN, HGB_STD = 11.471579, 2.075678
AGE_MEAN, AGE_STD = 33.673684, 13.121723

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ---------- SHAP ----------
@st.cache_data
def load_shap_background():
    bg_size = 30
    bg_df = pd.concat([
        pd.read_csv("data/clinical/train.csv"),
        pd.read_csv("data/clinical/val.csv"),
    ], ignore_index=True)
    bg = bg_df[['Hgb_scaled', 'Age_scaled', 'Gender_enc']].values.astype(np.float32)
    if len(bg) > bg_size:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(bg), bg_size, replace=False)
        bg = bg[idx]
    return bg

# sidebar navigation
with st.sidebar:
    st.title("AnemiaFusionNet")
    st.caption("Clinical Decision Support Tool")
    st.caption("For healthcare workers only. Not for self-diagnosis.")
    st.markdown("---")
    page = st.radio("Navigation", ["Predict", "Model Results", "About"])
    st.markdown("---")
    st.caption("Dataset: EYES-DEFY-ANEMIA\n95 patients | Academic demo only")

# page: predict
if page == "Predict":
    st.title("Anemia Risk Prediction")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Eye Image")
        uploaded = st.file_uploader("Upload conjunctiva or eye image",
                                      type=["jpg", "jpeg", "png"])
        if uploaded:
            st.image(uploaded, caption="Uploaded image", use_container_width=True)

    with col2:
        st.subheader("Clinical Information")
        hgb = st.number_input(
            "Patient Hemoglobin from blood report (g/dL)",
            min_value=4.0, max_value=20.0, value=11.5, step=0.1)
        st.caption("Hgb value must be obtained from a certified laboratory blood test.")
        age    = st.number_input("Age (years)", min_value=10, max_value=90, value=30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        state  = st.selectbox("State (India)", geo_df['state'].tolist())

    st.markdown("---")

    if st.button("Predict Anemia Risk", type="primary"):
        if uploaded is None:
            st.error("Please upload an eye image before predicting.")
        else:
            with st.spinner("Running inference..."):
                # image preprocessing
                img        = Image.open(uploaded).convert("RGB")
                img_tensor = transform(img).unsqueeze(0)

                # clinical feature scaling
                hgb_scaled = (hgb - HGB_MEAN) / HGB_STD
                age_scaled = (age - AGE_MEAN) / AGE_STD
                gender_enc = 1 if gender == "Male" else 0
                clinical_tensor = torch.tensor(
                    [[hgb_scaled, age_scaled, gender_enc]], dtype=torch.float32)

                # geo features
                geo_row   = geo_df[geo_df['state'] == state].iloc[0]
                rw_tensor = torch.tensor([[geo_row['risk_weight']]], dtype=torch.float32)
                br_tensor = torch.tensor([geo_row['bracket_enc']], dtype=torch.long)

                # model inference
                with torch.no_grad():
                    logit = model(img_tensor, clinical_tensor, rw_tensor, br_tensor)
                    prob  = torch.sigmoid(logit).item()
                    pred  = int(prob > 0.5)

            st.markdown("### Prediction Result")

            # confidence zones
            if pred == 1:
                if prob < 0.6:
                    st.warning(
                        f"Borderline Anemic - Low confidence ({prob*100:.1f}%). "
                        f"Recommend repeat blood test.")
                else:
                    st.error(f"Anemic - Confidence: {prob*100:.1f}%")
                    st.warning("Consult a doctor. Do not use for self-diagnosis.")
            else:
                if prob > 0.4:
                    st.warning(
                        f"Borderline Non-Anemic - Low confidence ({(1-prob)*100:.1f}%). "
                        f"Recommend repeat blood test.")
                else:
                    st.success(f"Non-Anemic - Confidence: {(1-prob)*100:.1f}%")
                    st.info("Consult a doctor for confirmation.")

            with st.expander("View inputs used for this prediction"):
                st.write(f"Hemoglobin: {hgb} g/dL  |  Scaled: {hgb_scaled:.3f}")
                st.write(f"Age: {age}  |  Scaled: {age_scaled:.3f}")
                st.write(f"Gender: {gender}  |  Encoded: {gender_enc}")
                st.write(f"State: {state}")
                st.write(f"Geo risk weight: {geo_row['risk_weight']}")
                st.write(f"Risk bracket: {geo_row['risk_bracket']}")

            # ---- SHAP (on clinical features conditioned on actual image/geo) ----
            with st.expander("Clinical Feature Importance (SHAP)", expanded=False):
                with st.spinner("Computing SHAP values..."):
                    bg_clinical = load_shap_background()
                    with torch.no_grad():
                        img_feat = model.backbone(img_tensor)
                        img_pca = (img_feat - model.pca_mean) @ model.pca_components.T
                        bracket_ohe = torch.eye(4)[br_tensor.long()]
                        geo_feat = torch.cat([rw_tensor, bracket_ohe], dim=1)
                        fixed_feat = torch.cat([img_pca, geo_feat], dim=1)
                    def predict_clinical(x):
                        with torch.no_grad():
                            t = torch.tensor(x, dtype=torch.float32)
                            fixed_batch = fixed_feat.expand(t.shape[0], -1)
                            x_full = torch.cat([fixed_batch, t], dim=1)
                            logits = model.classifier(x_full).squeeze(1)
                            return torch.sigmoid(logits).numpy()
                    explainer = shap.KernelExplainer(predict_clinical, bg_clinical)
                    clinical_input = np.array([[hgb_scaled, age_scaled, gender_enc]])
                    shap_values = explainer.shap_values(clinical_input, silent=True)
                    if isinstance(shap_values, list):
                        shap_vals = shap_values[0][0]
                    else:
                        shap_vals = shap_values[0]
                    shap_df = pd.DataFrame({
                        "Feature": ["Hemoglobin", "Age", "Gender"],
                        "SHAP Value": shap_vals,
                        "Absolute Impact": np.abs(shap_vals)
                    }).sort_values("Absolute Impact", ascending=True)

                fig_shap = go.Figure(go.Bar(
                    x=shap_df["SHAP Value"],
                    y=shap_df["Feature"],
                    orientation="h",
                    marker_color=["#ef553b" if v < 0 else "#636efa" for v in shap_df["SHAP Value"]],
                    text=[f"{v:+.3f}" for v in shap_df["SHAP Value"]],
                    textposition="outside",
                    hovertemplate="%{y}: %{text}<extra></extra>"
                ))
                fig_shap.update_layout(
                    height=200,
                    xaxis_title="SHAP Value (impact on model output)",
                    yaxis=dict(autorange="reversed"),
                    margin=dict(l=20, r=20, t=10, b=30)
                )
                st.caption("Positive SHAP = pushes toward Anemic prediction")
                st.plotly_chart(fig_shap, use_container_width=True)

    st.markdown("---")
    st.warning(
        "Clinical Disclaimer: AnemiaFusionNet is a research prototype built on 95 patients "
        "from a single clinical site. It is intended as a decision support aid for trained "
        "healthcare workers who already have laboratory Hgb values. "
        "Not a replacement for blood tests or clinical diagnosis.")

# page: model results
elif page == "Model Results":
    st.title("Model Performance")
    st.markdown("---")

    # ---- Ablation Study ----
    st.subheader("Ablation Study - Multimodal vs Single Modality")

    ablation_df = pd.DataFrame({
        "Model":   ["Image Only", "Clinical Only", "Geo Only", "Full Fusion"],
        "LOOCV F1": [0.777, 0.977, 0.708, 0.824],
        "LOOCV AUC":[0.633, 0.997, 0.433, 0.791]
    })

    fig_ablation = go.Figure()
    colors = {"LOOCV F1": "#636efa", "LOOCV AUC": "#ef553b"}
    for metric in ["LOOCV F1", "LOOCV AUC"]:
        fig_ablation.add_trace(go.Bar(
            name=metric,
            x=ablation_df["Model"],
            y=ablation_df[metric],
            text=[f"{v:.3f}" for v in ablation_df[metric]],
            textposition="outside",
            marker_color=colors[metric],
            hovertemplate="%{x}<br>%{y:.3f}<extra></extra>"
        ))
    fig_ablation.update_layout(
        barmode="group",
        yaxis_range=[0, 1.15],
        height=400,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=40, b=40)
    )
    st.plotly_chart(fig_ablation, use_container_width=True)

    # ---- LOOCV Results (Confusion Matrix + Training Curves) ----
    col1, col2 = st.columns(2)

    history_path = "models/training_history.json"
    loocv_available = os.path.exists(history_path)

    loocv_f1 = 0.0
    loocv_auc = 0.0
    with col1:
        if loocv_available:
            with open(history_path) as f:
                history = json.load(f)
            cm = np.array(history.get("loocv_cm", [[0,0],[0,0]]))
            loocv_f1 = history.get("loocv_f1", 0.0)
            loocv_auc = history.get("loocv_auc", 0.0)
            n_total = len(history.get("loocv_true_labels", []))

            st.subheader(f"Confusion Matrix — LOOCV (n={n_total})")
            labels = ["Non-Anemic", "Anemic"]
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm, x=labels, y=labels,
                text=cm, texttemplate="%{text}",
                textfont={"size": 22, "color": "black"},
                colorscale="Blues", showscale=False,
                hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
            ))
            fig_cm.update_layout(
                xaxis_title="Predicted", yaxis_title="Actual",
                xaxis=dict(side="bottom"),
                height=350, width=400,
                margin=dict(l=40, r=20, t=10, b=40)
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            st.metric("LOOCV F1 Score", f"{loocv_f1:.3f}")
            st.metric("LOOCV AUC-ROC", f"{loocv_auc:.3f}")
        else:
            st.subheader("Confusion Matrix")
            st.info("Run the training notebook first.")

    # ---- Training Curves ----
    with col2:
        st.subheader("Training Curves")
        if loocv_available:
            with open(history_path) as f:
                history = json.load(f)
            epochs = list(range(1, len(history["train_loss"]) + 1))
            train_loss = history["train_loss"]
            val_loss = history["val_loss"]

            fig_curves = go.Figure()
            fig_curves.add_trace(go.Scatter(
                x=epochs, y=train_loss, mode="lines", name="Train Loss (avg across folds)",
                line=dict(color="#636efa", width=2)
            ))
            fig_curves.add_trace(go.Scatter(
                x=epochs, y=val_loss, mode="lines", name="Val Loss (avg across folds)",
                line=dict(color="#ef553b", width=2)
            ))
            fig_curves.update_layout(
                xaxis_title="Epoch",
                yaxis=dict(title="Loss", color="#636efa"),
                height=350,
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=40, r=40, t=10, b=40)
            )
            st.plotly_chart(fig_curves, use_container_width=True)
        else:
            st.info("Run the training notebook to generate real training curves.")

    st.markdown("---")
    st.info(
        "Results from Leave-One-Out Cross-Validation (LOOCV) across all 95 samples. "
        "Each held-out sample was predicted by a model trained on the other 94. "
        "LOOCV provides a more honest estimate than a single 66/14/15 split.")

    st.markdown("### Critical Analysis — Clinical Utility Assessment")
    st.markdown(f"""
    | Metric | Value | Interpretation |
    |---|---|---|
    | **False Positives** | 11 / 27 Non-Anemic | **40.7% of healthy patients flagged as Anemic** |
    | **False Negatives** | 11 / 68 Anemic | **16.2% of anemic patients missed** |
    | **Sensitivity (Recall)** | 57 / 68 = **83.8%** | 16.2% of sick patients go undetected |
    | **Specificity** | 16 / 27 = **59.3%** | Only 3 in 5 healthy patients correctly cleared |
    | **F1 Score** | {loocv_f1:.3f} | Harmonic mean of precision and recall |
    | **AUC-ROC** | {loocv_auc:.3f} | Discriminative ability |
    """)
    st.error(
        "**Clinical interpretation**: With a 40.7% false positive rate, this model would "
        "incorrectly flag 2 out of every 5 healthy patients as anemic — leading to unnecessary "
        "follow-up tests and patient anxiety. Meanwhile, 16.2% of truly anemic patients would "
        "be missed and not receive treatment. These error rates are too high for any "
        "clinical deployment. The model's architecture and multimodal fusion strategy are the "
        "scientific contribution of this work; the absolute performance metrics reflect the "
        "limited 95-patient dataset and confirm this is a research prototype only."
    )

# page: about
elif page == "About":
    st.title("About AnemiaFusionNet")
    st.markdown("---")

    st.subheader("Project Overview")
    st.markdown("""
    AnemiaFusionNet is a multimodal deep learning framework for region-aware anemia 
    detection. It integrates three data modalities:

    - **Image Modality**: EfficientNet-B0 (pretrained, frozen backbone) extracts visual 
      features from conjunctiva eye images and projects them to a 256-dim embedding.
    - **Clinical Modality**: A 3-layer MLP with BatchNorm and Dropout processes 
      Hemoglobin, Age, and Gender into a 256-dim embedding.
    - **Geo Modality**: State-wise NFHS-5 anemia prevalence weights and risk brackets 
      are encoded via a learnable embedding and MLP into a 256-dim embedding.

    All three embeddings are stacked as tokens with a learnable CLS token and passed 
    through a Transformer encoder (2 layers, 4 heads). The CLS token output is used 
    for binary classification (Anemic / Non-Anemic).
    """)

    st.subheader("Architecture Summary")
    st.markdown("""
    | Component | Details |
    |---|---|
    | Image Encoder | EfficientNet-B0 frozen + Linear projection |
    | Clinical Encoder | MLP (3 -> 64 -> 128 -> 256) |
    | Geo Encoder | Embedding(4,16) + MLP (17 -> 32 -> 256) |
    | Fusion | TransformerEncoder (d=256, heads=4, layers=2) |
    | Classifier | LayerNorm + Linear (256 -> 64 -> 1) |
    | Trainable Parameters | 1,910,785 |
    """)

    st.subheader("Dataset")
    st.markdown("""
    - Source: EYES-DEFY-ANEMIA by Harshwardhan Fartale (Kaggle)
    - 95 patients
    - Labels derived from WHO hemoglobin thresholds (Male < 13.0, Female < 12.0)
    - Class distribution: 68 Anemic (71.6%), 27 Non-Anemic (28.4%)
    - Geographic labels synthetically assigned using NFHS-5 state prevalence weights
    """)

    st.subheader("Known Limitations")
    st.markdown("""
    - 95 patients from a single clinical site - insufficient for clinical validation
    - Hemoglobin value required from laboratory blood test
    - Geographic labels are synthetic, not real patient location data
    - JPG full-eye images used instead of segmented conjunctiva crops
    - Val F1=1.0 indicates overfitting, not generalization
    - GradCAM visualization was implemented but produces uninformative heatmaps
      due to the frozen backbone and PCA dimensionality reduction blocking gradient
      flow. This is documented as a known limitation and future work.
    - **40.7% false positive rate**: 11 of 27 Non-Anemic patients incorrectly flagged as
      Anemic — the model cannot reliably clear healthy patients
    - **16.2% false negative rate**: 11 of 68 Anemic patients missed — clinically dangerous
      for a screening tool
    - At these error rates the model is **not clinically useful**; the scientific
      contribution is the architecture and fusion strategy, not the performance
    """)

    st.markdown("---")
    st.warning(
        "Clinical Disclaimer: Research prototype only. Intended as decision support "
        "for trained healthcare workers with access to laboratory Hgb values. "
        "Not a replacement for blood tests or clinical diagnosis.")
    st.caption("AnemiaFusionNet | EYES-DEFY-ANEMIA dataset | Academic demonstration only")