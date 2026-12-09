import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

st.set_page_config(
    page_title="Akhil's 7th Sense | ADAS Intelligence Suite",
    page_icon="🚘",
    layout="wide",
)

# Custom Dark Navy & Tiny Gold Polka Dot Theme
st.markdown(
    """
<style>
    /* Deep Navy Background with Tiny Gold Polka Dots */
    .stApp {
        background-color: #0A1128;
        background-image: 
            radial-gradient(rgba(212, 175, 55, 0.28) 1.5px, transparent 1.5px),
            radial-gradient(rgba(245, 215, 110, 0.18) 1px, transparent 1px);
        background-size: 36px 36px;
        background-position: 0 0, 18px 18px;
        color: #F4F6F9;
    }

    /* Translucent Dark Navy Cards */
    div[data-testid="column"] {
        background: rgba(13, 24, 54, 0.88);
        border: 1px solid rgba(212, 175, 55, 0.42);
        border-radius: 14px;
        padding: 18px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(16, 30, 66, 0.92);
        border: 1px solid rgba(212, 175, 55, 0.45);
        border-radius: 12px;
        padding: 14px 16px;
    }
    div[data-testid="stMetricLabel"] p {
        color: #CBD5E1 !important;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #F5D76E !important;
    }

    /* Gold Accents for Headers & Labels */
    h1, h2, h3, h4 {
        color: #F5D76E !important;
        letter-spacing: 0.4px;
    }
    label, .stMarkdown p, .stCaption {
        color: #E6ECF5 !important;
    }

    /* Tabs Styling */
    button[data-baseweb="tab"] {
        color: #CBD5E1 !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #F5D76E !important;
        border-bottom-color: #F5D76E !important;
    }

    /* Primary & Preset Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #D4AF37 0%, #F5D76E 50%, #C59B27 100%);
        color: #0A1128 !important;
        font-weight: 800;
        font-size: 0.95rem;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1rem;
        box-shadow: 0 4px 15px rgba(212, 175, 55, 0.32);
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(212, 175, 55, 0.55);
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_and_train():
    df = pd.read_csv("akhils_7th_sense_100k.csv")
    X = df.drop("Seventh_Sense_Works", axis=1)
    y = df["Seventh_Sense_Works"]

    cat_cols = ["Zone_Type", "Weather_Condition"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first"), cat_cols),
        ]
    )

    eval_pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    eval_pipe.fit(X_train, y_train)

    y_pred = eval_pipe.predict(X_test)
    y_prob = eval_pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "cm": confusion_matrix(y_test, y_pred),
        "test_size": len(y_test),
        "positive_rate": float(y.mean()),
    }

    # Fit final production model on full 100k dataset
    full_preprocessor = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first"), cat_cols),
        ]
    )
    prod_pipe = Pipeline(
        [
            ("preprocessor", full_preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    prod_pipe.fit(X, y)

    feature_names = prod_pipe.named_steps["preprocessor"].get_feature_names_out()
    coefs = prod_pipe.named_steps["classifier"].coef_[0]
    global_importance = (
        pd.DataFrame({"Feature": feature_names, "Weight": coefs})
        .assign(Abs_Weight=lambda d: d["Weight"].abs())
        .sort_values("Abs_Weight", ascending=False)
    )

    return prod_pipe, df, metrics, global_importance


model, df, metrics, global_importance = load_and_train()

# Initialize session state defaults for interactive scenario presets
DEFAULTS = {
    "potholes": 2.5,
    "speed_breakers": 1,
    "road_diversions": 0,
    "sharp_curve": 15.0,
    "zone_type": "Highway",
    "lane_merge": 2,
    "toll_booth": 0,
    "traffic_density": 2,
    "weather": "Clear",
    "visibility": 380,
    "cruise_speed": 65,
    "fleet_confidence": 0.90,
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset(preset_dict):
    for k, v in preset_dict.items():
        st.session_state[k] = v


# Header Banner
st.title("🚘 Akhil's 7th Sense — ADAS Readiness Intelligence")
st.markdown(
    "**Autonomous Pedal-Free Cruise Predictor & Explainable Telemetry Suite** — Trained on **100,000** "
    "crowd-sourced road hazard, regulatory zone, and live camera/radar sensor records."
)

tab_pred, tab_insights = st.tabs(
    ["🎛️ Live Cruise Readiness Simulator", "📊 Model Performance & Dataset Telemetry"]
)

# ==========================================
# TAB 1: LIVE SIMULATOR & EXPLAINABLE AI
# ==========================================
with tab_pred:
    st.markdown("#### ⚡ Quick Demo Scenario Presets")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        if st.button("🛣️ Ideal Highway Cruise", use_container_width=True):
            apply_preset(
                {
                    "potholes": 1.2,
                    "speed_breakers": 0,
                    "road_diversions": 0,
                    "sharp_curve": 10.0,
                    "zone_type": "Highway",
                    "lane_merge": 1,
                    "toll_booth": 0,
                    "traffic_density": 2,
                    "weather": "Clear",
                    "visibility": 450,
                    "cruise_speed": 80,
                    "fleet_confidence": 0.96,
                }
            )
    with p2:
        if st.button("🌆 Borderline City Arterial", use_container_width=True):
            apply_preset(
                {
                    "potholes": 4.2,
                    "speed_breakers": 2,
                    "road_diversions": 1,
                    "sharp_curve": 28.0,
                    "zone_type": "City_Arterial",
                    "lane_merge": 3,
                    "toll_booth": 0,
                    "traffic_density": 3,
                    "weather": "Rain",
                    "visibility": 240,
                    "cruise_speed": 45,
                    "fleet_confidence": 0.82,
                }
            )
    with p3:
        if st.button("🏫 Monsoon School Zone", use_container_width=True):
            apply_preset(
                {
                    "potholes": 6.8,
                    "speed_breakers": 4,
                    "road_diversions": 2,
                    "sharp_curve": 35.0,
                    "zone_type": "School_Zone",
                    "lane_merge": 4,
                    "toll_booth": 0,
                    "traffic_density": 4,
                    "weather": "Heavy_Rain",
                    "visibility": 110,
                    "cruise_speed": 30,
                    "fleet_confidence": 0.68,
                }
            )
    with p4:
        if st.button("🌫️ Dense Fog & Potholes", use_container_width=True):
            apply_preset(
                {
                    "potholes": 8.4,
                    "speed_breakers": 3,
                    "road_diversions": 2,
                    "sharp_curve": 52.0,
                    "zone_type": "One_Way_Market",
                    "lane_merge": 5,
                    "toll_booth": 1,
                    "traffic_density": 5,
                    "weather": "Fog",
                    "visibility": 55,
                    "cruise_speed": 25,
                    "fleet_confidence": 0.58,
                }
            )

    st.write("")
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.subheader("🛣️ Road & Surface Hazards")
        potholes = st.slider(
            "Pothole Severity Index (0 = Smooth, 10 = Severe)",
            0.0,
            10.0,
            key="potholes",
            step=0.1,
        )
        speed_breakers = st.slider(
            "Big Speed Breakers Ahead", 0, 6, key="speed_breakers"
        )
        road_diversions = st.slider(
            "Active Road Diversions", 0, 4, key="road_diversions"
        )
        sharp_curve = st.slider(
            "Sharpest Curve Angle (Degrees)", 0.0, 90.0, key="sharp_curve", step=1.0
        )

    with col2:
        st.subheader("🚸 Warning Zones & Merges")
        zone_type = st.selectbox(
            "Zone / Road Classification",
            [
                "Highway",
                "City_Arterial",
                "School_Zone",
                "Hospital_Zone",
                "One_Way_Market",
            ],
            key="zone_type",
        )
        lane_merge = st.slider(
            "Lane Merge Complexity (1 = Simple, 5 = Chaotic)", 1, 5, key="lane_merge"
        )
        toll_booth = st.selectbox(
            "Toll Booth Ahead?",
            [0, 1],
            key="toll_booth",
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
        )
        traffic_density = st.slider(
            "Traffic Density (1 = Free Flow, 5 = Gridlock)", 1, 5, key="traffic_density"
        )

    with col3:
        st.subheader("🌦️ Live Sensors & Cruise")
        weather = st.selectbox(
            "Weather Condition",
            ["Clear", "Rain", "Heavy_Rain", "Fog"],
            key="weather",
        )
        visibility = st.slider(
            "Camera & Radar Visibility (meters)", 30, 500, key="visibility", step=10
        )
        cruise_speed = st.slider(
            "Set Cruise Speed (km/h)", 25, 100, key="cruise_speed", step=5
        )
        fleet_confidence = st.slider(
            "Crowd-Sourced Fleet Map Confidence",
            0.50,
            1.00,
            key="fleet_confidence",
            step=0.01,
        )

    st.write("")
    st.button("✨ Evaluate Akhil's 7th Sense Readiness", use_container_width=True)

    # Live calculation on every input change so demo presets update immediately
    input_df = pd.DataFrame(
        [
            {
                "Zone_Type": zone_type,
                "Weather_Condition": weather,
                "Pothole_Severity_Index": potholes,
                "Big_Speed_Breakers": speed_breakers,
                "Road_Diversions_Count": road_diversions,
                "Lane_Merge_Complexity": lane_merge,
                "Sharp_Curve_Angle_Deg": sharp_curve,
                "Toll_Booth_Ahead": toll_booth,
                "Camera_Radar_Visibility_m": visibility,
                "Traffic_Density": traffic_density,
                "Set_Cruise_Speed_Kmph": cruise_speed,
                "Fleet_Confidence_Score": fleet_confidence,
            }
        ]
    )

    prediction = int(model.predict(input_df)[0])
    prob_works = float(model.predict_proba(input_df)[0][1])

    st.markdown("---")
    # Top KPI Strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "7th Sense Readiness",
        f"{prob_works:.1%}",
        delta="ACTIVE" if prediction == 1 else "OVERRIDE",
        delta_color="normal" if prediction == 1 else "inverse",
    )
    hazard_score = min(
        100,
        int(
            (potholes / 10) * 40
            + (speed_breakers / 6) * 25
            + (road_diversions / 4) * 20
            + (sharp_curve / 90) * 15
        ),
    )
    m2.metric("Surface Hazard Load", f"{hazard_score} / 100")
    m3.metric("Sensor Visibility", f"{visibility} m", delta=weather)
    m4.metric("Fleet Map Confidence", f"{fleet_confidence:.0%}", delta=zone_type)

    st.write("")
    if prediction == 1:
        st.success(
            f"✅ **IT WORKS — Akhil's 7th Sense Active** | Readiness Probability: **{prob_works:.1%}**"
        )
        st.info(
            "Crowd-sourced hazard telemetry, zone geometry, and sensor visibility are within safe operating thresholds. "
            "Vehicle can autonomously modulate acceleration and braking across upcoming road features."
        )
    else:
        st.error(
            f"⚠️ **DOES NOT WORK — Manual Pedal Override Required** | Failure Risk: **{1 - prob_works:.1%}**"
        )
        # Specific diagnostic triggers
        triggers = []
        if potholes >= 5.5:
            triggers.append(f"severe potholes ({potholes:.1f}/10)")
        if speed_breakers >= 3:
            triggers.append(f"multiple speed breakers ({speed_breakers})")
        if visibility < 180:
            triggers.append(f"low sensor visibility ({visibility}m in {weather})")
        if zone_type in ["School_Zone", "Hospital_Zone", "One_Way_Market"]:
            triggers.append(f"high-caution zone ({zone_type})")
        if fleet_confidence < 0.75:
            triggers.append(f"low fleet map confidence ({fleet_confidence:.0%})")
        reason_text = (
            ", ".join(triggers)
            if triggers
            else "combined multi-factor road and traffic complexity"
        )
        st.warning(
            f"**Primary Override Drivers:** Detected {reason_text}. Driver must retain manual brake and accelerator control."
        )

    # Explainable AI (XAI) Local Feature Contribution Chart
    st.markdown("#### 🔍 Explainable AI (XAI): What Drove This Prediction?")
    st.caption(
        "Positive values push the system toward Autonomous Readiness; negative values push toward Manual Override."
    )

    transformed_row = model.named_steps["preprocessor"].transform(input_df)[0]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    weights = model.named_steps["classifier"].coef_[0]
    contributions = transformed_row * weights

    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in feature_names
    ]
    contrib_df = (
        pd.DataFrame({"Factor": clean_names, "Log-Odds Impact": contributions})
        .assign(AbsImpact=lambda d: d["Log-Odds Impact"].abs())
        .sort_values("AbsImpact", ascending=False)
        .head(8)
        .sort_values("Log-Odds Impact", ascending=True)
    )

    st.bar_chart(contrib_df.set_index("Factor")["Log-Odds Impact"], color="#F5D76E")

# ==========================================
# TAB 2: MODEL PERFORMANCE & DATASET INSIGHTS
# ==========================================
with tab_insights:
    st.subheader("📈 Holdout Validation Performance (20,000 Test Records)")
    st.caption(
        "Evaluated on a stratified 80/20 train-test split of akhils_7th_sense_100k.csv using a scikit-learn Pipeline."
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    k2.metric("Precision", f"{metrics['precision']:.2%}")
    k3.metric("Recall", f"{metrics['recall']:.2%}")
    k4.metric("F1-Score", f"{metrics['f1']:.2%}")
    k5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

    st.write("")
    c_left, c_right = st.columns(2, gap="medium")

    with c_left:
        st.markdown("#### 🧮 Confusion Matrix (Test Set)")
        cm = metrics["cm"]
        cm_df = pd.DataFrame(
            cm,
            index=["Actual: Override (0)", "Actual: Works (1)"],
            columns=["Predicted: Override (0)", "Predicted: Works (1)"],
        )
        st.dataframe(cm_df, use_container_width=True)
        st.caption(
            "In ADAS safety modeling, minimizing False Positives (predicting 'Works' when manual override is actually needed) is critical to prevent unsafe autonomous cruise engagement."
        )

    with c_right:
        st.markdown("#### ⚖️ Top Global Model Drivers (Standardized Weights)")
        top_glob = global_importance.head(8).copy()
        top_glob["Feature"] = (
            top_glob["Feature"]
            .str.replace("num__", "", regex=False)
            .str.replace("cat__", "", regex=False)
            .str.replace("_", " ", regex=False)
        )
        st.bar_chart(
            top_glob.sort_values("Weight").set_index("Feature")["Weight"],
            color="#D4AF37",
        )

    st.markdown("---")
    st.subheader("🗂️ Dataset Telemetry Explorer (100,000 Records)")
    d1, d2, d3 = st.columns(3)
    d1.metric("Total Telemetry Records", f"{len(df):,}")
    d2.metric("Input Features", "12 (10 Numeric, 2 Categorical)")
    d3.metric("Autonomous Ready Rate", f"{metrics['positive_rate']:.1%}")

    st.dataframe(df.head(15), use_container_width=True)
