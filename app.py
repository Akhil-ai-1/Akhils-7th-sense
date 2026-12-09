import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="Akhil's 7th Sense | ADAS Predictor",
    page_icon="🚘",
    layout="wide"
)

# Custom Dark Blue & Tiny Gold Polka Dot Theme
st.markdown("""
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

    /* Translucent Dark Navy Cards for Inputs */
    div[data-testid="column"] {
        background: rgba(13, 24, 54, 0.88);
        border: 1px solid rgba(212, 175, 55, 0.45);
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }

    /* Gold Accents for Headers & Labels */
    h1, h2, h3 {
        color: #F5D76E !important;
        letter-spacing: 0.4px;
    }
    label, .stMarkdown p {
        color: #E6ECF5 !important;
    }

    /* Gold Primary Action Button */
    div.stButton > button {
        background: linear-gradient(135deg, #D4AF37 0%, #F5D76E 50%, #C59B27 100%);
        color: #0A1128 !important;
        font-weight: 800;
        font-size: 1.05rem;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
        box-shadow: 0 4px 15px rgba(212, 175, 55, 0.35);
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(212, 175, 55, 0.55);
    }

    /* Hide default Streamlit header bar background */
    header[data-testid="stHeader"] {
        background: transparent;
    }
</style>
""", unsafe_allow_html=True)

# Train & cache pipeline directly from your 100k CSV (avoids version mismatch!)
@st.cache_resource
def train_model():
    df = pd.read_csv('akhils_7th_sense_100k.csv')
    X = df.drop('Seventh_Sense_Works', axis=1)
    y = df['Seventh_Sense_Works']

    cat_cols = ['Zone_Type', 'Weather_Condition']
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first'), cat_cols)
    ])

    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipe.fit(X, y)
    return pipe

model = train_model()

# Title & Subtitle
st.title("🚘 Akhil's 7th Sense")
st.markdown(
    "**Autonomous Pedal-Free Cruise Readiness Predictor** — Powered by crowd-sourced road hazard telemetry, "
    "regulatory zone mapping, and live camera/radar sensor conditions."
)
st.write("")

col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    st.subheader("🛣️ Road & Surface Hazards")
    potholes = st.slider("Pothole Severity Index (0 = Smooth, 10 = Severe)", 0.0, 10.0, 2.5, 0.1)
    speed_breakers = st.slider("Big Speed Breakers Ahead", 0, 6, 1)
    road_diversions = st.slider("Active Road Diversions", 0, 4, 0)
    sharp_curve = st.slider("Sharpest Curve Angle (Degrees)", 0.0, 90.0, 15.0, 1.0)

with col2:
    st.subheader("🚸 Warning Zones & Merges")
    zone_type = st.selectbox(
        "Zone / Road Classification",
        ['Highway', 'City_Arterial', 'School_Zone', 'Hospital_Zone', 'One_Way_Market']
    )
    lane_merge = st.slider("Lane Merge Complexity (1 = Simple, 5 = Chaotic)", 1, 5, 2)
    toll_booth = st.selectbox("Toll Booth Ahead?", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    traffic_density = st.slider("Traffic Density (1 = Free Flow, 5 = Gridlock)", 1, 5, 2)

with col3:
    st.subheader("🌦️ Live Sensors & Cruise")
    weather = st.selectbox("Weather Condition", ['Clear', 'Rain', 'Heavy_Rain', 'Fog'])
    visibility = st.slider("Camera & Radar Visibility (meters)", 30, 500, 380, 10)
    cruise_speed = st.slider("Set Cruise Speed (km/h)", 25, 100, 65, 5)
    fleet_confidence = st.slider("Crowd-Sourced Fleet Map Confidence", 0.50, 1.00, 0.90, 0.01)

st.write("")
if st.button("✨ Predict Akhil's 7th Sense Readiness", use_container_width=True):
    input_df = pd.DataFrame([{
        'Zone_Type': zone_type,
        'Weather_Condition': weather,
        'Pothole_Severity_Index': potholes,
        'Big_Speed_Breakers': speed_breakers,
        'Road_Diversions_Count': road_diversions,
        'Lane_Merge_Complexity': lane_merge,
        'Sharp_Curve_Angle_Deg': sharp_curve,
        'Toll_Booth_Ahead': toll_booth,
        'Camera_Radar_Visibility_m': visibility,
        'Traffic_Density': traffic_density,
        'Set_Cruise_Speed_Kmph': cruise_speed,
        'Fleet_Confidence_Score': fleet_confidence
    }])

    prediction = model.predict(input_df)[0]
    prob_works = model.predict_proba(input_df)[0][1]

    st.write("")
    if prediction == 1:
        st.success(f"✅ **IT WORKS — Akhil's 7th Sense Active** | Success Probability: **{prob_works:.1%}**")
        st.info("Crowd-sourced map confidence and sensor visibility are clear. Vehicle can autonomously modulate acceleration and braking across upcoming road features.")
    else:
        st.error(f"⚠️ **DOES NOT WORK — Manual Pedal Override Required** | Failure Risk: **{1 - prob_works:.1%}**")
        st.warning("High bump/pothole severity, complex warning zone, or low sensor visibility detected. Driver must take over brake and accelerator pedals.")