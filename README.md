🚘 Akhil's 7th Sense — ADAS Pedal-Free Cruise Readiness Predictor

Live Interactive Web App: [akhils-7th-sense.streamlit.app](https://akhils-7th-sense.streamlit.app)

 Overview
Akhil's 7th Sense** is an end-to-end machine learning classification and Explainable AI (XAI) decision support system inspired by predictive Advanced Driver-Assistance Systems (ADAS). Using crowd-sourced road surface telemetry, regulatory zone classifications, and live camera/radar visibility metrics, the system predicts whether autonomous pedal-free cruise modulation can safely engage or whether manual driver pedal override is required.

 Dataset Architecture (`akhils_7th_sense_100k.csv`)
Scale: 100,000 road segment telemetry records
Surface & Geometry Features: `Pothole_Severity_Index`, `Big_Speed_Breakers`, `Road_Diversions_Count`, `Sharp_Curve_Angle_Deg`
Zone & Traffic Features: `Zone_Type` (`Highway`, `City_Arterial`, `School_Zone`, `Hospital_Zone`, `One_Way_Market`), `Lane_Merge_Complexity`, `Toll_Booth_Ahead`, `Traffic_Density`
Sensor & Fleet Telemetry: `Weather_Condition` (`Clear`, `Rain`, `Heavy_Rain`, `Fog`), `Camera_Radar_Visibility_m`, `Set_Cruise_Speed_Kmph`, `Fleet_Confidence_Score`
Target Variable: `Seventh_Sense_Works` (`1` = Autonomous Cruise Ready, `0` = Manual Override Required)

ML Pipeline & Key Capabilities
Preprocessing: `ColumnTransformer` combining `StandardScaler` for numerical telemetry and `OneHotEncoder(drop='first')` for categorical road/weather classes.
Classification & Calibration: Calibrated `LogisticRegression` pipeline producing real-time probability estimates and log-odds feature attributions.
Interactive Dashboard: Includes 4 one-click edge-case scenario presets, real-time local feature contribution charts (XAI), safety trigger diagnostics, and a dedicated validation metrics tab.
