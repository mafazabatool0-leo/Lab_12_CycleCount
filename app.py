from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "models.joblib"

st.set_page_config(page_title="CycleCount | Hourly demand", page_icon="🚲", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root { --ink:#34413f; --muted:#71817b; --paper:#fbfaf7; --mint:#dceee5; --pink:#f5e2e5; --lav:#e9e5f5; --peach:#f7eadc; }
.stApp { background:var(--paper); color:var(--ink); font-family:'DM Sans',sans-serif; }
.block-container { max-width:1120px; padding-top:2.4rem; padding-bottom:3rem; }
h1,h2,h3 { color:var(--ink); }
h1 { font-family:'Playfair Display',serif !important; font-size:3rem !important; letter-spacing:-1px; }
p, label, .stMarkdown { color:var(--ink); }
.hero { background:linear-gradient(115deg,#e1efe7 0%,#f4e8e9 55%,#eeebf7 100%); padding:2.1rem 2.3rem; border-radius:24px; border:1px solid #e6e8df; margin-bottom:1.5rem; }
.eyebrow { text-transform:uppercase; letter-spacing:2px; font-size:.72rem; font-weight:700; color:#71817b; }
.hero-copy { max-width:720px; color:#5e706a; font-size:1.02rem; line-height:1.7; }
.panel { background:#fffefa; border:1px solid #e9e8e0; border-radius:20px; padding:1.25rem 1.4rem; }
.metric-card { border-radius:18px; padding:1.2rem 1.35rem; min-height:140px; border:1px solid #e8e7df; }
.metric-label { color:#66766f; font-size:.82rem; margin-bottom:.45rem; }
.metric-value { color:#34413f; font-family:'Playfair Display',serif; font-size:2.3rem; font-weight:700; }
.metric-note { color:#71817b; font-size:.82rem; margin-top:.2rem; }
div[data-testid="stForm"] { background:#fffefa; border:1px solid #e9e8e0; border-radius:20px; padding:1.3rem 1.4rem; }
.stButton>button, .stFormSubmitButton>button { background:#547c6b; color:white; border:0; border-radius:12px; padding:.65rem 1.4rem; font-weight:600; }
.stButton>button:hover, .stFormSubmitButton>button:hover { background:#3e6655; color:white; }
div[data-baseweb="select"]>div, div[data-baseweb="input"]>div { border-radius:10px; background:#fff; }
div[data-testid="stAlert"] { border-radius:14px; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

bundle = load_bundle()

st.markdown("""
<div class="hero">
  <div class="eyebrow">A small planning tool for bike rental teams</div>
  <h1>CycleCount</h1>
  <div class="hero-copy">A simple hourly demand estimate, with a separate capacity alert.
  Choose the conditions for an hour and see what the two models suggest.</div>
</div>
""", unsafe_allow_html=True)

if bundle is None:
    st.error("The trained models are missing. Run `python train_model.py` from the project folder first.")
    st.stop()

st.markdown("### Set the conditions")
st.caption("Use the weather and calendar conditions for the hour you want to plan.")
with st.form("prediction_form"):
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Time and calendar**")
        hour = st.slider("Hour of day", 0, 23, 8, help="0 = midnight, 23 = 11 PM")
        weekday = st.selectbox("Day of week", options=list(range(7)), format_func=lambda x: ["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"][x], index=1)
        month = st.select_slider("Month", options=list(range(1,13)), value=6, format_func=lambda x: ["","Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][x])
        season = st.selectbox("Season", [1,2,3,4], format_func=lambda x: {1:"Winter",2:"Spring",3:"Summer",4:"Autumn"}[x], index=1)
        year = st.selectbox("Dataset year", [0,1], format_func=lambda x: "2011" if x == 0 else "2012", index=1)
        holiday = st.selectbox("Public holiday?", [0,1], format_func=lambda x: "No" if x == 0 else "Yes")
        workingday = st.selectbox("Working day?", [0,1], format_func=lambda x: "No" if x == 0 else "Yes", index=1)
    with right:
        st.markdown("**Weather**")
        weather = st.selectbox("Weather conditions", [1,2,3,4], format_func=lambda x: {1:"Clear / partly cloudy",2:"Mist / cloudy",3:"Light rain or snow",4:"Heavy rain or snow"}[x])
        temp_c = st.slider("Temperature (°C)", -8.0, 39.0, 20.0, 0.5)
        feels_c = st.slider("Feels-like temperature (°C)", -16.0, 50.0, 22.0, 0.5)
        humidity_pct = st.slider("Humidity (%)", 0, 100, 55)
        wind_kmh = st.slider("Wind speed (km/h)", 0.0, 67.0, 12.0, 0.5)
    submitted = st.form_submit_button("Estimate demand", use_container_width=True)

if submitted:
    # The UCI dataset stores temperature, humidity and wind speed as normalized values.
    row = pd.DataFrame([{
        "temp": (temp_c + 8) / 47,
        "atemp": (feels_c + 16) / 66,
        "hum": humidity_pct / 100,
        "windspeed": wind_kmh / 67,
        "season": season, "yr": year, "mnth": month, "hr": hour,
        "holiday": holiday, "weekday": weekday, "workingday": workingday,
        "weathersit": weather
    }], columns=bundle["feature_order"])

    estimate = float(bundle["regression_model"].predict(row)[0])
    estimate = max(0, estimate)
    alert = int(bundle["classification_model"].predict(row)[0])

    st.markdown("---")
    st.markdown("### The estimate")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(f"""
        <div class="metric-card" style="background:#e5f0e9">
          <div class="metric-label">Estimated rentals · Linear Regression</div>
          <div class="metric-value">{estimate:,.0f}</div>
          <div class="metric-note">Bikes expected in this hour</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        alert_text = "Capacity alert" if alert == 1 else "No capacity alert"
        alert_bg = "#f5e6e7" if alert == 1 else "#e8edf5"
        st.markdown(f"""
        <div class="metric-card" style="background:{alert_bg}">
          <div class="metric-label">Demand classification · {bundle['classifier_name']}</div>
          <div class="metric-value" style="font-size:1.8rem">{alert_text}</div>
          <div class="metric-note">Alert class: {'100 or more rentals' if alert == 1 else 'Below 100 rentals'}</div>
        </div>""", unsafe_allow_html=True)

    if alert == 1:
        st.warning("The classifier expects demand to reach the 100-rental planning threshold. Check bicycle availability before this hour.")
    else:
        st.success("The classifier does not expect demand to reach the 100-rental threshold.")

    if (estimate >= bundle["cutoff"]) != (alert == 1):
        st.info("The two results do not match. The regression model estimates a number, while the classifier learns a separate yes/no decision. Review the conditions and available capacity before acting.")

    st.caption("A model is a planning aid, not a guarantee. The dataset covers a particular bike-sharing system in 2011–2012, so local demand may differ.")

st.markdown("---")
with st.expander("About the data and models"):
    st.write("Dataset: UCI Bike Sharing, hourly records from 2011–2012. The app uses calendar and weather inputs. The total rental count and its component counts are never used as input features.")
    st.write(f"Alert threshold: {bundle['cutoff']} rentals per hour.")
    st.write(f"Regression model: Linear Regression. Classifier: {bundle['classifier_name']}.")
    st.write("Temperature, humidity and wind inputs are converted to the normalized scale used by the original dataset.")
