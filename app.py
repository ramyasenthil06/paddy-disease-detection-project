import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import os
import cv2
from gtts import gTTS
import base64
import io
import pandas as pd
from datetime import datetime, timedelta

st.set_page_config(
    page_title="நெல் இலை நோய் கண்டறிதல்",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
* { font-family: 'Poppins', sans-serif; }
.main { background: #f0f7f0; }
.hero-box {
    background: linear-gradient(135deg,#1a5c2a 0%,#2d8a4e 50%,#3daa63 100%);
    padding:40px 30px; border-radius:20px; text-align:center;
    margin-bottom:25px; box-shadow:0 8px 32px rgba(29,94,42,0.3);
}
.hero-box h1 { color:white; font-size:2rem; font-weight:700; margin:0 0 8px; }
.hero-box h2 { color:#c8f0d4; font-size:1rem; font-weight:400; margin:0 0 15px; }
.hero-badge {
    display:inline-block; background:rgba(255,255,255,0.2); color:white;
    padding:5px 15px; border-radius:20px; font-size:0.8rem; margin:3px;
    border:1px solid rgba(255,255,255,0.3);
}
.metric-box {
    background:white; border-radius:12px; padding:15px; text-align:center;
    box-shadow:0 4px 12px rgba(0,0,0,0.08); margin:5px;
}
.metric-number { font-size:1.8rem; font-weight:700; color:#1a5c2a; }
.metric-label  { font-size:0.75rem; color:#888; margin-top:3px; }
.treatment-box {
    background:white; border-radius:15px; padding:20px 25px; margin:10px 0;
    box-shadow:0 4px 15px rgba(0,0,0,0.06); border-left:5px solid #2d8a4e;
}
.disease-card { padding:18px; border-radius:15px; margin:8px 0; box-shadow:0 4px 15px rgba(0,0,0,0.08); }
.voice-box { background:linear-gradient(135deg,#e8f5e9,#f1f8e9); border-radius:15px; padding:20px; border-left:5px solid #2e7d32; margin:15px 0; }
.reminder-box { background:linear-gradient(135deg,#fff8e1,#fffde7); border-radius:15px; padding:20px; border-left:5px solid #f9a825; margin:15px 0; }
.history-box { background:linear-gradient(135deg,#e3f2fd,#e8f5e9); border-radius:15px; padding:20px; border-left:5px solid #1565c0; margin:15px 0; }
.dosage-box { background:linear-gradient(135deg,#f3e5f5,#ede7f6); border-radius:15px; padding:20px; border-left:5px solid #6a1b9a; margin:15px 0; }
.footer { background:linear-gradient(135deg,#1a5c2a,#2d8a4e); color:white; text-align:center; padding:20px; border-radius:15px; margin-top:30px; font-size:0.85rem; }
.countdown-card { background:white; border-radius:15px; padding:20px; text-align:center; box-shadow:0 4px 15px rgba(0,0,0,0.1); margin:10px 0; }
@media only screen and (max-width:768px) {
    .hero-box { padding:20px 12px !important; }
    .hero-box h1 { font-size:1.1rem !important; }
    .hero-box h2 { font-size:0.8rem !important; }
    .hero-badge { font-size:0.62rem !important; padding:3px 7px !important; }
    .metric-number { font-size:1.1rem !important; }
    .metric-box { padding:8px !important; }
    .treatment-box { padding:12px !important; }
}
@media only screen and (max-width:480px) {
    .hero-box h1 { font-size:0.95rem !important; }
    .hero-badge { display:none !important; }
}
</style>
""", unsafe_allow_html=True)

# ── File paths ─────────────────────────────────────────────
HISTORY_FILE  = "detection_history.csv"
REMINDER_FILE = "reminders.json"

# ── History functions ──────────────────────────────────────
def save_history(disease, confidence, severity):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = {"Date":now,"Disease":disease,
           "Confidence":f"{confidence:.1f}%","Severity":severity}
    if os.path.exists(HISTORY_FILE):
        df = pd.read_csv(HISTORY_FILE)
        df = pd.concat([df,pd.DataFrame([row])],ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(HISTORY_FILE,index=False)

def load_history():
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=["Date","Disease","Confidence","Severity"])

# ── Reminder functions ─────────────────────────────────────
def save_reminder(disease, spray_date, medicine, farmer_name):
    reminders = load_reminders()
    reminders.append({
        "disease":disease, "spray_date":spray_date,
        "medicine":medicine, "farmer_name":farmer_name,
        "created":datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    with open(REMINDER_FILE,"w") as f:
        json.dump(reminders,f,indent=2)

def load_reminders():
    if os.path.exists(REMINDER_FILE):
        with open(REMINDER_FILE) as f:
            return json.load(f)
    return []

# ── Face + Leaf Validator ──────────────────────────────────
@st.cache_resource
def load_face_detector():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades+'haarcascade_frontalface_default.xml')

face_cascade = load_face_detector()

def check_image(img):
    img_cv = cv2.cvtColor(np.array(img.resize((300,300))),cv2.COLOR_RGB2BGR)
    gray   = cv2.cvtColor(img_cv,cv2.COLOR_BGR2GRAY)
    faces  = face_cascade.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=4,minSize=(60,60))
    if len(faces) > 0:
        return "face"
    arr = np.array(img.resize((150,150))).astype(float)
    r,g,b = arr[:,:,0],arr[:,:,1],arr[:,:,2]
    green_pct   = ((g>r)&(g>b)&(g>50)).sum()/(150*150)
    disease_pct = ((r>100)&(g>80)&(b<120)&(r>=g*0.7)).sum()/(150*150)
    if green_pct>0.12 or (green_pct+disease_pct)>0.25:
        return "valid"
    return "not_leaf"

# ── Voice ──────────────────────────────────────────────────
tamil_voice_texts = {
    "healthy"   : "நெல் இலை ஆரோக்கியமாக உள்ளது. எந்த நோயும் கண்டறியப்படவில்லை. தொடர்ந்து சரியான நேரத்தில் நீர் பாய்ச்சவும். மாதம் ஒருமுறை என்பிகே உரம் இடவும்.",
    "brown_spot": "எச்சரிக்கை. பழுப்பு புள்ளி நோய் கண்டறியப்பட்டது. இது மிதமான தீவிரம் கொண்ட நோய். மான்கோசெப் இரண்டு புள்ளி ஐந்து கிராம் ஒரு லிட்டர் தண்ணீரில் தெளிக்கவும். பாதிக்கப்பட்ட இலைகளை உடனே அகற்றி எரிக்கவும்.",
    "leaf_blast": "ஆபத்து. இலை வெடிப்பு நோய் கண்டறியப்பட்டது. இது மிக அதிக தீவிரம் கொண்ட நோய். ட்ரைசைக்லசோல் பூஜ்யம் புள்ளி ஆறு கிராம் ஒரு லிட்டருக்கு உடனே தெளிக்கவும். அதிக நைட்ரஜன் உரம் தவிர்க்கவும்."
}
english_voice_texts = {
    "healthy"   : "Paddy leaf is healthy. No disease detected. Continue regular watering. Apply NPK fertilizer monthly.",
    "brown_spot": "Warning. Brown Spot Disease detected. Moderate severity. Spray Mancozeb two point five grams per litre. Remove infected leaves immediately.",
    "leaf_blast": "Danger. Leaf Blast Disease detected. High severity. Spray Tricyclazole zero point six grams per litre immediately. Avoid excess nitrogen fertilizer."
}

@st.cache_data
def generate_audio_b64(text, lang_code):
    try:
        tts = gTTS(text=text,lang=lang_code,slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode()
    except Exception:
        return None

def voice_section(pred_class):
    st.markdown("""
    <div class='voice-box'>
        <h4 style='color:#1a5c2a;margin:0 0 5px;'>🔊 Voice Alert / குரல் எச்சரிக்கை</h4>
        <p style='color:#555;font-size:0.82rem;margin:0;'>Real Tamil and English voice. Press ▶ to hear.</p>
    </div>""", unsafe_allow_html=True)
    ta_text = tamil_voice_texts.get(pred_class,"")
    en_text = english_voice_texts.get(pred_class,"")
    col_en,col_ta = st.columns(2)
    with col_en:
        st.markdown("<div style='background:#e8f5e9;border-radius:12px;padding:10px 15px;margin-bottom:8px;border-left:4px solid #2e7d32;'><b style='color:#1a5c2a;'>🇬🇧 English Voice</b></div>", unsafe_allow_html=True)
        with st.spinner("Generating..."):
            en_b64 = generate_audio_b64(en_text,"en")
        if en_b64:
            st.audio(base64.b64decode(en_b64),format="audio/mp3")
        else:
            st.error("Check internet connection.")
    with col_ta:
        st.markdown("<div style='background:#e3f2fd;border-radius:12px;padding:10px 15px;margin-bottom:8px;border-left:4px solid #1565c0;'><b style='color:#1565c0;'>🇮🇳 தமிழ் குரல் (Real Tamil Voice)</b></div>", unsafe_allow_html=True)
        with st.spinner("தமிழ் குரல் உருவாகிறது..."):
            ta_b64 = generate_audio_b64(ta_text,"ta")
        if ta_b64:
            st.audio(base64.b64decode(ta_b64),format="audio/mp3")
        else:
            st.error("Check internet connection.")

# ── Spray schedule ─────────────────────────────────────────
spray_schedule = {
    "healthy"   : {"days":7,  "medicine":"No medicine needed","times":1,"ta_medicine":"மருந்து தேவையில்லை"},
    "brown_spot": {"days":10, "medicine":"Mancozeb 2.5g/L",  "times":3,"ta_medicine":"மான்கோசெப் 2.5 கிராம்"},
    "leaf_blast": {"days":7,  "medicine":"Tricyclazole 0.6g/L","times":3,"ta_medicine":"ட்ரைசைக்லசோல் 0.6 கிராம்"}
}

# ── Reminder section ───────────────────────────────────────
def reminder_section(pred_class, disease_display):
    info_r     = spray_schedule.get(pred_class,spray_schedule["healthy"])
    today      = datetime.now().date()
    next_spray = today + timedelta(days=info_r["days"])

    st.markdown("""
    <div class='reminder-box'>
        <h4 style='color:#f57f17;margin:0 0 5px;'>⏰ Treatment Reminder / சிகிச்சை நினைவூட்டல்</h4>
        <p style='color:#555;font-size:0.82rem;margin:0;'>Set reminder for next spray. Never miss a treatment dose.</p>
    </div>""", unsafe_allow_html=True)

    col_a,col_b,col_c = st.columns(3)
    with col_a:
        st.markdown(f"<div class='countdown-card'><div style='font-size:2rem;'>💊</div><div style='font-size:0.78rem;color:#888;margin:5px 0 3px;'>Medicine</div><div style='font-weight:700;color:#e65100;font-size:0.9rem;'>{info_r['medicine']}</div><div style='font-size:0.72rem;color:#888;margin-top:3px;'>{info_r['ta_medicine']}</div></div>", unsafe_allow_html=True)
    with col_b:
        st.markdown(f"<div class='countdown-card'><div style='font-size:2rem;'>📅</div><div style='font-size:0.78rem;color:#888;margin:5px 0 3px;'>Next Spray Date</div><div style='font-weight:700;color:#1565c0;font-size:1rem;'>{next_spray.strftime('%d %b %Y')}</div><div style='font-size:0.72rem;color:#888;margin-top:3px;'>{info_r['days']} days from today</div></div>", unsafe_allow_html=True)
    with col_c:
        st.markdown(f"<div class='countdown-card'><div style='font-size:2rem;'>🔄</div><div style='font-size:0.78rem;color:#888;margin:5px 0 3px;'>Total Sprays</div><div style='font-weight:700;color:#2e7d32;font-size:1.5rem;'>{info_r['times']}</div><div style='font-size:0.72rem;color:#888;margin-top:3px;'>times needed</div></div>", unsafe_allow_html=True)

    st.markdown("#### 📆 Spray Schedule / தெளிப்பு அட்டவணை")
    if pred_class != "healthy":
        spray_cols = st.columns(info_r["times"])
        for i in range(info_r["times"]):
            spray_date = today + timedelta(days=info_r["days"]*i)
            days_left  = (spray_date-today).days
            status     = "✅ Today" if days_left==0 else f"📅 In {days_left} days"
            color      = "#2e7d32" if days_left==0 else "#1565c0"
            with spray_cols[i]:
                st.markdown(f"<div style='background:white;border-radius:12px;padding:12px;text-align:center;border-top:4px solid {color};box-shadow:0 2px 8px rgba(0,0,0,0.08);'><div style='font-weight:700;color:{color};font-size:1.1rem;'>Spray {i+1}</div><div style='font-size:0.85rem;color:#555;margin:5px 0;'>{spray_date.strftime('%d %b')}</div><div style='font-size:0.78rem;color:{color};font-weight:600;'>{status}</div></div>", unsafe_allow_html=True)
    else:
        st.success("✅ No spray needed! Monitor weekly.")

    st.markdown("#### 💾 Save Reminder / நினைவூட்டல் சேமி")
    with st.form(f"reminder_form_{pred_class}", clear_on_submit=True):
        farmer_name = st.text_input("👨‍🌾 Farmer Name / விவசாயி பெயர்", placeholder="Enter farmer name")
        cf1,cf2    = st.columns(2)
        with cf1:
            custom_date = st.date_input("📅 Spray Date", value=next_spray, min_value=today)
        with cf2:
            st.text_input("📝 Notes (optional)", placeholder="Field number etc.")
        if st.form_submit_button("💾 Save Reminder", use_container_width=True):
            if farmer_name.strip():
                save_reminder(disease_display, str(custom_date), info_r["medicine"], farmer_name.strip())
                st.success(f"✅ Reminder saved for {farmer_name}! Next spray: {custom_date}")
                st.balloons()
            else:
                st.error("❌ Enter farmer name.")

    reminders = load_reminders()
    if reminders:
        st.markdown("#### 📋 Recent Reminders")
        for r in reversed(reminders[-5:]):
            spray_d   = datetime.strptime(r["spray_date"],"%Y-%m-%d").date()
            days_left = (spray_d-today).days
            if days_left < 0:
                sb = "background:#ffcdd2;color:#b71c1c"; sl = "Overdue!"
            elif days_left == 0:
                sb = "background:#c8e6c9;color:#2e7d32"; sl = "Today!"
            elif days_left <= 3:
                sb = "background:#fff9c4;color:#f57f17"; sl = f"{days_left} days left"
            else:
                sb = "background:#e3f2fd;color:#1565c0"; sl = f"{days_left} days left"
            st.markdown(f"<div style='background:white;border-radius:12px;padding:12px 15px;margin:6px 0;border-left:4px solid #f9a825;box-shadow:0 2px 8px rgba(0,0,0,0.06);display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;'><div><b style='color:#333;'>👨‍🌾 {r['farmer_name']}</b> <span style='font-size:0.78rem;color:#888;'>{r['disease']}</span><br><span style='font-size:0.82rem;color:#555;'>💊 {r['medicine']} → 📅 {r['spray_date']}</span></div><span style='padding:4px 12px;border-radius:12px;font-size:0.78rem;font-weight:600;{sb}'>{sl}</span></div>", unsafe_allow_html=True)

# ── Dosage calculator ──────────────────────────────────────
dosage_data = {
    "healthy"   : None,
    "brown_spot": {"medicine":"Mancozeb","ta":"மான்கோசெப்","rate_g":2.5,"per_l":1,"litre_per_acre":200},
    "leaf_blast": {"medicine":"Tricyclazole","ta":"ட்ரைசைக்லசோல்","rate_g":0.6,"per_l":1,"litre_per_acre":200}
}

def dosage_section(pred_class, key_prefix="main"):
    dd = dosage_data.get(pred_class)
    if dd is None:
        st.success("✅ No pesticide needed for healthy leaf!")
        return
    st.markdown("""
    <div class='dosage-box'>
        <h4 style='color:#6a1b9a;margin:0 0 5px;'>🧮 Pesticide Dosage Calculator / மருந்து அளவு கணிப்பான்</h4>
        <p style='color:#555;font-size:0.82rem;margin:0;'>Enter field size to get exact medicine quantity.</p>
    </div>""", unsafe_allow_html=True)
    col_d1,col_d2 = st.columns(2)
    with col_d1:
        acres = st.number_input(
            "🌾 Field size (acres) / நிலம் (ஏக்கர்)",
            min_value=0.1, max_value=100.0,
            value=1.0, step=0.5,
            key=f"{key_prefix}_acres"
        )
    with col_d2:
        sprays = st.number_input(
            "🔄 Number of sprays / தெளிப்பு எண்ணிக்கை",
            min_value=1, max_value=5,
            value=3, step=1,
            key=f"{key_prefix}_sprays"
        )
    total_litres = acres * dd["litre_per_acre"]
    total_grams  = total_litres * dd["rate_g"] / dd["per_l"]
    total_all    = total_grams * sprays
    c1,c2,c3 = st.columns(3)
    with c1:
        st.markdown(f"<div class='metric-box'><div class='metric-number' style='color:#6a1b9a;'>{total_litres:.0f}L</div><div class='metric-label'>Water per spray</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-box'><div class='metric-number' style='color:#e65100;'>{total_grams:.1f}g</div><div class='metric-label'>{dd['medicine']} per spray</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-box'><div class='metric-number' style='color:#b71c1c;'>{total_all:.1f}g</div><div class='metric-label'>Total for {int(sprays)} sprays</div></div>", unsafe_allow_html=True)
    st.markdown(f"<div style='background:#f3e5f5;border-radius:12px;padding:15px;margin-top:12px;font-size:0.88rem;color:#4a148c;'>💡 <b>Summary:</b> For <b>{acres} acre</b> field with <b>{int(sprays)} sprays</b>: Mix <b>{total_grams:.1f}g of {dd['medicine']} ({dd['ta']})</b> in <b>{total_litres:.0f}L water</b> per spray. Total: <b>{total_all:.1f}g</b>.</div>", unsafe_allow_html=True)

# ── History section ────────────────────────────────────────
def history_section():
    st.markdown("""
    <div class='history-box'>
        <h4 style='color:#1565c0;margin:0 0 5px;'>📋 Detection History / கண்டறிதல் வரலாறு</h4>
        <p style='color:#555;font-size:0.82rem;margin:0;'>All past scans saved here. Track disease patterns over time.</p>
    </div>""", unsafe_allow_html=True)
    df = load_history()
    if df.empty:
        st.info("No scans yet. Upload a leaf image to start tracking.")
        return
    total    = len(df)
    diseases = df["Disease"].value_counts()
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.markdown(f"<div class='metric-box'><div class='metric-number'>{total}</div><div class='metric-label'>Total Scans</div></div>", unsafe_allow_html=True)
    with c2:
        st.markdown(f"<div class='metric-box'><div class='metric-number' style='color:#2e7d32;'>{diseases.get('Healthy Leaf',0)}</div><div class='metric-label'>Healthy</div></div>", unsafe_allow_html=True)
    with c3:
        st.markdown(f"<div class='metric-box'><div class='metric-number' style='color:#e65100;'>{diseases.get('Brown Spot Disease',0)}</div><div class='metric-label'>Brown Spot</div></div>", unsafe_allow_html=True)
    with c4:
        st.markdown(f"<div class='metric-box'><div class='metric-number' style='color:#b71c1c;'>{diseases.get('Leaf Blast Disease',0)}</div><div class='metric-label'>Leaf Blast</div></div>", unsafe_allow_html=True)
    st.markdown("#### Recent Scans")
    st.dataframe(df.tail(10).iloc[::-1], use_container_width=True, hide_index=True)
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download Full History CSV", data=csv, file_name="paddy_detection_history.csv", mime="text/csv", use_container_width=True)
    if st.button("🗑️ Clear History", type="secondary", key="clear_history"):
        if os.path.exists(HISTORY_FILE):
            os.remove(HISTORY_FILE)
            st.success("History cleared!")
            st.rerun()

# ── Load Model ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists('paddy_disease_model.keras'):
        st.error("❌ paddy_disease_model.keras not found!")
        st.stop()
    if not os.path.exists('class_indices.json'):
        st.error("❌ class_indices.json not found!")
        st.stop()
    m = tf.keras.models.load_model('paddy_disease_model.keras')
    with open('class_indices.json') as f:
        ci = json.load(f)
    return m, {v:k for k,v in ci.items()}

model, idx_to_class = load_model()

# ── Disease database ───────────────────────────────────────
disease_db = {
    "healthy": {
        "display":"Healthy Leaf","tamil_name":"ஆரோக்கியமான இலை",
        "icon":"✅","color":"#2e7d32","bg":"#e8f5e9","severity":"None",
        "cause_en":"No disease detected. Plant is growing normally.",
        "cause_ta":"நோய் எதுவும் இல்லை. செடி இயல்பாக வளர்கிறது.",
        "treatment_en":["Continue regular watering schedule","Apply balanced NPK fertilizer monthly","Monitor weekly for early signs of disease","Ensure proper field drainage"],
        "treatment_ta":["தொடர்ந்து சரியான நேரத்தில் நீர் பாய்ச்சவும்","மாதம் ஒருமுறை NPK உரம் இடவும்","வாரம் ஒருமுறை நோய் அறிகுறிகளை கண்காணிக்கவும்","வயலில் சரியான வடிகால் வசதி உறுதி செய்யவும்"],
        "prevention_en":"Maintain field hygiene and use certified seeds.",
        "prevention_ta":"வயல் சுகாதாரம் பராமரிக்கவும்."
    },
    "brown_spot": {
        "display":"Brown Spot Disease","tamil_name":"பழுப்பு புள்ளி நோய்",
        "icon":"🟠","color":"#e65100","bg":"#fff3e0","severity":"Moderate",
        "cause_en":"Caused by fungus Helminthosporium oryzae. Spreads in humid conditions.",
        "cause_ta":"ஹெல்மின்தோஸ்போரியம் பூஞ்சையால் உண்டாகிறது. ஈரப்பதமான சூழலில் பரவுகிறது.",
        "treatment_en":["Spray Mancozeb 2.5g per litre of water","Apply Iprobenfos fungicide every 10 days","Remove and burn infected leaves immediately","Improve soil potassium and phosphorus levels"],
        "treatment_ta":["மான்கோசெப் 2.5 கிராம் ஒரு லிட்டரில் தெளிக்கவும்","இப்ரோபென்போஸ் 10 நாட்களுக்கு ஒருமுறை தெளிக்கவும்","பாதிக்கப்பட்ட இலைகளை உடனே அகற்றி எரிக்கவும்","மண்ணில் பொட்டாசியம் அளவை மேம்படுத்தவும்"],
        "prevention_en":"Use resistant varieties. Avoid water stress.",
        "prevention_ta":"எதிர்ப்பு திறன் கொண்ட ரகங்களை பயன்படுத்தவும்."
    },
    "leaf_blast": {
        "display":"Leaf Blast Disease","tamil_name":"இலை வெடிப்பு நோய்",
        "icon":"🔴","color":"#b71c1c","bg":"#ffebee","severity":"High",
        "cause_en":"Caused by fungus Magnaporthe oryzae. Most destructive rice disease worldwide.",
        "cause_ta":"மேக்னபோர்த் ஒரைசே பூஞ்சையால் உண்டாகிறது. மிக அதிக சேதம் விளைவிக்கும் நோய்.",
        "treatment_en":["Spray Tricyclazole 0.6g per litre immediately","Apply Isoprothiolane 1.5ml per litre","Avoid excess nitrogen fertilizer","Ensure proper field drainage"],
        "treatment_ta":["ட்ரைசைக்லசோல் 0.6 கிராம் உடனே தெளிக்கவும்","ஐசோப்ரோத்தியோலேன் 1.5 மி.லி தெளிக்கவும்","அதிக நைட்ரஜன் உரம் தவிர்க்கவும்","சரியான வடிகால் வசதி உறுதி செய்யவும்"],
        "prevention_en":"Use blast-resistant varieties. Avoid dense planting.",
        "prevention_ta":"வெடிப்பு எதிர்ப்பு ரகங்களை பயன்படுத்தவும்."
    }
}

# ── Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<div style='background:linear-gradient(135deg,#1a5c2a,#2d8a4e);padding:20px;border-radius:15px;text-align:center;margin-bottom:20px;'><div style='font-size:2.5rem;'>🌾</div><div style='color:white;font-weight:700;font-size:1.1rem;'>Paddy Doctor</div><div style='color:#c8f0d4;font-size:0.8rem;'>Paddy Disease Detection</div></div>", unsafe_allow_html=True)
    lang = st.selectbox("🌐 மொழி / Language", ["English","தமிழ்"])
    st.markdown("---")
    st.markdown("### 📋 How to use")
    for icon,step in [("1️⃣","Upload leaf photo"),("2️⃣","Analysis image"),("3️⃣","Result"),("4️⃣","Treatment")]:
        st.markdown(f"<div style='background:white;border-radius:10px;padding:10px 12px;margin:6px 0;box-shadow:0 2px 8px rgba(0,0,0,0.06);'><span style='font-size:1.1rem'>{icon}</span><span style='font-size:0.9rem;color:#444;margin-left:8px'>{step}</span></div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🌿 Detectable Diseases")
    for key,info in disease_db.items():
        st.markdown(f"<div style='background:{info['bg']};border-radius:10px;padding:10px 12px;margin:6px 0;border-left:4px solid {info['color']};'><span>{info['icon']}</span><span style='color:{info['color']};font-weight:600;font-size:0.85rem;'> {info['display']}</span><br><span style='color:#666;font-size:0.78rem;margin-left:22px;'>{info['tamil_name']}</span></div>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<div style='text-align:center;background:#e8f5e9;border-radius:10px;padding:12px;'><div style='font-size:0.75rem;color:#888;'>Powered by</div><div style='font-weight:700;color:#1a5c2a;'>MobileNetV2 + CNN</div><div style='font-size:0.72rem;color:#aaa;margin-top:4px;'>TensorFlow · Streamlit · gTTS</div></div>", unsafe_allow_html=True)
    st.markdown("---")
    st.info("📱 Mobile: Open Network URL from terminal!")

# ── Hero ───────────────────────────────────────────────────
st.markdown("""
<div class='hero-box'>
    <h1>🌾 நெல் இலை நோய் கண்டறிதல் அமைப்பு</h1>
    <h2>Paddy Leaf Disease Detection System</h2>
    <span class='hero-badge'>🤖 AI Powered</span>
    <span class='hero-badge'>📱 Mobile Ready</span>
    <span class='hero-badge'>🗣️ Tamil & English</span>
    <span class='hero-badge'>⚡ Instant Results</span>
    <span class='hero-badge'>🔊 Real Tamil Voice</span>
    <span class='hero-badge'>⏰ Treatment Reminder</span>
</div>""", unsafe_allow_html=True)

# ── Stats ──────────────────────────────────────────────────
c1,c2,c3,c4 = st.columns(4)
for col,(num,label) in zip([c1,c2,c3,c4],[("3","Disease Types"),("< 3s","Detection Time"),("24/7","Availability"),("FREE","Cost")]):
    with col:
        st.markdown(f"<div class='metric-box'><div class='metric-number'>{num}</div><div class='metric-label'>{label}</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Main Tabs ──────────────────────────────────────────────
main_tab1, main_tab2, main_tab3 = st.tabs([
    "🔬 Disease Detection",
    "⏰ Reminders & History",
    "🧮 Dosage Calculator"
])

# ══════════════════════════════════════════════════════════
# TAB 1 — Detection
# ══════════════════════════════════════════════════════════
with main_tab1:
    st.markdown("### 📸 Choose Input Method")
    itab1,itab2 = st.tabs(["📁 Upload Image","📷 Webcam"])
    img = None

    with itab1:
        cl,cr = st.columns([1.1,1])
        with cl:
            st.markdown("<div style='background:#f8fff9;border:2px dashed #2d8a4e;border-radius:15px;padding:15px;margin-bottom:10px;font-size:0.85rem;color:#555;'>📌 <b>Tips:</b><br>• Good natural light<br>• Leaf flat and visible<br>• One leaf per photo<br>• Avoid blurry images</div>", unsafe_allow_html=True)
            uploaded = st.file_uploader("Choose paddy leaf image", type=["jpg","jpeg","png"], key="uploader")
            if uploaded:
                img = Image.open(uploaded).convert('RGB')
        with cr:
            if img is None:
                st.markdown("<div style='background:white;border-radius:15px;padding:40px 20px;text-align:center;box-shadow:0 4px 15px rgba(0,0,0,0.08);'><div style='font-size:4rem;margin-bottom:15px;'>🌿</div><div style='color:#888;'>Upload leaf to begin</div><div style='color:#aaa;font-size:0.8rem;margin-top:8px;'>படம் பதிவேற்றவும்</div></div>", unsafe_allow_html=True)
            else:
                st.image(img, caption="Uploaded", use_column_width=True)

    with itab2:
        st.markdown("<div style='background:#fff8e1;border-radius:15px;padding:15px;border-left:5px solid #f9a825;margin-bottom:15px;'><h4 style='color:#f57f17;margin:0 0 8px;'>⚠️ Webcam Instructions</h4><div style='color:#555;font-size:0.88rem;line-height:1.9;'>✅ Place <b>paddy leaf flat</b> on white paper<br>✅ Point camera <b>down at leaf</b><br>✅ Leaf must <b>fill the frame</b><br>❌ <b>Do NOT show face</b><br>❌ Only <b>green paddy leaf</b> accepted</div></div>", unsafe_allow_html=True)
        webcam_img = st.camera_input("📷 Point camera at paddy leaf → Capture")
        if webcam_img:
            img = Image.open(webcam_img).convert('RGB')

    if img is not None:
        result = check_image(img)

        if result == "face":
            st.markdown("<div style='background:#ffebee;border:3px solid #c62828;border-radius:20px;padding:35px;text-align:center;margin:20px 0;'><div style='font-size:5rem;'>🚫</div><h2 style='color:#c62828;margin:12px 0 6px;'>Face Detected — Not a Paddy Leaf!</h2><h3 style='color:#b71c1c;margin:0 0 20px;'>முகம் கண்டறியப்பட்டது — நெல் இலை அல்ல!</h3><p style='color:#555;font-size:1rem;line-height:1.8;'>❌ Please show a <b>GREEN PADDY LEAF</b> only.<br><b>பச்சை நெல் இலையை மட்டும்</b> காட்டுங்கள்.</p><div style='background:#ffcdd2;border-radius:12px;padding:15px;margin-top:20px;font-size:0.88rem;color:#b71c1c;'>💡 Place leaf on table → Camera pointing DOWN → No face → Capture</div></div>", unsafe_allow_html=True)

        elif result == "not_leaf":
            st.markdown("<div style='background:#fff3e0;border:3px solid #e65100;border-radius:20px;padding:35px;text-align:center;margin:20px 0;'><div style='font-size:5rem;'>⚠️</div><h2 style='color:#e65100;margin:12px 0 6px;'>Not a Paddy Leaf!</h2><h3 style='color:#bf360c;margin:0 0 20px;'>சரியான நெல் இலை இல்லை!</h3><p style='color:#555;font-size:1rem;line-height:1.8;'>❌ Upload a <b>clear green paddy leaf image</b>.<br><b>தெளிவான பச்சை நெல் இலை படம்</b> பதிவேற்றவும்.</p></div>", unsafe_allow_html=True)

        else:
            img_arr = np.array(img.resize((224,224)))/255.0
            img_arr = np.expand_dims(img_arr, axis=0)
            with st.spinner("🔬 Analyzing paddy leaf..."):
                preds      = model.predict(img_arr, verbose=0)
                confidence = float(np.max(preds))*100
                pred_idx   = int(np.argmax(preds))
                pred_class = idx_to_class[pred_idx]

            info = disease_db.get(pred_class, disease_db["healthy"])
            save_history(info["display"], confidence, info["severity"])

            conf_color = "#2e7d32" if confidence>=80 else "#f57c00" if confidence>=60 else "#c62828"
            conf_emoji = "🟢" if confidence>=80 else "🟡" if confidence>=60 else "🔴"

            st.markdown("---")
            st.markdown("## 🔬 Detection Result / கண்டறிதல் முடிவு")

            cr1,cr2 = st.columns(2)
            with cr1:
                st.image(img, caption="Analyzed Leaf", use_column_width=True)
            with cr2:
                bg_s = "#e8f5e9" if pred_class=="healthy" else "#fff3e0"
                st.markdown(f"<div style='background:{bg_s};border:2px solid {info['color']};border-radius:15px;padding:25px;text-align:center;'><div style='font-size:3rem;margin-bottom:10px;'>{info['icon']}</div><h3 style='color:{info['color']};margin:0 0 5px;'>{info['tamil_name']}</h3><h4 style='color:#555;margin:0 0 15px;'>{info['display']}</h4><hr style='border-color:{info['color']}44;'><div style='font-size:0.85rem;color:#666;margin:10px 0 5px;'>Confidence / நம்பகத்தன்மை</div><div style='color:{conf_color};font-size:2rem;font-weight:700;'>{conf_emoji} {confidence:.1f}%</div><div style='margin-top:8px;font-size:0.85rem;color:#666;'>Severity: <b>{info['severity']}</b></div></div>", unsafe_allow_html=True)
                st.progress(int(confidence))
                if confidence < 65:
                    st.warning("⚠️ Low confidence. Use clearer image.")

            st.markdown("---")
            voice_section(pred_class)
            st.markdown("---")

            rt1,rt2,rt3 = st.tabs(["🔍 Diagnosis","💊 Treatment","📊 Analysis"])

            with rt1:
                st.markdown(f"### {info['icon']} Diagnosis / கண்டறிதல்")
                ce,ct = st.columns(2)
                with ce:
                    st.markdown("**🇬🇧 English**")
                    st.info(info["cause_en"])
                    st.markdown(f"**Severity:** `{info['severity']}`")
                with ct:
                    st.markdown("**🇮🇳 தமிழ்**")
                    st.info(info["cause_ta"])
                    sev_ta = {"None":"இல்லை","Moderate":"மிதமான","High":"அதிகமான"}
                    st.markdown(f"**தீவிரம்:** `{sev_ta.get(info['severity'],'')}`")

            with rt2:
                st.markdown("### 💊 Treatment / சிகிச்சை")
                steps  = info["treatment_ta"] if lang=="தமிழ்" else info["treatment_en"]
                colors = ["#1a5c2a","#2d8a4e","#3daa63","#5cb87a"]
                for i,step in enumerate(steps):
                    st.markdown(f"<div class='treatment-box' style='border-left:5px solid {colors[i%4]};'><span style='background:{colors[i%4]};color:white;border-radius:50%;padding:3px 10px;font-weight:700;'>{i+1}</span><span style='margin-left:12px;color:#333;'>{step}</span></div>", unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("### 🛡️ Prevention / தடுப்பு")
                pp1,pp2 = st.columns(2)
                with pp1: st.success(f"🇬🇧 {info['prevention_en']}")
                with pp2: st.success(f"🇮🇳 {info['prevention_ta']}")

            with rt3:
                st.markdown("### 📊 Disease Probabilities")
                for i in range(len(idx_to_class)):
                    cls  = idx_to_class[i]
                    prob = float(preds[0][i])
                    d    = disease_db.get(cls,{})
                    cn,cb,cp = st.columns([1.5,3,0.8])
                    with cn: st.markdown(f"<span style='color:{d.get('color','#333')};font-weight:600;'>{d.get('icon','')} {cls}</span>", unsafe_allow_html=True)
                    with cb: st.progress(prob)
                    with cp: st.markdown(f"<b style='color:{d.get('color','#333')};'>{prob*100:.1f}%</b>", unsafe_allow_html=True)
                m1,m2,m3 = st.columns(3)
                for col,(val,label) in zip([m1,m2,m3],[(f"{confidence:.0f}%","Confidence"),(info["severity"],"Severity"),("✅" if pred_class=="healthy" else "⚠️","Status")]):
                    with col: st.markdown(f"<div class='metric-box'><div class='metric-number' style='color:{info['color']};'>{val}</div><div class='metric-label'>{label}</div></div>", unsafe_allow_html=True)

            st.markdown("---")
            reminder_section(pred_class, info["display"])
            st.markdown("---")
            dosage_section(pred_class, key_prefix="detection")

    else:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 🌿 Detectable Diseases / கண்டறியக்கூடிய நோய்கள்")
        cols = st.columns(3)
        for i,(key,info) in enumerate(disease_db.items()):
            with cols[i]:
                st.markdown(f"<div class='disease-card' style='background:{info['bg']};border-top:5px solid {info['color']};'><div style='font-size:2.5rem;text-align:center;margin-bottom:10px;'>{info['icon']}</div><h4 style='color:{info['color']};text-align:center;margin:0 0 5px;'>{info['display']}</h4><p style='text-align:center;color:#666;font-size:0.85rem;margin:0 0 10px;'>{info['tamil_name']}</p><hr style='border-color:{info['color']}33;'><p style='font-size:0.78rem;color:#777;text-align:center;'>{info['cause_en'][:65]}...</p><div style='text-align:center;margin-top:8px;'><span style='background:{info['color']};color:white;padding:3px 12px;border-radius:12px;font-size:0.75rem;'>{info['severity']} Risk</span></div></div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# TAB 2 — Reminders & History
# ══════════════════════════════════════════════════════════
with main_tab2:
    st.markdown("## ⏰ Reminders & History")
    ht1,ht2 = st.tabs(["📋 Detection History","⏰ Saved Reminders"])

    with ht1:
        history_section()

    with ht2:
        reminders = load_reminders()
        today     = datetime.now().date()
        if not reminders:
            st.info("No reminders saved yet. Scan a leaf and set a reminder!")
        else:
            overdue  = [r for r in reminders if (datetime.strptime(r["spray_date"],"%Y-%m-%d").date()-today).days < 0]
            due_soon = [r for r in reminders if 0<=(datetime.strptime(r["spray_date"],"%Y-%m-%d").date()-today).days<=3]
            if overdue:  st.error(f"⚠️ {len(overdue)} reminder(s) are OVERDUE!")
            if due_soon: st.warning(f"🔔 {len(due_soon)} reminder(s) due within 3 days!")
            for r in reversed(reminders):
                spray_d   = datetime.strptime(r["spray_date"],"%Y-%m-%d").date()
                days_left = (spray_d-today).days
                if days_left < 0:   color="#b71c1c"; sl="⚠️ Overdue!"
                elif days_left == 0: color="#2e7d32"; sl="🔔 Today!"
                elif days_left <= 3: color="#f57f17"; sl=f"🔔 {days_left} days"
                else:                color="#1565c0"; sl=f"📅 {days_left} days"
                st.markdown(f"<div style='background:white;border-radius:15px;padding:15px 20px;margin:8px 0;border-left:5px solid {color};box-shadow:0 2px 8px rgba(0,0,0,0.08);'><div style='display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;'><div><b style='color:#333;font-size:1rem;'>👨‍🌾 {r['farmer_name']}</b><br><span style='color:#e65100;font-size:0.85rem;'>🌾 {r['disease']}</span><br><span style='color:#555;font-size:0.82rem;'>💊 {r['medicine']} → 📅 {r['spray_date']}</span></div><span style='color:{color};font-weight:700;font-size:0.9rem;'>{sl}</span></div></div>", unsafe_allow_html=True)
            if st.button("🗑️ Clear All Reminders", type="secondary", key="clear_reminders"):
                if os.path.exists(REMINDER_FILE):
                    os.remove(REMINDER_FILE)
                    st.success("Cleared!")
                    st.rerun()

# ══════════════════════════════════════════════════════════
# TAB 3 — Dosage Calculator
# ══════════════════════════════════════════════════════════
with main_tab3:
    st.markdown("## 🧮 Pesticide Dosage Calculator")
    st.markdown("Calculate exact medicine quantity for any field size.")
    sel = st.selectbox("Select Disease", ["Brown Spot Disease","Leaf Blast Disease"])
    pred_calc = "brown_spot" if "Brown" in sel else "leaf_blast"
    dosage_section(pred_calc, key_prefix="calculator")

# ── Footer ─────────────────────────────────────────────────
st.markdown("""
<div class='footer'>
    <div style='font-size:1.5rem;margin-bottom:8px;'>🌾</div>
    <div style='font-weight:600;font-size:1rem;margin-bottom:5px;'>Paddy Leaf Disease Detection System</div>
    <div style='color:#c8f0d4;font-size:0.82rem;margin-bottom:8px;'>நெல் இலை நோய் கண்டறிதல் அமைப்பு | Tamil Nadu Agriculture</div>
    <div style='color:#a5d6b0;font-size:0.75rem;'>MobileNetV2 + CNN · TensorFlow · Streamlit · gTTS · Helping farmers 🌱</div>
</div>
""", unsafe_allow_html=True)