from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import datetime
import io
import base64
import json
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)
CORS(app)

# ==========================================
# 1. SETUP & TRAINING THE BRAIN 🧠
# ==========================================
print("⏳ Loading Data & Training Model...")

# Load the "Brain" (Festival List)
try:
    with open('festivals.json', 'r') as f:
        festival_map = json.load(f)
    print("✅ Festival Calendar Loaded")
except FileNotFoundError:
    print("⚠️ Warning: 'festivals.json' not found. Creating empty map.")
    festival_map = {}

# Load the Behavior Data
try:
    df = pd.read_csv("crowd_data.csv")
except FileNotFoundError:
    print("❌ ERROR: 'crowd_data.csv' not found. Run prepare_data.py first!")
    exit()

# --- Preprocessing & Cleaning 🧹 ---
# STRICT MAPPING: Force the AI to learn this specific order
crowd_map = {
    "Very Low": 0, 
    "Low": 1, 
    "Moderate": 2, 
    "High": 3, 
    "Very High": 4
}
# Reverse map for when we need to turn numbers back into text
inv_crowd_map = {v: k for k, v in crowd_map.items()}

# Filter: Only keep rows where crowd_level is valid
df = df[df['crowd_level'].isin(crowd_map.keys())]
print(f"✅ Data Cleaned. Training on {len(df)} valid rows.")

# Encoders for inputs
le_place = LabelEncoder()
le_day = LabelEncoder()
le_slot = LabelEncoder()

df["place_enc"] = le_place.fit_transform(df["place"])
df["day_enc"] = le_day.fit_transform(df["day"]) 
df["slot_enc"] = le_slot.fit_transform(df["slot"])

# Target: Use our strict map
df["crowd_enc"] = df["crowd_level"].map(crowd_map)

# --- Training ---
X = df[["place_enc", "day_enc", "slot_enc"]]
y = df["crowd_enc"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
print("✅ Model Trained on Fixed Architecture!")

# ==========================================
# 2. CONFIGURATION & HELPERS
# ==========================================

coord_map = {
    "Nasik Road Railway Station": [19.9546, 73.7920],
    "Dwarka": [19.9880, 73.7970],
    "Tapovan": [20.0150, 73.8050],
    "Shalimar": [20.0030, 73.7880],
    "Panchvati": [20.0090, 73.7920],
    "Ravivar": [20.0040, 73.7900],
    "Kalaram Mandir": [20.0085, 73.7950],
    "Nimani": [20.0120, 73.7910],
    "Mumbai Naka": [19.9920, 73.7780],
    "Gangaapur Road": [20.0200, 73.7500],
    "Ashok Stambh": [20.0060, 73.7840],
    "Adgaon Naka": [20.0500, 73.8300],
    "CBS": [20.0025, 73.7821],
    "Trimbakeshwar Road": [19.9500, 73.6000],
    "Trimbakeshwar": [19.9371, 73.5359],
    "Ramkund": [20.0095, 73.7915],
    "Other": [20.0000, 73.7800]
}

manual_overrides = {}

def get_effective_day(date_str):
    if date_str in festival_map:
        return festival_map[date_str]
    dt = pd.to_datetime(date_str)
    return dt.strftime("%A")

def get_slot(h):
    if 0 <= h < 3: return "00-03"
    elif 3 <= h < 6: return "03-06"
    elif 6 <= h < 9: return "06-09"
    elif 9 <= h < 12: return "09-12"
    elif 12 <= h < 15: return "12-15"
    elif 15 <= h < 18: return "15-18"
    elif 18 <= h < 21: return "18-21"
    else: return "21-24"

# ==========================================
# 3. API ROUTES
# ==========================================

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    date_str = data.get('date')
    time_int = int(data.get('time', 10))
    
    effective_day = get_effective_day(date_str)
    slot = get_slot(time_int)
    
    results = []
    
    try:
        d_val = le_day.transform([effective_day])[0]
        s_val = le_slot.transform([slot])[0]
    except ValueError:
        d_val, s_val = 0, 0

    for place in le_place.classes_:
        if place not in coord_map: continue

        key = f"{date_str}_{time_int}_{place}"
        
        if key in manual_overrides:
            crowd = manual_overrides[key]
            source = "Admin Override 🛡️"
        else:
            p_val = le_place.transform([place])[0]
            pred_idx = int(model.predict([[p_val, d_val, s_val]])[0])
            crowd = inv_crowd_map[pred_idx]
            source = f"AI ({effective_day})"

        results.append({
            "name": place,
            "coords": coord_map[place],
            "crowd": crowd,
            "source": source
        })

    return jsonify({"results": results})

@app.route('/get_graph', methods=['POST'])
def get_graph():
    data = request.json
    date_str = data.get('date')
    place = data.get('place')
    
    effective_day = get_effective_day(date_str)
    
    if place not in le_place.classes_:
        return jsonify({"error": "Place not found"})

    hours = list(range(24))
    levels = []
    
    p_val = le_place.transform([place])[0]
    try:
        d_val = le_day.transform([effective_day])[0]
    except:
        d_val = 0

    for h in hours:
        key = f"{date_str}_{h}_{place}"
        
        if key in manual_overrides:
            val_str = manual_overrides[key]
            # Use our dictionary to get the number
            val = crowd_map.get(val_str, 2)
        else:
            slot = get_slot(h)
            try:
                s_val = le_slot.transform([slot])[0]
                val = int(model.predict([[p_val, d_val, s_val]])[0])
            except:
                val = 1 
        levels.append(val)

    # --- Plotting ---
    plt.figure(figsize=(7, 3.5))
    ax = plt.gca()
    
    plt.title(f"{place}\n({effective_day})", fontsize=12, fontweight='bold', color='#333')
    
    plt.plot(hours, levels, color='#FF9F1C', linewidth=2.5, marker='o')
    plt.fill_between(hours, levels, color='#FF9F1C', alpha=0.1)
    
    # ⚠️ FORCE Y-AXIS ORDER
    # This ensures Very Low is at bottom (0) and Very High is at top (4)
    y_ticks = [0, 1, 2, 3, 4]
    y_labels = ["Very Low", "Low", "Moderate", "High", "Very High"]
    plt.yticks(y_ticks, y_labels, fontsize=8)
    
    plt.ylim(-0.5, 4.5) # Add some padding top/bottom
    plt.xticks([0, 6, 12, 18, 23], ['00:00', '06:00', '12:00', '18:00', '23:00'], fontsize=8)
    plt.grid(True, axis='y', linestyle=':', alpha=0.6)
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100)
    img.seek(0)
    plt.close()
    
    return jsonify({"image": base64.b64encode(img.getvalue()).decode()})

# ... (Admin routes remain the same) ...
@app.route('/admin_update', methods=['POST'])
def admin_update():
    data = request.json
    key = f"{data['date']}_{int(data['time'])}_{data['place']}"
    manual_overrides[key] = data['level']
    return jsonify({"status": "success"})

@app.route('/get_overrides', methods=['GET'])
def get_overrides():
    lst = []
    for k, v in manual_overrides.items():
        parts = k.split('_')
        lst.append({"key": k, "date": parts[0], "time": parts[1], "place": parts[2], "level": v})
    return jsonify(lst)

@app.route('/delete_override', methods=['POST'])
def delete_override():
    key = request.json.get('key')
    if key in manual_overrides:
        del manual_overrides[key]
    return jsonify({"status": "success"})


# --- FESTIVAL MANAGEMENT ENDPOINTS ---

@app.route('/get_festivals', methods=['GET'])
def get_festivals():
    return jsonify(festival_map)

@app.route('/add_festival', methods=['POST'])
def add_festival():
    data = request.json
    date_str = data.get('date')
    name = data.get('name')
    
    if not date_str or not name:
        return jsonify({"status": "error", "message": "Missing date or name"})
    
    # Update Memory
    festival_map[date_str] = name
    
    # Save to File
    try:
        with open('festivals.json', 'w') as f:
            json.dump(festival_map, f, indent=4)
        return jsonify({"status": "success", "message": f"Added {name}"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route('/delete_festival', methods=['POST'])
def delete_festival():
    date_str = request.json.get('date')
    
    if date_str in festival_map:
        del festival_map[date_str]
        # Save change to file
        with open('festivals.json', 'w') as f:
            json.dump(festival_map, f, indent=4)
        return jsonify({"status": "success", "message": "Deleted"})
    
    return jsonify({"status": "error", "message": "Date not found"})

if __name__ == '__main__':
    app.run()