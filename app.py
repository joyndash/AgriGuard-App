import streamlit as st
import joblib
import numpy as np
import tensorflow as tf
from PIL import Image
import json
import os
import hashlib

# =============================
# Admin Credentials (hardcoded)
# =============================
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"

# =============================
# Helper Functions
# =============================
def make_hash(password):
    return hashlib.sha256(password.encode()).hexdigest()

def save_users(users):
    with open("users.json", "w") as f:
        json.dump(users, f, indent=4)

def load_users():
    if os.path.exists("users.json"):
        with open("users.json", "r") as f:
            return json.load(f)
    return {}

def check_user(username, password):
    if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
        return {"role": "admin", "status": "active"}
    users = load_users()
    if username in users:
        user_data = users[username]
        if isinstance(user_data, dict):
            if user_data["password"] == make_hash(password) and user_data["status"] == "active":
                return user_data
        else:
            if user_data == make_hash(password):
                users[username] = {
                    "password": user_data,
                    "role": "user",
                    "status": "active"
                }
                save_users(users)
                return users[username]
    return None

def create_user(username, password, role="user"):
    users = load_users()
    if username in users or username == ADMIN_USERNAME:
        return False
    users[username] = {
        "password": make_hash(password),
        "role": role,
        "status": "active"
    }
    save_users(users)
    return True

def update_user_status(username, new_status):
    users = load_users()
    if username in users:
        users[username]["status"] = new_status
        save_users(users)
        return True
    return False

def delete_user(username):
    users = load_users()
    if username in users:
        del users[username]
        save_users(users)
        return True
    return False

# =============================
# Load ML Models
# =============================
crop_model = joblib.load('models/crop_recommendation_model.pkl')
weather_model = joblib.load('models/weather_risk_model.pkl')
disease_model = tf.keras.models.load_model('models/disease_classifier_model.h5', compile=False)
pest_model = tf.keras.models.load_model('models/pest_classifier_model.h5', compile=False)

class_names_disease = [
    'Apple - Apple Scab', 'Apple - Black Rot', 'Apple - Cedar Apple Rust', 'Apple - Healthy',
    'Blueberry - Healthy', 'Cherry - Healthy', 'Cherry - Powdery Mildew',
    'Corn - Cercospora Leaf Spot', 'Corn - Common Rust', 'Corn - Healthy', 'Corn - Northern Leaf Blight',
    'Grape - Black Rot', 'Grape - Esca (Black Measles)'
]
class_names_pests = [
    'Ants', 'Bees', 'Beetle', 'Caterpillar', 'Earthworms', 'Earwig',
    'Grasshopper', 'Moth', 'Slug', 'Snail', 'Wasp', 'Weevil'
]

# =============================
# Session State Defaults
# =============================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "role" not in st.session_state:
    st.session_state.role = "user"
if "page" not in st.session_state:
    st.session_state.page = "Login"

# =============================
# Sidebar Menu
# =============================
if not st.session_state.logged_in:
    menu = ["Login", "Sign Up"]
else:
    if st.session_state.role == "admin":
        menu = ["App", "Admin Panel", "Logout"]
    else:
        menu = ["App", "Logout"]

choice = st.sidebar.selectbox("Menu", menu, index=menu.index(st.session_state.page))

# =============================
# Login Page
# =============================
if choice == "Login":
    st.subheader("Login to AgriGuard")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        user = check_user(username, password)
        if user:
            st.session_state.logged_in = True
            st.session_state.username = username
            st.session_state.role = user["role"]
            st.session_state.page = "App"
            st.success(f"✅ Welcome, {username} ({user['role']})!")
            st.rerun()
        else:
            st.error("❌ Invalid credentials or account disabled.")

# =============================
# Sign Up Page
# =============================
elif choice == "Sign Up":
    st.subheader("Create a New Account")
    new_user = st.text_input("Username")
    new_pass = st.text_input("Password", type="password")
    if st.button("Sign Up"):
        if create_user(new_user, new_pass):
            st.success("✅ Account created successfully! Please login.")
            st.session_state.page = "Login"
            st.rerun()
        else:
            st.error("⚠️ Username already exists or reserved for admin.")

# =============================
# App Page
# =============================
elif choice == "App":
    if not st.session_state.logged_in:
        st.warning("⚠️ Please login first.")
    else:
        st.title(f"AgriGuard 🌾 - Logged in as {st.session_state.username} ({st.session_state.role})")

        tab1, tab2, tab3, tab4 = st.tabs(
            ["🌱 Crop Recommendation", "🌤️ Weather Risk", "🍃 Disease Detection", "🪲 Pest Detection"]
        )

        with tab1:
            st.header("Crop Recommendation")
            n = st.number_input("Nitrogen (N)", 0, 150, 50)
            p = st.number_input("Phosphorus (P)", 0, 150, 50)
            k = st.number_input("Potassium (K)", 0, 150, 50)
            temp = st.number_input("Temperature (°C)", 10.0, 50.0, 25.0)
            humidity = st.number_input("Humidity (0-1)", 0.0, 1.0, 0.5)
            ph = st.number_input("pH Value", 3.0, 10.0, 6.5)
            rainfall = st.number_input("Rainfall (mm)", 0.0, 300.0, 100.0)

            if st.button("Predict Crop"):
                features = np.array([[n, p, k, temp, humidity, ph, rainfall]])
                result = crop_model.predict(features)[0]
                st.success(f"✅ Recommended Crop: {result}")

        with tab2:
            st.header("Weather Risk Prediction")
            temp = st.number_input("Temperature (°C)", 10.0, 50.0, 25.0, key="weather_temp")
            humidity = st.number_input("Humidity (0-1)", 0.0, 1.0, 0.5, key="weather_humidity")
            pressure = st.number_input("Pressure (millibars)", 900, 1100, 1013, key="pressure")
            if st.button("Predict Risk"):
                features = np.array([[temp, humidity, pressure]])
                prediction = weather_model.predict(features)[0]
                st.success("🚨 High Risk!" if prediction else "✅ Low Risk.")

        with tab3:
            st.header("Disease Detection")
            uploaded_file = st.file_uploader("Upload Leaf Image", type=['jpg', 'png'])
            if uploaded_file:
                img = Image.open(uploaded_file).resize((128, 128))
                img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
                prediction = disease_model.predict(img_array)
                label = np.argmax(prediction)
                st.success(f"🟢 Disease Detected: {class_names_disease[label]}")

        with tab4:
            st.header("Pest Detection")
            uploaded_file = st.file_uploader("Upload Pest Image", type=['jpg', 'png'], key="pest_upload")
            if uploaded_file:
                img = Image.open(uploaded_file).resize((128, 128))
                img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
                prediction = pest_model.predict(img_array)
                label = np.argmax(prediction)
                st.success(f"🟢 Pest Detected: {class_names_pests[label]}")

# =============================
# Admin Panel with Table
# =============================
elif choice == "Admin Panel":
    if st.session_state.role != "admin":
        st.error("❌ Access Denied: Only Admins can view this section.")
    else:
        st.title("👨‍💼 Admin Panel - User Management")
        users = load_users()
        if not users:
            st.info("No users registered yet.")
        else:
            st.write("### Registered Users")
            for uname, udata in users.items():
                cols = st.columns([2, 1, 1, 1, 1])
                cols[0].write(f"**{uname}** | Role: {udata['role']} | Status: {udata['status']}")
                if cols[1].button("Disable", key=f"disable_{uname}"):
                    update_user_status(uname, "disabled")
                    st.rerun()
                if cols[2].button("Activate", key=f"activate_{uname}"):
                    update_user_status(uname, "active")
                    st.rerun()
                if cols[3].button("Delete", key=f"delete_{uname}"):
                    delete_user(uname)
                    st.rerun()

# =============================
# Logout
# =============================
elif choice == "Logout":
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.role = "user"
    st.session_state.page = "Login"
    st.success("👋 Logged out successfully.")
    st.rerun()
