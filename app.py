import streamlit as st
import requests
import torch
import os
import random
import matplotlib.pyplot as plt
import pickle

# ----------- API ve Sabitler -----------
API_KEY = "02617bbd772a89c9d5de305a31c80775"
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------- Hava Durumu Fonksiyonu --------
def get_weather(api_key, lat, lon):
    url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={api_key}&lang=tr"
    response = requests.get(url)
    data = response.json()

    main_weather = data["weather"][0]["main"]
    temp_kelvin = data["main"]["temp"]
    temp_celsius = temp_kelvin - 273.15

    if main_weather == "Clouds":
        if temp_celsius < 18:
            return "Bulutlu Soğuk"
        else:
            return "Bulutlu Sıcak"
    elif main_weather == "Rain":
        return "Yağmurlu"
    elif main_weather == "Snow":
        return "Karlı"
    elif main_weather == "Clear":
        return "Güneşli"
    else:
        return main_weather

# ---------- Görsel Seçme Kuralları ----------
def select_images_by_weather(weather_type, data_dir):
    categories = {
        "aksesuar": 2,
        "alt_giyim": 1,
        "ayakkabi": 1,
        "ust_giyim": 1 if weather_type in ["Güneşli", "Bulutlu Sıcak"] else 2
    }

    exclude_classes = {
        "Güneşli": ["ceket", "bot", "kazak"],
        "Karlı": ["sort", "sandalet", "tshirt", "etek"],
        "Yağmurlu": ["gözlük", "sort", "tshirt", "sandalet"],
        "Bulutlu Soğuk": ["sort", "tshirt", "sandalet", "etek"],
        "Bulutlu Sıcak": ["ceket", "kazak", "bot"]
    }

    selected_images = []
    exclude = exclude_classes.get(weather_type, [])

    for category, count in categories.items():
        category_path = os.path.join(data_dir, category)
        if not os.path.exists(category_path):
            continue

        class_folders = os.listdir(category_path)
        # Filtrele hariç tutulan sınıfları
        filtered_classes = [cls for cls in class_folders if cls.lower() not in exclude]

        # Eğer ust_giyim kategorisi ve hava karlı, yağmurlu ya da bulutlu soğuk ise kesinlikle ceket seç
        if category == "ust_giyim" and weather_type in ["Karlı", "Yağmurlu", "Bulutlu Soğuk"]:
            if "ceket" in class_folders:
                ceket_path = os.path.join(category_path, "ceket")
                ceket_images = os.listdir(ceket_path)
                if ceket_images:
                    selected = os.path.join(ceket_path, random.choice(ceket_images))
                    selected_images.append((category, "ceket", selected))
                    if count > 1:
                        remaining_count = count - 1
                        other_classes = [cls for cls in filtered_classes if cls.lower() != "ceket"]
                        if len(other_classes) < remaining_count:
                            chosen_classes = other_classes
                        else:
                            chosen_classes = random.sample(other_classes, remaining_count)
                        for cls in chosen_classes:
                            cls_path = os.path.join(category_path, cls)
                            cls_images = os.listdir(cls_path)
                            if cls_images:
                                selected = os.path.join(cls_path, random.choice(cls_images))
                                selected_images.append((category, cls, selected))
                    continue
            else:
                # Ceket yoksa normal seç
                if len(filtered_classes) < count:
                    chosen_classes = filtered_classes
                else:
                    chosen_classes = random.sample(filtered_classes, count)
                for cls in chosen_classes:
                    cls_path = os.path.join(category_path, cls)
                    cls_images = os.listdir(cls_path)
                    if cls_images:
                        selected = os.path.join(cls_path, random.choice(cls_images))
                        selected_images.append((category, cls, selected))
            continue

        # Diğer kategoriler ve durumlar için normal seçim
        if len(filtered_classes) < count:
            chosen_classes = filtered_classes
        else:
            chosen_classes = random.sample(filtered_classes, count)

        for cls in chosen_classes:
            cls_path = os.path.join(category_path, cls)
            cls_images = os.listdir(cls_path)
            if cls_images:
                selected = os.path.join(cls_path, random.choice(cls_images))
                selected_images.append((category, cls, selected))

    return selected_images

# --------- Streamlit Arayüz ---------

st.set_page_config(page_title="Akıllı Kombin Önerici", layout="wide")
st.title("👕 Akıllı Kombin Önerici")

# session_state'de gender yoksa başlat
if "gender" not in st.session_state:
    st.session_state["gender"] = None

st.markdown("### Cinsiyet Seçiniz")
col1, col2 = st.columns(2)
with col1:
    if st.button("Erkek"):
        st.session_state["gender"] = "erkek"
with col2:
    if st.button("Kadın"):
        st.session_state["gender"] = "kadin"

# Cinsiyet seçilmemişse uyar ve durdur
if st.session_state["gender"] is None:
    st.warning("Lütfen önce cinsiyet seçiniz (Erkek veya Kadın).")
    st.stop()

# Cinsiyete göre dataset ve dosya yolları ayarla
if st.session_state["gender"] == "erkek":
    DATA_DIR = "./dataset"
    MODEL_PATH = "best_model.pth"
    METRICS_PATH = "metrics.pkl"
    CONF_MATRIX_IMG = "confusion_matrix.png"
elif st.session_state["gender"] == "kadin":
    DATA_DIR = "./datasetk"
    MODEL_PATH = "best_modelk.pth"
    METRICS_PATH = "metricsk.pkl"
    CONF_MATRIX_IMG = "confusion_matrixk.png"

# Enlem ve Boylam girişi
lat = st.number_input("Enlem (Latitude)", value=38.0, format="%.6f")
lon = st.number_input("Boylam (Longitude)", value=38.0, format="%.6f")

if st.button("Hava Durumuna Göre Kombin Öner"):
    weather = get_weather(API_KEY, lat, lon)
    st.subheader(f"📡 Algılanan Hava Durumu: {weather}")

    imgs = select_images_by_weather(weather, DATA_DIR)

    st.markdown("### 👗 Önerilen Kombin")
    if imgs:
        cols = st.columns(len(imgs))
        for idx, (cat, cls, img_path) in enumerate(imgs):
            with cols[idx]:
                st.image(img_path, caption=f"{cat.title()} - {cls.title()}", use_container_width=True)
    else:
        st.warning("Bu hava durumu için uygun kombin bulunamadı.")

# ---------- Eğitim Süreci Grafiklerini Göster ---------
st.markdown("## 📊 Eğitim Süreci Grafikleri")

try:
    with open(METRICS_PATH, "rb") as f:
        metrics = pickle.load(f)

    losses = metrics.get("loss_list", [])
    train_acc = metrics.get("train_acc_list", [])
    val_acc = metrics.get("val_acc_list", [])
    class_acc = metrics.get("class_accuracy", {})

    # Epoch bazlı doğruluk ve kayıp
    fig1, ax1 = plt.subplots()
    if train_acc:
        ax1.plot(train_acc, label="Train Accuracy")
    if val_acc:
        ax1.plot(val_acc, label="Validation Accuracy")
    if losses:
        ax1.plot(losses, label="Loss")
    ax1.set_title("Eğitim Süreci")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Değer")
    ax1.legend()
    st.pyplot(fig1)

    # Confusion Matrix
    st.markdown("### 🎯 Confusion Matrix")
    if os.path.exists(CONF_MATRIX_IMG):
        st.image(CONF_MATRIX_IMG, caption="Modelin Sınıflandırma Başarımı")
    else:
        st.warning("Confusion matrix görseli bulunamadı.")

    # Class accuracy bar chart
    st.markdown("### 📌 Sınıf Bazlı Doğruluk")
    if class_acc:
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.bar(class_acc.keys(), class_acc.values(), color='skyblue')
        ax2.set_ylabel("Doğruluk (%)")
        ax2.set_title("Her Sınıf İçin Doğruluk")
        ax2.set_xticks(range(len(class_acc)))
        ax2.set_xticklabels(class_acc.keys(), rotation=45, ha="right")
        st.pyplot(fig2)

except Exception as e:
    st.error(f"Grafikleri veya verileri yüklerken bir hata oluştu: {e}")
