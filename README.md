# 👗 AI Stilim: Yapay Zeka Destekli Kişiselleştirilmiş Moda Asistanı

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA_CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Flutter](https://img.shields.io/badge/Flutter-02569B?style=for-the-badge&logo=flutter&logoColor=white)

AI Stilim, derin öğrenme tabanlı ve çift model mimarisine sahip (erkek/kadın) bir moda asistanıdır. Kullanıcının gardırobunu analiz eder ve OpenWeather API üzerinden gelen anlık hava durumu 
verilerine göre en uygun kombinleri önerir.

##  Yüksek Performanslı Eğitim (CUDA & GPU)

Bu projenin eğitim süreci, hesaplama gücünü maksimize etmek için **NVIDIA CUDA** çekirdekleri kullanılarak GPU üzerinde gerçekleştirilmiştir. 

- **Donanım:** NVIDIA GeForce RTX 4050 GPU.
- **Performans:** CUDA desteği sayesinde model eğitim süreleri CPU tabanlı eğitime göre yaklaşık **10-15 kat hızlandırılmış**, bu da daha karmaşık hiperparametrelerin
- test edilmesine olanak sağlamıştır.
- **Kütüphaneler:** TensorFlow/Keras ile entegre CUDA Toolkit ve cuDNN kütüphaneleri kullanılmıştır.

## Öne Çıkan Özellikler

- **Çift Model Mimarisi:** Erkek ve kadın kıyafetleri için optimize edilmiş iki ayrı CNN modeli.
- **Hava Durumu Entegrasyonu:** Hava durumuna göre (yağmurlu, güneşli, karlı vb.) akıllı filtreleme.
- **Akıllı Sınıflandırma:** Kaggle veri setleri üzerinde eğitilmiş, yüksek doğruluklu nesne tanıma.

## 🛠️ Teknik Detaylar

- **Model:** Convolutional Neural Networks (CNN).
- **Optimizasyon:** Adam Optimizer ve Dropout katmanları ile aşırı öğrenme (overfitting) engellenmiştir.
- **Mobil:** Projenin son kullanıcı tarafı Flutter ile geliştirilmeye devam etmektedir.

## 📂 Dosya Yapısı
├── models/             # CUDA ile eğitilmiş .h5 modelleri
├── data/               # Veri seti işleme scriptleri
├── scripts/            # Sınıflandırma ve öneri algoritması
└── README.md           # Proje dökümantasyonu

## 👨‍💻 Geliştirici
**Mervan DİLLİ** - Yazılım Mühendisliği Öğrencisi | Muş Alparslan Üniversitesi
