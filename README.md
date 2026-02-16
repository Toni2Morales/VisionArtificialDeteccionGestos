# 🖐️ Real-Time Hand Gesture Recognition System

Sistema profesional de reconocimiento de gestos de mano en tiempo real utilizando:

- MediaPipe (Tasks API moderna)
- OpenCV
- Scikit-learn
- Python + UV (gestión de dependencias)

---

## 🚀 Descripción

Este proyecto implementa un sistema avanzado de visión por computador que:

1. Detecta la mano en tiempo real usando MediaPipe Tasks API.
2. Extrae 21 landmarks (63 características: x, y, z).
3. Entrena un clasificador propio (RandomForest).
4. Predice el gesto en tiempo real desde la cámara.

El modelo es entrenado con datos propios recolectados por el usuario.

---

## 🧠 Arquitectura
Webcam
↓
MediaPipe HandLandmarker (.task)
↓
21 landmarks (x, y, z)
↓
Clasificador RandomForest entrenado
↓
Predicción del gesto en tiempo real


---

## ⚙️ Instalación


```bash
pip install uv
```

### 1️⃣ Crear entorno con UV y descargar el modelo hand_landmarker.task

```bash
uv sync
```

[hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)

### 📊 Paso 1 — Crear Dataset

Ejecutar:

```bash
uv run python collect_data.py
```

1. Introducir número de gesto (ej: 0)

2. Mantener el gesto durante 20–30 segundos

3. Pulsar q

4. Repetir para cada gesto

Se generarán archivos:

gesture_0.csv
gesture_1.csv
...

### 🧠 Paso 2 — Entrenar Modelo

```bash
uv run python train_model.py
```

### 🎥 Paso 3 — Ejecutar Sistema en Tiempo Real


```bash
uv run python main.py
```

El sistema:

* Detecta la mano

* Extrae landmarks

* Predice el gesto

* Muestra el número en pantalla

Presiona `q` para salir.

### 📈 Tecnologías Utilizadas

* Python 3.10/3.11

* MediaPipe Tasks API (HandLandmarker)

* OpenCV

* Scikit-learn (RandomForestClassifier)

* Joblib (serialización del modelo)

* UV (gestión de entorno virtual)

### 📌 Requisitos

* Webcam

* Windows 10/11

* Python 3.10+ recomendado