# SDN-ML-Security – Network Attack Detection using XGBoost

## 📌 Overview

This project is an Machine Learning-based network security component for an SDN (Software Defined Networking) environment.

The ML model analyzes network flow features and classifies the traffic into different categories such as:

- NORMAL
- DDOS
- DOS
- PROBE
- BFA
- WEB-ATTACK
- BOTNET
- U2R

The project uses the **InSDN dataset** and an **XGBoost classifier** for network attack detection.

The trained ML model is exposed through a **FastAPI REST API**, allowing the Java/Spring Boot backend to send network flow features and receive a prediction.

---

## 🎯 Project Objective

The main objective of the ML component is to:

1. Receive network flow information.
2. Extract the required network features.
3. Select the important features required by the ML model.
4. Use XGBoost to classify the network traffic.
5. Return the predicted class and attack probability.
6. Make the ML model accessible to the Spring Boot backend through a REST API.

---

## 🧠 Machine Learning Approach

### Dataset

The project uses network traffic data from the **InSDN dataset**.

The original dataset contains a large number of network flow features.

For the reduced XGBoost model, **17 selected features** are used instead of all available features.

---

## 🔍 Selected 17 Features

The XGBoost model expects the following features **in this exact order**:

| No. | Feature |
|---:|---|
| 1 | Flow Duration |
| 2 | Flow Byts/s |
| 3 | Flow Pkts/s |
| 4 | Pkt Len Mean |
| 5 | Pkt Len Std |
| 6 | Fwd Pkt Len Mean |
| 7 | Bwd Pkt Len Mean |
| 8 | Flow IAT Mean |
| 9 | Flow IAT Std |
| 10 | Fwd IAT Mean |
| 11 | SYN Flag Cnt |
| 12 | ACK Flag Cnt |
| 13 | FIN Flag Cnt |
| 14 | RST Flag Cnt |
| 15 | Init Fwd Win Byts |
| 16 | Init Bwd Win Byts |
| 17 | Fwd Seg Size Min |

### ⚠️ Important

The feature order must not be changed during API integration.

The Spring Boot backend must send values corresponding to these 17 features in the same order expected by the XGBoost model.

---

## 🤖 XGBoost Model

XGBoost is used as the main classification algorithm.

The model was trained using the selected 17 network traffic features.

The model performs **multiclass classification**.

### Classes

The label mapping used by the model is:

```text
NORMAL      → 0
DDOS        → 1
DOS         → 2
PROBE       → 3
BFA         → 4
WEB-ATTACK  → 5
BOTNET      → 6
U2R         → 7
