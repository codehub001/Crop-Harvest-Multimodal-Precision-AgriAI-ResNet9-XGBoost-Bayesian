<div align="center">

# 🌾 Crop Harvest — AI-Guided Precision Agriculture & Decision Support System

**Published Research & Production ML/DL Web Platform for Crop Recommendation, 38-Class Plant Disease Diagnosis, Fertilizer Advisory, Yield Estimation, and Market Price Forecasting**

[![Published Paper](https://img.shields.io/badge/IJNRD-Vol%2010%20%7C%20Issue%202%20(Feb%202025)-blue?style=for-the-badge)](https://ijnrd.org/viewpaperforall.php?paper=IJNRD2502107)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet9%20CNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](model.py)
[![XGBoost](https://img.shields.io/badge/XGBoost-Tabular%20ML-FF6600?style=for-the-badge)](app.py)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=for-the-badge&logo=flask&logoColor=white)](app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

[📄 Read Survey Paper (IJNRD)](docs/papers/Final_Survey_Paper_IJNRD2502107.pdf) · [📑 Implementation Paper](docs/papers/Implementation_Paper_Final.pdf) · [🏛️ Publication Certificate](docs/papers/IJNRD_Publication_Confirmation.pdf) · [📐 HLD & LLD Diagrams](#-system-architecture-hld--lld)

</div>

---

## 📌 Executive Summary

**Crop Harvest** (*Empowering Indian Farmers with AI-Guided Crop Recommendations*) is an end-to-end, research-backed **AI Agricultural Decision Support System** developed at the **Department of Computer Science & Engineering, HKBK College of Engineering, Bangalore**.

It unifies **Computer Vision (PyTorch ResNet-9)**, **Gradient Boosted Decision Trees (XGBoost)**, **Ensemble Tree Regressors (Random Forest)**, **Bayesian Ridge Time-Series Regression**, and **Real-Time Meteorological APIs** into a single Flask web platform—culminating in an automated **Farmer's Prescription PDF** summarizing crop choice, fertilizer plan, disease diagnosis, yield forecast, and optimal market-selling window.

> **Peer-Reviewed Publication:** Our comparative survey paper *"Empowering Indian Farmers with AI-Guided Crop Recommendations"* is published in the **International Journal of Novel Research and Development (IJNRD)**, Vol. 10, Issue 2, February 2025 (Paper ID: `IJNRD2502107`, Pages `b48–b55`, ISSN: `2456-4184`).

---

## 🧠 Core ML / DL Techniques & Algorithmic Pipeline

| Module | Algorithm / Architecture | Input Features / Modality | Output & Domain Action | Implementation |
| :--- | :--- | :--- | :--- | :--- |
| **Crop Recommendation** | **XGBoost Classifier** (`crop_xg.pkl`) | 7 tabular features: Soil Color, `N`, `P`, `K`, `pH`, Rainfall, Temperature | Optimal crop class tailored to local soil & climate | [`app.py`](app.py) (`/crop_predict`) |
| **Plant Disease Detection** | **Custom PyTorch `ResNet9` CNN** (`plant_disease_model.pth`) | `256×256` RGB leaf image tensor | **38 disease/healthy classes** across 14 crops + organic/chemical treatment | [`model.py`](model.py), [`disease.py`](disease.py) |
| **Fertilizer Advisory** | **XGBoost Classifier** (`xgb.pkl`) + Rule-based NPK Knowledge Base | 8 features: Soil Color, `N`, `P`, `K`, `pH`, Rainfall, Temperature, Crop | Targeted fertilizer & soil-amendment guidance | [`app.py`](app.py), [`fertilizer.py`](fertilizer.py) |
| **Crop Yield Prediction** | **Random Forest Regressor** (`yield_rf.pkl`) | 9 features: State, District, Year, Season, Crop, Temp, Humidity, Soil Moisture, Area | Predicted harvest volume (auto-scaled: Kg / Quintal / Tons) | [`app.py`](app.py) (`/yeild-predict`) |
| **Market Price Time-Series** | **Bayesian Ridge Regression** (`sklearn.linear_model.BayesianRidge`) | Historical commodity `minprice`, `maxprice`, `pricedate` (`datas/*.csv`) | Peak price forecast, optimal selling month, & actual-vs-predicted plot | [`check.py`](check.py) (`/stats`) |
| **Regional Price Estimation** | **Random Forest Regressor** (`forest.pkl`, optional) | 5 features: State, District, Year, Season, Crop | Expected regional market rate | [`app.py`](app.py) (`/price_predict`) |
| **Live Weather & Prescriptions** | `wttr.in` & OpenWeatherMap API + **jsPDF** + SQLite3 | City name, session predictions | Real-time weather telemetry + downloadable Farmer Prescription PDF | [`app.py`](app.py), [`templates/prescription.html`](templates/prescription.html) |

### 🔬 Deep Dive: Algorithms, Tensor Shapes & Mathematical Formulations

#### 1. `ResNet9` Convolutional Neural Network (`model.py`)
The plant disease vision backbone uses residual skip connections with `Conv2d(3×3, padding=1) → BatchNorm2d → ReLU` blocks and spatial downsampling (`MaxPool2d(4)`) to classify **38 PlantVillage-style classes** across 14 crops (`256×256` RGB input tensors):

```
Input (3 × 256 × 256)
  ├─► ConvBlock(3 → 64)                         ──► [64 × 256 × 256]
  ├─► ConvBlock(64 → 128, MaxPool 4×4)          ──► [128 × 64 × 64]
  ├─► Residual Block 1: F(x) + x                ──► [128 × 64 × 64]
  ├─► ConvBlock(128 → 256, MaxPool 4×4)         ──► [256 × 16 × 16]
  ├─► ConvBlock(256 → 512, MaxPool 4×4)         ──► [512 × 4 × 4]
  ├─► Residual Block 2: F(x) + x                ──► [512 × 4 × 4]
  └─► Classifier: MaxPool(4×4) → Flatten(512) → Linear(512 → 38 classes)
```

- **Residual Formulation:** Each residual block computes $y = \mathcal{F}(x, \{W_i\}) + x$, mitigating vanishing gradients and enabling fast convergence on CPU/GPU inference (`torch.load(..., map_location='cpu')`, `model.eval()`).

#### 2. XGBoost Tabular Classifiers (`crop_xg.pkl`, `xgb.pkl`)
Used for both **7-feature Crop Recommendation** and **8-feature Fertilizer Classification**, optimizing the regularized second-order gradient boosting objective:

$$\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\left(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)\right) + \Omega(f_t), \quad \Omega(f) = \gamma T + \frac{1}{2}\lambda \|w\|^2$$

#### 3. Bayesian Ridge Time-Series Price Forecasting (`check.py`)
Models commodity market dynamics from historical `minprice` and `Mean = (minprice + maxprice) / 2` across 8 crops (`datas/*.csv`) using a fixed temporal split (`N = 2441` train, `[-272:]` test window):
- Places Gaussian priors over regression weights $w \sim \mathcal{N}(0, \lambda^{-1}I)$ with Gamma hyperpriors on precision parameters $\alpha, \lambda$, preventing overfitting on volatile agricultural price series.
- Automatically identifies `argmax(y_pred)` to project the peak price window (`%B %Y`) and renders `static/result_stats.png`.

---

## 🌐 API & Inference Endpoint Specification (`app.py`)

| Endpoint | Method | Input Payload / Features | Model / Service | Output / Session State |
| :--- | :--- | :--- | :--- | :--- |
| `/userlog`, `/userreg` | `GET, POST` | `name`, `password`, `phone`, `email` | SQLite3 (`user_data.db`, parameterized `?` queries) | Authenticated `session['name']` |
| `/crop_predict` | `POST` | `[color, N, P, K, pH, Rainfall, Temperature]` (7-D vector) | XGBoost (`models/crop_xg.pkl`) | `session['crop']` → `crop-result.html` |
| `/fer_predict` | `POST` | `[color, N, P, K, pH, Rainfall, Temperature, crop]` (8-D vector) | XGBoost (`models/xgb.pkl`) | `session['fer']` → `fer_predict.html` |
| `/disease_prediction` | `GET, POST` | Multipart leaf image (`file`) | PyTorch `ResNet9` (`plant_disease_model.pth`) + `disease_dic` | `session['disease']` → `disease-result.html` |
| `/yeild-predict` | `POST` | `[state, district, 2024, season, crop, temp, hum, moisture, area]` (9-D) | Random Forest (`models/yield_rf.pkl`) | `session['yield']` (Kg/Quintal/Tons) |
| `/stats` | `GET, POST` | `season` (commodity CSV filename) | `BayesianRidge` (`check.py`) | `session['priceday']`, `session['pricerate']`, plot |
| `/price_predict` | `POST` | `[state, district, year, season, crop]` (5-D) | Random Forest (`models/forest.pkl`, optional) | `price_prediction.html` |
| `/weather` | `GET, POST` | `city` | `wttr.in` / OpenWeatherMap (`config.py`) | Temp, humidity, sky condition |
| `/prescription` | `GET` | Active Flask `session` | Jinja2 + **jsPDF** | Downloadable Farmer Prescription PDF |

---

## 🛡️ Engineering & Production Hardening

- **SQL Injection Prevention:** Replaced raw string-concatenated SQL queries with parameterized `?` bindings in `app.py`.
- **Secret Management:** Externalized `SECRET_KEY` and `WEATHER_API_KEY` via `os.environ` and `python-dotenv` (`.env.example` provided).
- **Graceful Large-Model Handling:** Safely guards `models/forest.pkl` (~926 MB, excluded from Git) at startup so all core modules run out of the box without crashing.
- **CI/CD Automation:** GitHub Actions runs Python bytecode compilation checks (`ci.yml`) and automated GitHub Pages deployment (`pages.yml`).

---

## 🏗️ System Architecture (HLD & LLD)

### High-Level Design (HLD)

```mermaid
flowchart TB
    subgraph Client["Presentation Layer (Web UI & Client-Side PDF)"]
        UI["Flask Jinja2 Templates<br/>(Bootstrap, Soil Map, jsPDF)"]
    end

    subgraph App["Application Layer (Flask Server — app.py)"]
        Auth["Auth & Session Manager<br/>(SQLite3 Parameterized Queries)"]
        Router["REST / Form Controllers<br/>(/crop_predict, /fer_predict, /disease_prediction,<br/>/yeild-predict, /stats, /weather, /prescription)"]
    end

    subgraph Inference["AI / ML Inference Engine"]
        XGB_C["XGBoost<br/>Crop Recommender"]
        XGB_F["XGBoost<br/>Fertilizer Classifier"]
        CNN["PyTorch ResNet9<br/>38-Class Leaf CNN"]
        RF_Y["Random Forest<br/>Yield Regressor"]
        BR["Bayesian Ridge<br/>Price Time-Series (check.py)"]
    end

    subgraph Data["Data & External Services"]
        CSV["Commodity Price CSVs<br/>(datas/*.csv)"]
        KB["Agronomic Knowledge Bases<br/>(disease.py, fertilizer.py)"]
        Weather["Weather APIs<br/>(wttr.in / OpenWeatherMap)"]
    end

    UI <-->|HTTP / Session| Auth
    UI <-->|HTTP POST/GET| Router
    Router --> XGB_C & XGB_F & CNN & RF_Y & BR
    BR --> CSV
    CNN --> KB
    XGB_F --> KB
    Router --> Weather
```

<details>
<summary><b>📐 View Original High-Level & Architecture Diagrams (from Project Documentation)</b></summary>

| High-Level Design (HLD) | System Architecture Flow |
| :---: | :---: |
| ![HLD](docs/diagrams/HLD.png) | ![Architecture Design](docs/diagrams/architecture_design.png) |

</details>

---

### Low-Level Design (LLD)

#### 1. End-to-End Request & Inference Sequence

```mermaid
sequenceDiagram
    actor Farmer
    participant Flask as Flask App (app.py)
    participant DB as SQLite (user_data.db)
    participant ML as ML/DL Models
    participant API as Weather / CSV Data

    Farmer->>Flask: POST /userlog (credentials)
    Flask->>DB: Parameterized SELECT query
    DB-->>Flask: Authenticated Session

    Farmer->>Flask: POST /crop_predict (Color, N, P, K, pH, Rain, Temp)
    Flask->>ML: cr_xg.predict(features)
    ML-->>Flask: Recommended Crop (stored in session)

    Farmer->>Flask: POST /disease_prediction (Leaf Image)
    Flask->>ML: Resize(256) → ToTensor → ResNet9.forward()
    ML-->>Flask: Class Index → disease_dic[label]

    Farmer->>Flask: POST /stats (Commodity CSV)
    Flask->>API: check_stat() → BayesianRidge.fit/predict
    API-->>Flask: Peak Price + Result Plot (static/result_stats.png)

    Farmer->>Flask: GET /prescription
    Flask-->>Farmer: Aggregated Session Summary + jsPDF Export
```

<details>
<summary><b>🔍 View Module-Level LLD Flowcharts (LLD-1 through LLD-6)</b></summary>

| LLD-1: Data Collection | LLD-2: Data Preprocessing | LLD-3: Crop Recommendation |
| :---: | :---: | :---: |
| ![LLD-1](docs/diagrams/LLD-1_data_collection.png) | ![LLD-2](docs/diagrams/LLD-2_preprocessing.png) | ![LLD-3](docs/diagrams/LLD-3_crop_recommendation.png) |

| LLD-4: Monitoring & Fertilizer | LLD-5: Disease Detection | LLD-6: Accuracy Evaluation |
| :---: | :---: | :---: |
| ![LLD-4](docs/diagrams/LLD-4_monitoring_fertilizer.png) | ![LLD-5](docs/diagrams/LLD-5_disease_detection.png) | ![LLD-6](docs/diagrams/LLD-6_accuracy_evaluation.png) |

</details>

---

## 📊 Research & Comparative Findings

From our published survey paper ([`Final_Survey_Paper_IJNRD2502107.pdf`](docs/papers/Final_Survey_Paper_IJNRD2502107.pdf)) and implementation study ([`Implementation_Paper_Final.pdf`](docs/papers/Implementation_Paper_Final.pdf)):

- **Model Benchmarking (Literature Synthesis):**
  - **XGBoost** demonstrated up to **99.31%** accuracy on NPK/climatic crop recommendation benchmarks, alongside **Random Forest** (**90%–99%**) and **Naïve Bayes** (**99%**).
  - **Tree-based models** outperformed linear baselines on multi-factor yield (**93.7%** RF) and price forecasting (**89%** DT / **Bayesian Ridge** time-series).
  - **ResNet-9 CNN** achieved fast, accurate 38-class leaf disease classification with interpretable remediation guidance.
- **Functional Test Coverage:** Verified across Authentication (`US001–US003`), Crop Recommendation (`CR001–CR003`), Disease Detection (`DD001–DD003`), and Weather Forecasting (`WT001–WT003`), with parameterized SQLite queries and environment-based configuration hardened in this repository.

---

## 📂 Repository Structure

```text
Crop-Harvest/
├── .github/workflows/          # CI syntax/import checks & GitHub Pages deployment
├── datas/                      # Historical commodity price CSVs (8 major crops)
├── docs/
│   ├── index.html              # GitHub Pages technical showcase
│   ├── diagrams/               # HLD, Architecture, and LLD-1..LLD-6 PNGs
│   └── papers/                 # Published IJNRD survey paper, implementation paper & confirmation
├── models/                     # Pre-trained XGBoost, Random Forest, and PyTorch ResNet9 weights
├── notebooks/                  # Model training & exploratory analysis Jupyter notebooks
├── static/                     # CSS, images, and interactive Soil Test Center map (map.html)
├── templates/                  # Flask Jinja2 HTML views (including jsPDF prescription)
├── app.py                      # Main Flask application & inference routes
├── check.py                    # Bayesian Ridge Regression market price forecasting
├── config.py                   # Environment-driven API configuration
├── disease.py                  # 38-class plant disease causes & remedies dictionary
├── fertilizer.py               # NPK imbalance agronomic recommendation dictionary
├── model.py                    # PyTorch ResNet9 CNN definition
├── Procfile                    # Gunicorn production server entrypoint
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
└── LICENSE                     # MIT License
```

---

## ⚙️ Setup & How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/codehub001/Crop-Harvest-Multimodal-Precision-AgriAI-ResNet9-XGBoost-Bayesian.git
cd Crop-Harvest-Multimodal-Precision-AgriAI-ResNet9-XGBoost-Bayesian
```

### 2. Create Virtual Environment & Install Dependencies

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables

```bash
cp .env.example .env
# Edit .env and set:
# SECRET_KEY=<your-random-secret>
# WEATHER_API_KEY=<your-openweathermap-api-key>   # optional; wttr.in fallback is built-in
```

### 4. Run Locally

```bash
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser.

> **Note on `models/forest.pkl`:** The regional price Random Forest model (`forest.pkl`, ~926 MB) exceeds GitHub's 100 MB single-file limit and is excluded from Git tracking. All other modules (Crop Recommendation, Fertilizer Advisory, ResNet-9 Disease Detection, Yield Prediction, Bayesian Ridge Market Time-Series `/stats`, Weather, and Prescription PDF) work immediately out of the box.

### 5. Production Deployment (Gunicorn / Render / Railway)

The included [`Procfile`](Procfile) runs the app with Gunicorn:

```bash
gunicorn app:app --log-level info
```

GitHub Pages automatically deploys the technical showcase in [`docs/`](docs/index.html) via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

---

## 📖 Citation

If you reference this work or our published survey paper, please cite:

```bibtex
@article{sunke2025empowering,
  title={Empowering Indian Farmers with AI-Guided Crop Recommendations},
  author={Sunke, Megha Sagar and Shivapur, Seema and Ali, Md Modassir and Raza, Md Quamar and Asraf, M Syead Badusha Meeran},
  journal={International Journal of Novel Research and Development (IJNRD)},
  volume={10},
  number={2},
  pages={b48--b55},
  year={2025},
  issn={2456-4184},
  url={https://ijnrd.org/viewpaperforall.php?paper=IJNRD2502107}
}
```

---

## 👤 Author

- **Md Modassir Ali** — Dept. of CSE
