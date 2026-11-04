<h1 align="center">🛡️ SENTINEL — Urban Resource Conflict Resolver</h1>

<p align="center"><b>Detects, scores and resolves clashes between city departments that plan work at the same place and time — before the road gets dug up twice.</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/NetworkX-graph-F7931E?style=flat-square" alt="NetworkX">
  <img src="https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Folium-map-77B829?style=flat-square&logo=leaflet&logoColor=white" alt="Folium">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="MIT License"></a>
</p>

<p align="center"><b><a href="https://sentinel-urban-conflict-resolver-m4uuejrrhb2reahiamyaoa.streamlit.app/">🚀 Live app (Streamlit Community Cloud — may take a minute to wake up)</a></b></p>

| Dashboard overview | Prediction and resolution |
|:---:|:---:|
| ![SENTINEL dashboard overview](assets/dashboard_overview.jpg) | ![New-request prediction and resolution suggestions](assets/prediction_and_resolution.jpg) |

<sub>Screenshots from a local run on the first 40 rows of `data/urban_requests_sample_2.csv`.</sub>

> Built by **Team KB** (Ayush Bankar, Suraj Madane, Jay Godse, Abhijeet Chavan, Swarangi Kothawade) for the **Code4Society Hackathon — Problem Statement 04: Intelligent Urban Resource Conflict Detector**.

---

## 📌 Problem statement

In a growing city, the Water, Electricity, Transport and Telecom departments often schedule work on the same stretch of road at overlapping times — for example, digging for cables while the road is being repaved. These clashes waste money and disrupt traffic because each department plans in isolation.

## 🎯 Objectives

- Detect pairs of requests that clash in **time**, and use location distance to predict clashes.
- Score how severe each clash is and rank the riskiest locations.
- Check a **new** request for conflicts before it is approved.
- Suggest a concrete resolution (reschedule or relocate) for each clash.

---

## ✨ Features

| Feature | How it works |
|---|---|
| 🔍 Conflict detection | Every pair of requests is checked for time overlap; pairs whose severity score passes the sidebar threshold become conflicts. The geodesic distance between locations is computed for each pair and used by the ML model |
| 📊 Severity score | `overlap_hours × (impact of dept A + impact of dept B)` with impact weights Water 3, Electricity 2, Telecom 2, Transport 1 |
| 🕸️ Conflict network | NetworkX graph: nodes are requests, edges are conflicts |
| 🤖 New-request check | A Random Forest trained on `[overlap_hours, impact, distance]` predicts whether a new request will clash |
| 🛠️ Resolution engine | The lower-priority department is rescheduled to start after the higher-priority one finishes, or relocated |
| 📈 Correlation analysis | Department-vs-department clash heatmap, conflicts per location, top clashing pairs, hourly congestion |
| 🗺️ Geospatial map | Folium map of the monitored locations across Pune |
| 📋 KPI dashboard | Total requests, conflicts, impact score and average severity |

---

## 🛠️ Tech stack

| Technology | Usage |
|---|---|
| Python | Core language |
| Streamlit | Web dashboard |
| Pandas, NumPy | Data processing |
| NetworkX | Conflict graph |
| scikit-learn | Random Forest classifier |
| Geopy | Geodesic distance |
| Folium + streamlit-folium | Interactive map |
| Matplotlib, Seaborn | Charts and heatmaps |

---

## 🏗️ How it works

```mermaid
flowchart TD
    A[Upload CSV of work requests] --> B[Pairwise check: time overlap; geodesic distance as a feature]
    B --> C[Severity score = overlap hours × department impact]
    C --> D[NetworkX conflict graph]
    C --> E[Random Forest on overlap, impact, distance]
    D --> F[Dashboard: KPIs, risk, network, heatmaps, map]
    E --> G[Predict conflict for a new request]
    C --> H[Resolution engine: reschedule or relocate]
```

---

## 🚀 Run locally

```bash
git clone https://github.com/SwarangiK-21/SENTINEL-Urban-Conflict-Resolver.git
cd SENTINEL-Urban-Conflict-Resolver
pip install -r requirements.txt
streamlit run app.py
```

Then upload one of the sample files from [`data/`](data/) in the sidebar.

A command-line version of the same engine (detect → train → predict → resolve → correlate) runs on the second sample file:

```bash
python main.py
```

### Dataset format

| Column | Description | Example |
|---|---|---|
| `request_id` | Unique request identifier | `REQ_001` |
| `department` | Water / Electricity / Transport / Telecom | `Water` |
| `resource_location` | One of the supported locations (see below) | `Wakad_Chowk` |
| `start_time` | Work start | `2024-01-15 08:00` |
| `end_time` | Work end | `2024-01-15 14:00` |

Supported locations (Pune): `Main_St_Sector_7`, `Aundh_Road_Hwy`, `Wakad_Chowk`, `Punawale_Malwadi`, `Hinjewadi_Phase_1`. Rows with other locations are skipped.

---

## 📂 Project structure

```
SENTINEL-Urban-Conflict-Resolver/
├── app.py                         # Streamlit dashboard
├── main.py                        # UrbanConflictDetector class + command-line demo
├── data/
│   ├── urban_requests_sample_1.csv   # 100 synthetic requests (2026 dates)
│   └── urban_requests_sample_2.csv   # 120 synthetic requests (2024 dates)
├── assets/                       # Screenshots
├── requirements.txt
├── .devcontainer/                 # GitHub Codespaces setup
└── LICENSE
```

---

## 💼 Use cases

- A municipal planning cell reviewing next week's work permits for clashes.
- Checking a new excavation request against already-approved work before signing it off.

## ⚠️ Limitations

- **Sample data is synthetic**, and locations are limited to five hard-coded Pune points.
- The Random Forest is trained on labels produced by the same rule (overlap > 0 and distance < 1 km), so it learns that rule rather than real-world outcomes; its value is a fast pre-check, not new insight.
- **Dashboard conflicts are based on time overlap only.** Two requests at locations several kilometres apart still count as a conflict if their times overlap; distance is used only as a model feature. Requiring a distance threshold (for example, under 1 km) would make the detection spatial as well as temporal.
- Detection compares every pair of requests (O(n²)), which is fine for hundreds of rows but not for city-wide data.
- Department impact weights are fixed assumptions, not calibrated values.

## 🔭 Future enhancements

- Geocode any address instead of a fixed location list.
- Train on historical permit outcomes once real data is available.
- Spatial indexing to scale detection beyond a few thousand requests.

## 🤝 Contributing

Issues and pull requests are welcome.

## 📄 License

[MIT](LICENSE)
