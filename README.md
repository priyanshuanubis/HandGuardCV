# HandGuardCV: Real-Time Virtual Boundary Protection Using Classical Computer Vision

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.5%2B-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**HandGuardCV** is a real-time computer vision prototype designed to detect a user’s hand, track the fingertip position, and trigger safety warnings as the hand approaches a defined virtual boundary. 

The system relies strictly on **classical computer vision techniques** — *without using heavy neural networks, MediaPipe, OpenPose, or cloud APIs* — allowing high-performance real-time execution directly on standard CPU hardware.

---

## 👤 Author Information

- **Developer:** Priyanshu
- **Student Email:** [24f2008980@ds.study.iitm.ac.in](mailto:24f2008980@ds.study.iitm.ac.in)
- **Repository:** [https://github.com/priyanshuanubis/HandGuardCV](https://github.com/priyanshuanubis/HandGuardCV)

---

## ✨ Features

- **Real-Time Hand & Fingertip Tracking:**
  - Dual-space skin color segmentation (combining **HSV** and **YCrCb** color spaces)
  - Gaussian blur noise reduction and morphological filtering (Close, Open, Dilate)
  - Contour analysis to select the largest hand blob
  - Centroid calculation and distance maximization to identify the fingertip

- **Virtual Boundary Threat Levels:**
  - **SAFE** (Green): Hand is outside the threat perimeter.
  - **WARNING** (Yellow): Hand is approaching the virtual boundary.
  - **DANGER** (Red): Hand is touching or inside the boundary (triggers an interactive blinking visual alert).

- **Performance & Debugging:**
  - High frame rate (8–25+ FPS) on standard CPUs
  - Live FPS display and distance indicators
  - Interactive Debug Mask View (press `c` to toggle live binary segmentation mask side-by-side)

---

## 📁 Repository Structure

```
HandGuardCV/
├── README.md               # Project documentation with author & contact info
├── main.py                 # Standalone executable Python script
├── hand_boundary_poc.ipynb # Interactive Jupyter Notebook implementation
├── requirements.txt        # Python dependency specifications
└── .gitignore              # Ignored build and cache artifacts
```

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed on your system along with a webcam.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/priyanshuanubis/HandGuardCV.git
   cd HandGuardCV
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

- **Run via Python Script:**
  ```bash
  python main.py
  ```

- **Run via Jupyter Notebook:**
  ```bash
  jupyter notebook hand_boundary_poc.ipynb
  ```

---

## 🎮 Controls

| Key | Action |
| --- | ------ |
| `c` | Toggle side-by-side Debug Mask View |
| `q` | Exit application |

---

## 🔬 Computer Vision Pipeline

```mermaid
flowchart TD
    A[Webcam Frame] --> B[Gaussian Blur & Color Space Conversion]
    B --> C1[HSV Skin Masking]
    B --> C2[YCrCb Skin Masking]
    C1 --> D[Bitwise AND Combination]
    C2 --> D
    D --> E[Morphological Filtering]
    E --> F[Largest Contour Selection]
    F --> G[Centroid & Farthest Point Computation]
    G --> H[Point-to-Rectangle Distance Calculation]
    H --> I[Threat State Classification: SAFE / WARNING / DANGER]
    I --> J[On-Screen HUD & Blinking Alert Overlay]
```

---

## 📜 License

This project is open-source under the MIT License.
