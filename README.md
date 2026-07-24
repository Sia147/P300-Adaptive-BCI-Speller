# 🧠 P300 Adaptive Brain–Computer Interface (BCI) Speller

A complete simulation of a **P300 Brain–Computer Interface (BCI) Speller** featuring adaptive stopping, machine learning-based character decoding, scientific benchmarking, automated visualization, PDF report generation, and an interactive Streamlit GUI.

The project reproduces a realistic offline P300 BCI evaluation workflow using simulated EEG signals and evaluates system performance through multiple benchmarking experiments.

---

# 🚀 Features

- 🧠 Simulated multi-channel EEG signal generation
- ⚡ Classical 6×6 P300 Matrix Speller
- 🤖 Shrinkage Linear Discriminant Analysis (LDA) classifier
- 🎯 Adaptive stopping based on classifier confidence
- 📈 Information Transfer Rate (ITR) computation
- 📊 Scientific benchmarking framework
- 📉 Publication-quality visualizations
- 📄 Automatic PDF research report generation
- 💻 Interactive Streamlit GUI

---

# 🏗️ Project Workflow

```text
Simulated EEG Signals
        │
        ▼
Feature Extraction
        │
        ▼
Shrinkage LDA Classifier
        │
        ▼
Character Prediction
        │
        ▼
Adaptive Stopping
        │
        ▼
Performance Evaluation
        │
        ▼
Scientific Visualization
        │
        ▼
PDF Research Report
```

---

# 📂 Project Structure

```text
P300-Adaptive-BCI-Speller/

├── assets/
│   ├── Screenshot(60).png
│   ├── Screenshot(61).png
│   ├── Screenshot(64).png
│   ├── Screenshot(65).png
│   ├── Screenshot(66).png
│
├── results/
│   ├── figures/
│   ├── report.pdf
│   └── summary.csv
│
├── brain_signal.py
├── classifier.py
├── evaluation.py
├── visualizer.py
├── report_gen.py
├── speller_matrix.py
├── streamlit_app.py
├── EEG.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🖥️ GUI Preview

## Home Screen

![GUI Home](assets/https://github.com/Sia147/P300-Adaptive-BCI-Speller/blob/main/assets/Screenshot%20(60).png)

---

## Character Prediction

![Prediction](assets/https://github.com/Sia147/P300-Adaptive-BCI-Speller/blob/main/assets/Screenshot%20(61).png)

---

## Final Output

![Result](assets/https://github.com/Sia147/P300-Adaptive-BCI-Speller/blob/main/assets/Screenshot%20(64).png)

---

# 📊 Scientific Evaluation

The benchmark suite evaluates the system using five independent experiments.

| Experiment | Objective |
|------------|-----------|
| Experiment 1 | Fixed Repetition vs Adaptive Stopping |
| Experiment 2 | Classifier Ablation Study |
| Experiment 3 | Repetition Optimization |
| Experiment 4 | Signal-to-Noise Ratio (SNR) Robustness |
| Experiment 5 | Confidence Threshold Analysis |

Performance metrics include:

- Character Accuracy
- Information Transfer Rate (ITR)
- Average Repetitions
- Classification Performance
- Environmental Noise Robustness

---

# 📄 Automated Report

The visualization engine automatically generates a publication-style research report containing:

- Executive Summary
- Performance Metrics
- Scientific Figures
- Experimental Analysis
- Automated Conclusions

## Report Preview

![Report](assets/report_page1.png)

---

# 🧪 Technologies Used

- Python
- NumPy
- SciPy
- Pandas
- Matplotlib
- Scikit-learn
- ReportLab
- Streamlit

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/Sia147/P300-Adaptive-BCI-Speller.git
```

Move into the project directory

```bash
cd P300-Adaptive-BCI-Speller
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

### Run the benchmark and generate the scientific report

```bash
python report_gen.py
```

### Launch the GUI

```bash
streamlit run streamlit_app.py
```

---

# 📈 Output

Running the benchmark automatically generates:

- 📊 Scientific graphs
- 📄 Summary statistics (CSV)
- 📑 Publication-style PDF report

inside the `results/` directory.

---

# 📝 Classifier Selection

Both **xDAWN + LDA** and **Shrinkage LDA** pipelines were evaluated through an ablation study.

Although **xDAWN** is a well-established spatial filtering technique for enhancing P300 responses, the simulated evaluation conducted in this project demonstrated that **Shrinkage LDA achieved higher classification accuracy and more stable performance** under the implemented signal generation framework.

For this reason, **Shrinkage LDA** was selected as the primary classifier throughout the benchmark experiments and final implementation.

---

# 📚 Reference

Farwell, L. A., & Donchin, E. (1988).

**Talking Off the Top of Your Head: Toward a Mental Prosthesis Utilizing Event-Related Brain Potentials.**

---

# 👩‍💻 Author

Developed as a complete Brain–Computer Interface (BCI) simulation and evaluation framework for research, learning, and demonstration purposes.
