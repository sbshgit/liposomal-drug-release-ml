# 💊 Liposomal Drug Release — Machine Learning

<p align="center">
  <b>Predictive modeling of drug release from liposomal nano-anticancer drugs using advanced machine learning and TreeSHAP.</b>
</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11014981">
    <img src="https://img.shields.io/badge/📄%20Read%20the%20Article-111111?style=for-the-badge&labelColor=111111&color=111111" alt="Read the Article">
  </a>
</p>

<br>

![Graphical Abstract](Graphical%20Abstract.png)

<br>

---

## 🧬 Overview

This repository contains the **code and data** supporting the study:

> **Predictive Modeling of Drug Release from Liposomal Nano-Anticancer Drugs Using Advanced Machine Learning Techniques and TreeSHAP for Interpretability**

The project develops an interpretable machine-learning framework for predicting **in vitro drug release** from liposomal nano-anticancer formulations by integrating formulation characteristics, physicochemical descriptors, and experimental conditions.

### 🔬 What the repository includes

- **480** experimentally derived drug-release measurements
- **7** unique liposomal anticancer formulations
- **24** predictive input features
- Molecular and physicochemical descriptors generated using **RDKit**
- Multiple regression algorithms:
  `Lasso` · `PLS` · `SVR` · `k-NN` · `DT` · `RF` · `XGBoost` · `LightGBM` · `NGBoost`
- **Nested cross-validation** for model development and evaluation
- **TreeSHAP** for model interpretation and feature contribution analysis

### ⚙️ Workflow

**Liposomal formulation data → Feature engineering → Nested cross-validation → ML model comparison → Drug-release prediction → TreeSHAP interpretation**

The framework is designed not only to predict release behavior, but also to reveal the formulation and experimental factors contributing to model predictions.

### 🧠 Interpretability

TreeSHAP is used to investigate the contribution of individual features to predicted drug release, providing an interpretable view of relationships involving variables such as:

`Release at 1 h` · `Time` · `Drug-to-lipid ratio` · `Drug concentration` · `Encapsulation efficiency`

---

## 📑 Publication

**S. Shiranirad and Z. Barzegar**,  
*Predictive Modeling of Drug Release from Liposomal Nano-Anticancer Drugs Using Advanced Machine Learning Techniques and TreeSHAP for Interpretability.*

**2025 Eighth International Women in Data Science Conference at Prince Sultan University (WiDS PSU)**, Riyadh, Saudi Arabia, 2025, pp. 222–228.

<p align="center">
  <a href="https://doi.org/10.1109/WiDS-PSU64963.2025.00052">
    <img src="https://img.shields.io/badge/DOI-10.1109%2FWiDS--PSU64963.2025.00052-111111?style=flat-square" alt="DOI">
  </a>
</p>

<br>

![ WiDS Certificate] ( WiDS%20Certificate.jpg)

<br>

---

<p align="center">
  <i>Code and data for reproducible, interpretable prediction of liposomal drug-release behavior.</i>
</p>
