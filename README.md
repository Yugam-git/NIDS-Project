# AI-Based Network Intrusion Detection and Threat Classification

A machine learning and deep learning system that detects network attacks and classifies them into 11 classes (Benign plus 10 attack types). It includes a Streamlit dashboard.

## Features
- Random Forest and neural network models
- Model comparison, severity levels and recommended actions
- SHAP explanation of predictions
- Login and register, CSV upload and live simulation

## Results
- Random Forest accuracy: 99.69%
- Neural network accuracy: 98.22%

## Dataset
CIC-IDS2017 (cleaned Parquet version):
https://www.kaggle.com/datasets/dhoogla/cicids2017

## How to run
1. Install the libraries: pip install -r requirements.txt
2. Start the dashboard: streamlit run app.py

## Author
Yugam Sharma, AIML, ADGIPS (GGSIPU)
Supervisor: Dr. Neha Yadav
