# Coconut Leaf Disease Detection

This project detects diseases in coconut leaves using an AI/ML model based on **InceptionV3**. It helps identify leaf diseases from images, enabling early treatment and better crop yield.

---

## Features

- Detects multiple types of coconut leaf diseases.
- Uses a pre-trained InceptionV3 model.
- Predicts disease from leaf images.
- Trained model (`inceptionv3_final.h5`) stored with **Git Large File Storage (LFS)** due to large size (~145 MB).
- Streamlit web app for easy testing.

---

## Setup & Usage ## Install dependencies:

1. **Activate virtual environment**:

```bat
.\venv\Scripts\activate.bat

 ## Install dependencies:
pip install -r requirements.txt

##Run the Streamlit app:
streamlit run app.py
