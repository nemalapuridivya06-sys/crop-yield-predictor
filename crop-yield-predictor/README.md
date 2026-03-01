# 🌾 Crop Yield Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red.svg)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen.svg)

## 📌 Project Overview
A complete end-to-end Machine Learning project that predicts 
crop yield based on weather conditions, soil data, and 
historical agricultural records from 101 countries (1990-2013).

---

## 🎯 Problem Statement
Farmers and agricultural organizations need accurate crop yield 
predictions to plan resources, reduce waste, and improve food 
security. This project uses ML to predict yield in 
hectograms per hectare (hg/ha).

---

## 📊 Dataset
- **Source:** Kaggle - Crop Yield Prediction Dataset
- **Records:** 28,242 rows
- **Features:** 7 columns
- **Coverage:** 101 countries, 10+ crop types, 1990-2013

| Feature | Description |
|---------|-------------|
| Area | Country/Region |
| Item | Crop Type |
| Year | Year of record |
| average_rain_fall_mm_per_year | Annual rainfall |
| pesticides_tonnes | Pesticides used |
| avg_temp | Average temperature |
| hg/ha_yield | 🎯 Target Variable |

---

## 🏗️ Project Structure
```
crop-yield-predictor/
├── data/
│   ├── raw/                  # Original dataset
│   └── processed/            # Cleaned dataset
├── src/
│   ├── preprocess.py         # Data cleaning & encoding
│   ├── train.py              # Model training
│   ├── evaluate.py           # Evaluation & optimization
│   └── predict.py            # Predictions
├── models/
│   └── best_model.pkl        # Saved Random Forest model
├── app/
│   └── app.py                # Streamlit web app
├── requirements.txt
└── README.md
```

---

## 🤖 ML Models Used

| Model | MAE | RMSE | R² Score |
|-------|-----|------|----------|
| Linear Regression | - | - | ~0.75 |
| Gradient Boosting | 21,805 | 34,773 | 0.8333 |
| **Random Forest** | **3,753** | **10,178** | **0.9857** ✅ |

**Winner: Random Forest Regressor** with 98.57% accuracy!

---

## 🔍 Key Findings
- **Crop type** is the most important factor (60.87% importance)
- **Pesticides usage** is 2nd most important (11.03%)
- **Temperature** closely follows (10.85%)
- Model achieves **98.57% R²** on test data

---

## ⚙️ Installation & Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/crop-yield-predictor.git
cd crop-yield-predictor

# Install dependencies
pip install -r requirements.txt

# Run preprocessing
python src/preprocess.py

# Train models
python src/train.py

# Run web app
python -m streamlit run app/app.py
```

---

## 🌐 Web App Features
- Input weather & crop details
- Real-time yield prediction
- Yield category classification (Low/Medium/High)
- Clean, interactive UI

---

## 📈 Advanced Features
- ✅ Feature Importance Analysis
- ✅ 5-Fold Cross Validation  
- ✅ Hyperparameter Tuning
- ✅ Model persistence with Joblib

---

## 🛠️ Tech Stack
- **Language:** Python 3.8+
- **ML Library:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Web App:** Streamlit
- **Model Saving:** Joblib

---

## 👨‍💻 Author
**DIVYA NEMALAPURI**  
BTech Computer Science | Passionate about ML & Data Science  
📧 nemalapuridivya06@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/divya-nemalapuri-293323312)  
🐙 [GitHub](https://github.com/nemalapuridivya06-sys)

---

## 📄 License
This project is open source and available under the 
[MIT License](LICENSE).