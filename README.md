# Housing Price Prediction using Linear Regression

## 📘 Project Overview
This project implements an end-to-end **Linear Regression** model to predict house prices using numerical and categorical features.  
It includes preprocessing, model training, evaluation, visualization, and saving the trained model.

---

## 📂 Dataset
File used: **Housing.csv**

### 🔢 Columns:
```
price (target)
area
bedrooms
bathrooms
stories
mainroad
guestroom
basement
hotwaterheating
airconditioning
parking
prefarea
furnishingstatus
```

---

## ▶️ How to Run

Make sure you are inside your project folder:

```
d:\Atharva\Internship\HousingProjectTask3>
```

Then run:

```
python linear_regression_task.py --data Housing.csv --target price
```

If your CSV file name is different:

```
python linear_regression_task.py --data <filename.csv> --target price
```

---

## 📦 Files Included
- `linear_regression_task.py`
- `Housing.csv`
- `README.md`
- `actual_vs_predicted.png`
- `residuals.png`
- `linear_regression_pipeline.joblib`
- `requirements.txt`

---

## 📊 Evaluation Metrics
(Add your values after running the script)

| Metric | Value |
|--------|--------|
| MAE | ... |
| MSE | ... |
| RMSE | ... |
| R² Score | ... |

---

## 📈 Output Plots
The script automatically generates:

- **Actual vs Predicted** → `actual_vs_predicted.png`
- **Residuals Plot** → `residuals.png`

---

## 🧠 Interpretation of Model
The script prints the **top influential features** (based on absolute coefficients).  
You can use these to understand which variables affect price the most.

---

## 💾 Saved Model
The trained model pipeline is saved as:

```
linear_regression_pipeline.joblib
```

You can load this later for predictions.

---

## 👤 Author
**Atharva Jadhav**  
Machine Learning Internship – Task 3
