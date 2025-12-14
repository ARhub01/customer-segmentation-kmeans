# Customer Segmentation using K-Means Clustering

## 📌 Project Overview
This project applies **unsupervised machine learning** techniques to segment customers based on their demographic and spending behavior.  
The goal is to identify meaningful customer groups that can help businesses design **targeted marketing strategies**.

The project uses **K-Means clustering**, supported by **EDA, feature scaling, PCA visualization**, and **business interpretation**.

---

## 🎯 Objectives
- Understand and apply **unsupervised learning**
- Perform **data preprocessing and feature scaling**
- Identify optimal number of clusters using:
  - Elbow Method
  - Silhouette Score
- Visualize clusters using **PCA**
- Extract **real-world business insights**

---

## 📂 Project Structure


---

## 📊 Dataset
**Mall Customer Dataset (Kaggle)**  
Features:
- Gender
- Age
- Annual Income (k$)
- Spending Score (1–100)

---

## ⚙️ Technologies Used
- Python
- NumPy, Pandas
- Matplotlib, Seaborn
- Scikit-learn
- Joblib

---

## 🧠 Methodology
1. **Exploratory Data Analysis (EDA)**  
   - Age vs Spending Score  
   - Income vs Spending Score  

2. **Feature Engineering**
   - Gender encoding
   - Feature scaling using StandardScaler

3. **Optimal Cluster Selection**
   - Elbow Method
   - Silhouette Score

4. **K-Means Clustering**
   - Final clustering with optimal K

5. **Visualization**
   - Original feature space
   - PCA (2D) for clear cluster separation

6. **Business Interpretation**
   - Cluster-wise customer behavior analysis

---

## 📈 Results & Insights
The model successfully segmented customers into distinct behavioral groups such as:
- High-income, high-spending (premium customers)
- High-income, low-spending (potential growth customers)
- Low-income, high-spending (value-driven customers)
- Low-income, low-spending (budget-conscious customers)

These insights can be directly used for **marketing optimization and customer targeting**.

---

## ▶️ How to Run
```bash
pip install -r requirements.txt
python src/kmeans_clustering.py
