# Heart Disease Prediction Project: Technical Report

## 1. How We Prepped the Data (Methodology)

Before feeding our data to the machine learning models, we needed to make sure it was clean and ready to go. Here is what we did:

1. **Checking for Missing Data:** We first checked if any patient records were missing information. The dataset was actually very clean, but we added a safety net to fill any potential missing numerical values with the median.
2. **Handling Extreme Values (Outliers):** Sometimes, data entries can be unusually high or low (like an incredibly high blood pressure reading), which can confuse our models. We used a standard statistical method called the **Interquartile Range (IQR)** to detect these outliers in features like cholesterol and heart rate, and capped them so they wouldn't skew our results.
3. **Scaling:** Algorithms like K-Nearest Neighbors (KNN) calculate distances between data points, so it's really important that all our numbers are on the same scale. We used `StandardScaler` to shrink and stretch our continuous features so they all play nicely together.

---

## 2. What We Found (Observations & Results)

**Tools used:** Python, `pandas`, `scikit-learn`, `matplotlib`, and `seaborn`.

While exploring the data, we asked a few specific clinical questions. Here is what we discovered:

**Does age matter?**
We decided to look specifically at "younger" patients, which we defined as anyone under 45. 
* There were 56 patients under 45 in our dataset.
* Surprisingly, **75%** of these younger patients were diagnosed with heart disease.

**Are men or women more at risk in this dataset?**
* **75%** of the females in this dataset had heart disease.
* **~45%** of the males in this dataset had heart disease.
*(Note: This means in our specific sample, women were more likely to be diagnosed than men.)*

**Which health parameters are the most important?**
We asked our Random Forest model to rank which health metrics were the biggest indicators of heart disease. The top three were:
1. **Chest Pain Type (cp)**
2. **Maximum Heart Rate Achieved (thalach)**
3. **ST Depression Induced by Exercise (oldpeak)**

*(We've generated heatmaps and bar charts for these findings, which are saved as images in the project folder!)*

---

## 3. Comparing Our Machine Learning Models

We tested four different classification models to see which one could best predict if a patient had heart disease. We trained them on 80% of our data and tested them on the remaining 20%. 

Here is the final scoreboard:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **K-Nearest Neighbors (KNN)** | 85.2% | 81.6% | 93.9% | 87.3% |
| **Random Forest** | 83.6% | 78.0% | 97.0% | 86.5% |
| **Support Vector Machine (SVM)** | 83.6% | 78.0% | 97.0% | 86.5% |
| **Logistic Regression** | 82.0% | 77.5% | 93.9% | 84.9% |

### Final Conclusion
Our pipeline successfully took raw medical data, cleaned it up, found interesting patterns, and trained predictive models. 

Overall, **K-Nearest Neighbors (KNN)** was our winner! It achieved the highest overall accuracy at 85.2%. However, it's worth noting that all our models had incredibly high "Recall" scores (over 93%). In the medical field, a high recall means the models are very good at catching true positive cases—meaning they rarely miss a patient who actually has heart disease, which is exactly what we want in a healthcare setting!
