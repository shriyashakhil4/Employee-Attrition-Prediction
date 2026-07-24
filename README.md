# Employee Attrition Prediction

## Objective
A company wants to identify employees who are likely to leave the organization based on their demographic, professional, and work-related attributes. The objective of this project is to develop both Decision Tree and Random Forest classification models to predict employee attrition and compare their performance.

## Dataset Link
This project uses the IBM HR Analytics Employee Attrition & Performance Dataset. 
* **Source:** [Kaggle Dataset Link](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
* *Note: The dataset is not included in this repository due to redistribution policies.*

## Libraries Used
* **Pandas & NumPy:** For data manipulation and numerical operations.
* **Matplotlib & Seaborn:** For data visualization (Confusion Matrices and Feature Importance).
* **Scikit-Learn (sklearn):** For data preprocessing, model training, and evaluation metrics.

## Methodology
1. **Data Understanding & Preprocessing:** * Loaded the dataset containing 1,470 employee records and 34 features.
   * Checked for missing values (found 0).
   * Removed zero-variance/unnecessary columns: `EmployeeCount`, `Over18`, and `StandardHours`.
   * Encoded categorical variables: Used `LabelEncoder` for the target variable (`Attrition`) and `get_dummies` (One-Hot Encoding) for the remaining categorical features.
2. **Data Splitting:** * Split the dataset into 80% training data (1,176 samples) and 20% testing data (294 samples) using stratification to maintain class balance.
3. **Model Development:** * Trained a Decision Tree Classifier (`random_state=42`).
   * Trained a Random Forest Classifier with 100 estimators (`random_state=42`).
4. **Model Evaluation:** * Evaluated both models using Accuracy, Precision, Recall, F1-Score, and visualized their performance using Confusion Matrices and a Feature Importance plot.

## Results
The performance metrics on the 20% test set (294 samples) are as follows:

**Decision Tree Metrics:**
* Accuracy:  0.7721
* Precision: 0.3019
* Recall:    0.3404
* F1-Score:  0.3197

**Random Forest Metrics:**
* Accuracy:  0.8571
* Precision: 0.7500
* Recall:    0.1277
* F1-Score:  0.2182

## Model Comparison
Based on the testing phase, the Random Forest model significantly outperformed the Decision Tree in terms of **Accuracy** (85.7% vs 77.2%) and **Precision** (75.0% vs 30.2%). Looking at the confusion matrices, the Random Forest model is highly conservative; it only produced 2 False Positives compared to the Decision Tree's 36. 

However, the Decision Tree achieved a better **Recall** score (34.0% vs 12.8%). This means the Decision Tree was better at identifying the actual employees who left (identifying 16 True Positives versus Random Forest's 6), though it came at the cost of many false alarms.

## Conclusion
Overall, the **Random Forest model performed better** in terms of overall accuracy, precision, and correctly identifying employees who will stay (high True Negatives). Random Forest often outperforms a single Decision Tree because it uses an ensemble method (bagging); it builds multiple decision trees on different subsets of the data and averages their predictions, which effectively reduces variance and prevents the model from memorizing the noise in the training set. 

However, both algorithms come with trade-offs. One primary **limitation of Decision Trees** is their severe susceptibility to overfitting; a single tree tends to create overly complex decision boundaries that do not generalize well to unseen data, as seen by its high false-positive rate here. Conversely, a major **limitation of Random Forests** is a loss of interpretability. While we can easily chart the exact yes/no decision path of a single Decision Tree, a Random Forest acts as a "black box," making it difficult to explain the exact logical sequence behind an individual employee's prediction to business stakeholders.