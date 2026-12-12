# Water Quality Prediction and Analysis

A machine-learning project that explores water-quality measurements and
trains classification models to predict whether a water sample is
labelled **potable (1)** or **non-potable (0)**.

> **Important:** This is an educational machine-learning project.
> Predictions are not a drinking-water safety certification and must not
> replace approved laboratory testing or regulatory assessment.

## Project Overview

The project uses `water_potability.csv` to explore water-quality
measurements, prepare data, train classification models, compare
performance, and generate a sample prediction.

### Objectives

-   Explore missing values, duplicates, distributions, and target-class
    counts.
-   Visualize feature distributions, potential outliers, and
    correlations.
-   Prepare data using a stratified train-test split and preprocessing
    pipelines.
-   Train Logistic Regression, Decision Tree, and Random Forest
    classifiers.
-   Evaluate accuracy, precision, recall, F1-score, and confusion
    matrices.
-   Examine Random Forest feature importance and experiment with
    hyperparameters and classification thresholds.
-   Save the trained model and demonstrate prediction on a new sample.

## Dataset

The dataset contains **3,276 rows** and **10 columns**: nine input
features and one target column, `Potability`.

  Column              Description
  ------------------- ------------------------------------------
  `ph`                pH measurement
  `Hardness`          Water hardness
  `Solids`            Total dissolved solids
  `Chloramines`       Chloramines measurement
  `Sulfate`           Sulfate measurement
  `Conductivity`      Electrical conductivity
  `Organic_carbon`    Organic carbon measurement
  `Trihalomethanes`   Trihalomethanes measurement
  `Turbidity`         Water turbidity
  `Potability`        Target: `0` = non-potable, `1` = potable

### Initial data observations

-   Dataset shape: 3,276 rows × 10 columns.
-   Duplicate rows found: 0.
-   Missing values: `ph` = 491, `Sulfate` = 781, `Trihalomethanes` =
    162.
-   Target counts: non-potable (`0`) = 1,998; potable (`1`) = 1,278.

The target classes are not evenly distributed. Evaluation therefore
considers class-specific precision, recall, and F1-score as well as
accuracy.

## Technologies Used

-   Python
-   Jupyter Notebook
-   Pandas and NumPy
-   Matplotlib and Seaborn
-   Scikit-learn
-   Joblib

## Project Workflow

1.  **Data loading and inspection:** inspect dimensions, data types,
    summary statistics, missing values, duplicates, and target
    distribution.
2.  **Exploratory Data Analysis:** create histograms, boxplots, and a
    correlation heatmap.
3.  **Train-test split:** use an 80:20 split with stratification and
    `random_state=42`.
4.  **Preprocessing:** use median imputation. Standard scaling is
    included in the Logistic Regression pipeline; tree-based models use
    median imputation without scaling.
5.  **Model training:** train Logistic Regression, Decision Tree, and
    Random Forest classifiers.
6.  **Evaluation:** compare accuracy, precision, recall, F1-score, and
    confusion matrices.
7.  **Further experiments:** inspect Random Forest feature importance,
    use GridSearchCV, and evaluate classification thresholds on a
    validation set.
8.  **Final evaluation and prediction:** evaluate on the held-out test
    set, save the pipeline, and demonstrate prediction for a sample
    input.

Preprocessing is fitted on training data through Scikit-learn pipelines
to reduce the risk of data leakage.

## Model Results

### Initial model comparison

These results are from the initial model comparison on the held-out test
set, using the default classification threshold.

  Model                   Accuracy   Macro F1-score   Potable-class recall
  --------------------- ---------- ---------------- ----------------------
  Logistic Regression       60.98%             0.38                   0.00
  Decision Tree             59.60%             0.57                   0.45
  Random Forest             66.77%             0.60                   0.32

Random Forest had the strongest initial accuracy and macro F1-score
among these baseline models. However, its recall for the potable class
was low, showing why accuracy alone is insufficient.

### Hyperparameter and threshold experiments

GridSearchCV with five-fold cross-validation selected this Random Forest
configuration from the tested grid:

-   `n_estimators=200`
-   `max_depth=None`
-   `min_samples_split=2`
-   `min_samples_leaf=1`

The best cross-validation macro F1-score was approximately **0.608**.

Threshold experiments were performed on a validation set. At threshold
`0.35`, potable-class precision was approximately **0.502**, recall
**0.789**, and F1-score **0.613** on that validation set.

### Final held-out test result

The final Random Forest pipeline was evaluated on the untouched test set
using threshold `0.35`.

  Metric                                 Result
  ------------------------- -------------------
  Accuracy                               56.25%
  Potable-class precision     approximately 46%
  Potable-class recall        approximately 66%
  Potable-class F1-score      approximately 54%

Final test performance was lower than validation performance, indicating
limited generalization on the held-out test data. This result should be
reported honestly and should not be presented as a highly accurate or
validated water-safety system.

## Getting Started

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

Replace the placeholders with the actual repository URL and folder name.

### 2. Install dependencies

``` bash
pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
```

### 3. Suggested project structure

``` text
water-quality-prediction/
├── water_potability.csv
├── Water_Quality_Prediction.ipynb
├── water_quality_model.pkl
├── README.md
└── requirements.txt
```

Use the actual notebook filename in your repository. Keep the CSV
alongside the notebook or update the path in the notebook.

### 4. Launch Jupyter Notebook

``` bash
jupyter notebook
```

Open the notebook and run the cells in order, from data loading through
model evaluation and model saving.

## Loading and Using the Saved Model

``` python
import joblib

model = joblib.load("water_quality_model.pkl")
```

Example prediction using the nine input features:

``` python
import pandas as pd

sample = pd.DataFrame([{
    "ph": 7.2,
    "Hardness": 200,
    "Solids": 15000,
    "Chloramines": 7,
    "Sulfate": 330,
    "Conductivity": 400,
    "Organic_carbon": 14,
    "Trihalomethanes": 65,
    "Turbidity": 4
}])

probability = model.predict_proba(sample)[0, 1]
prediction = int(probability >= 0.35)

print("Predicted class:", prediction)
print("Estimated probability of class 1:", probability)
```

The example uses the threshold selected during validation. A prediction
of `1` means the model classified the sample as potable; `0` means it
classified it as non-potable. The probability is a model estimate, not a
measured probability of real-world safety.

## Limitations

-   The dataset contains missing values and an uneven target-class
    distribution.
-   Held-out test performance is modest.
-   The model may not generalize to water sources, regions, or
    conditions absent from the dataset.
-   Impurity-based feature importance describes how the fitted Random
    Forest used features; it does not establish causation.
-   Changing the classification threshold trades precision against
    recall.
-   The model cannot replace certified laboratory testing or applicable
    drinking-water standards.

## Future Work

-   Evaluate additional classifiers such as Support Vector Machines and
    Gradient Boosting.
-   Investigate feature selection, feature engineering, and probability
    calibration.
-   Test on larger and more geographically diverse datasets.
-   Use appropriate validation strategies and report uncertainty.
-   Develop an interface for entering measurements while clearly
    communicating model limitations.
-   Compare predictions with certified laboratory measurements before
    considering real-world screening use.

## References

-   Scikit-learn: https://scikit-learn.org/stable/
-   Pandas: https://pandas.pydata.org/docs/
-   NumPy: https://numpy.org/doc/
-   Matplotlib: https://matplotlib.org/stable/
-   Seaborn: https://seaborn.pydata.org/

------------------------------------------------------------------------

**Project:** Water Quality Prediction and Analysis\
**Notebook environment:** Jupyter Notebook\
**Target variable:** `Potability`
