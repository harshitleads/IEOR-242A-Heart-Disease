# Heart Disease Risk Prediction

Interpretable ML models for heart disease risk prediction with a focus on the 
precision-recall tradeoff in high-stakes medical decisions.

Built as a capstone for IEOR 242A at UC Berkeley. Live dashboard at 
[ieor-242a-heart-disease.streamlit.app](https://ieor-242a-heart-disease.streamlit.app)

---

## The Core Question

In medical risk prediction, false negatives (missing a sick patient) are far more 
costly than false positives (flagging a healthy one). This project explores how 
model choice and decision threshold interact to control that tradeoff.

## What We Compared

| Model | Approach | Key Tradeoff |
|---|---|---|
| Logistic Regression | Linear decision boundary, fully interpretable coefficients | Lower ceiling but explainable to clinicians |
| Random Forest (base) | Ensemble of trees, captures non-linear patterns | Better accuracy, harder to explain |
| Random Forest (tuned) | GridSearchCV hyperparameter optimization | Best raw performance, least interpretable |

**Key finding:** Tuning the decision threshold on Logistic Regression recovered most 
of the performance gap vs Random Forest, while keeping the model fully interpretable. 
In clinical settings where explainability is a regulatory and trust requirement, 
this is the more deployable model.

## Threshold Optimization

Default classifiers predict positive if probability > 0.5. We swept thresholds from 
0.2 to 0.8 and evaluated precision, recall, and F1 at each point. Lowering the 
threshold to ~0.35 significantly improved recall (catching more at-risk patients) 
with acceptable precision loss. This is the core product decision in medical ML: 
where you set the threshold is a values decision, not just a technical one.

## Live Dashboard

The Streamlit dashboard lets you input patient features, adjust the decision 
threshold in real time, and see predicted risk probability change. Built to make 
the threshold tradeoff tangible.

[Open dashboard](https://ieor-242a-heart-disease.streamlit.app)

*Educational demonstration only. Not intended for clinical use.*

## Stack

Python, scikit-learn, pandas, Streamlit, Jupyter

## Repo Structure
```
data/        Public heart disease datasets
notebook/    Full pipeline: EDA, preprocessing, model training, evaluation
dashboard/   Streamlit app with trained model
report/      Final project report (PDF)
docs/        Project description and competition reference materials
```

## Authors

Harshit Sharma, Victor Xu — UC Berkeley MEng IEOR
