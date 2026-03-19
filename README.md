# Heart Disease Risk Prediction

Interpretable ML models for heart disease risk prediction with a focus on the precision-recall tradeoff in high-stakes medical decisions. Built as a capstone for IEOR 242A at UC Berkeley.

Live dashboard at [ieor-242a-heart-disease.streamlit.app](https://ieor-242a-heart-disease.streamlit.app)

---

## The Core Question

In medical risk prediction, false negatives (missing a sick patient) are far more costly than false positives (flagging a healthy one). A model that achieves high accuracy by predicting the majority class is not just useless — it is dangerous.

This project explores how model choice and decision threshold interact to control that tradeoff, and asks a harder question: when a simpler, more interpretable model recovers most of the performance of a complex one, which do you actually deploy?

---

## What We Compared

| Model | Approach | Key Tradeoff |
|---|---|---|
| Logistic Regression | Linear decision boundary, fully interpretable coefficients | Lower ceiling but explainable to clinicians |
| Random Forest (base) | Ensemble of trees, captures non-linear patterns | Better accuracy, harder to explain |
| Random Forest (tuned) | GridSearchCV hyperparameter optimization | Best raw performance, least interpretable |

**Key finding:** Tuning the decision threshold on Logistic Regression recovered most of the performance gap versus Random Forest, while keeping the model fully interpretable.

In clinical settings where explainability is a regulatory and trust requirement, this is the more deployable model. The lesson is not that simpler is always better — it is that model complexity should be justified by the performance gain it actually delivers.

---

## Threshold Optimization

Default classifiers predict positive if probability > 0.5. That default is arbitrary.

We swept thresholds from 0.2 to 0.8 and evaluated precision, recall, and F1 at each point. Lowering the threshold to approximately 0.35 significantly improved recall — catching more at-risk patients — with acceptable precision loss.

This is the core product decision in medical ML: where you set the threshold is a values decision, not just a technical one. It encodes how much the system tolerates missing a sick patient versus flagging a healthy one. That decision belongs to clinicians and institutions, not model defaults.

---

## Statistical Rigor

We used bootstrapping (B = 2000 resamples) to estimate the sampling distribution of out-of-sample performance for each model. This gives:

- Bias and variance of each model's test performance
- 95% confidence intervals on OSR² (out-of-sample R²)
- A confidence interval on the performance difference between models

If the CI on the difference excludes zero, the gap is statistically significant — not just a lucky test split. This is how model comparisons should be done.

---

## Live Dashboard

The Streamlit dashboard lets you input patient features, adjust the decision threshold in real time, and see predicted risk probability change. Built to make the threshold tradeoff tangible rather than abstract.

[Open dashboard](https://ieor-242a-heart-disease.streamlit.app)

Educational demonstration only. Not intended for clinical use.

---

## Stack

Python, scikit-learn, pandas, Streamlit, Jupyter

---

## Repo Structure

```
data/           Public heart disease datasets
notebook/       Full pipeline: EDA, preprocessing, model training, threshold optimization, bootstrapped evaluation
dashboard/      Streamlit app with trained model
report/         Final project report (PDF)
docs/           Project description and reference materials
```

---

## Authors

Harshit Sharma, Victor Xu — UC Berkeley MEng IEOR
