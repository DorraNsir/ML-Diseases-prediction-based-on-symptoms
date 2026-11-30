| Model | CV Accuracy | CV Macro F1 | Test Accuracy | Test Macro F1 | Best Parameters |
|---|---|---|---|---|---|
| KNN | 1.0000 | 1.0000 | 1.0000 | 1.0000 | metric=euclidean, n_neighbors=1, weights=uniform |
| SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | C=1, kernel=linear |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | class_weight=None, max_depth=None, max_features=sqrt, n_estimators=200 |
| Bernoulli NB | 1.0000 | 1.0000 | 1.0000 | 1.0000 | alpha=0.01, fit_prior=True |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | C=0.1, class_weight=balanced |
| XGBoost | 0.8649 | 0.8124 | 0.9180 | 0.8813 | learning_rate=0.3, max_depth=3, min_child_weight=1, n_estimators=100 |
| Decision Tree | 0.6961 | 0.6311 | 0.6721 | 0.5460 | criterion=gini, max_depth=None, min_samples_leaf=2 |
| Baseline (stratified random) | 0.0205 | 0.0157 | 0.0164 | 0.0081 | - |
| Baseline (most frequent) | 0.0329 | 0.0016 | 0.0328 | 0.0015 | - |