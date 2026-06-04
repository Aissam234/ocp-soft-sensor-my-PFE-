# Sulfuric Acid Soft-Sensor: Final Retraining Report

> [!TIP]
> **Executive Summary**
> Both the 6H and Daily stacking ensemble models were successfully retrained on the newly cleaned datasets using a **Non-Negative Least Squares (NNLS) Meta-Learner with Weight Thresholding**. 
> - **6H Model MAE:** `0.036%` (R² = 0.714)
> - **Daily Model MAE:** `0.052%` (R² = 0.519)
> - Both models dynamically pruned poorly performing base learners to reduce noise.

## 1. Performance Overview

The models achieved exceptionally low Mean Absolute Error (MAE), well within the industrial requirement of <0.10%. 

![Performance Summary](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/14_performance_summary.png)

### Error Distribution
The vast majority of predictions fall within an extremely tight error bound:
- **6H Model**: 81.1% of predictions have less than 0.05% error.
- **Daily Model**: 74.1% of predictions have less than 0.05% error.

![Actual vs Predicted](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/02_actual_vs_predicted.png)
<!-- slide -->
![Error CDF](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/04_error_cdf.png)
<!-- slide -->
![Residual Analysis](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/03_residual_analysis.png)


## 2. Advanced Meta-Learner Thresholding

> [!IMPORTANT]
> **Dynamic Noise Pruning**
> To address the concern of bad models dragging down the ensemble, we implemented a `< 0.05` weight threshold guard. If a model proves unreliable during cross-validation, the meta-learner strictly zeroes out its weight, completely removing it from the final prediction calculation.

### 6H Ensemble Weights
For the 6H model (trained on 4,273 rows), the system detected that the Multi-Layer Perceptron (MLP) was underperforming and contributing noise. It was successfully zeroed out.
- **Active Models**: XGBoost, LightGBM, ExtraTrees
- **Pruned Models**: MLP

### Daily Ensemble Weights
For the Daily model (trained on 1,080 rows), the tree-based gradient boosters (XGBoost, LightGBM) were slightly overfitting the smaller dataset. The system dynamically adapted by relying entirely on the ExtraTrees and MLP models.
- **Active Models**: ExtraTrees, MLP
- **Pruned Models**: XGBoost, LightGBM

![Meta Learner Weights](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/18_meta_learner_weights.png)


## 3. Feature Importance & Correlations

XGBoost gain importance highlights that the thermodynamic balance (Temperatures and Pressures) heavily dictates the conversion efficiency.

![Feature Importance](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/05_feature_importance_xgb.png)
<!-- slide -->
![Correlation Heatmap](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/07_correlation_heatmap.png)


## 4. Model Reliability Check

The residuals show no signs of systemic bias or severe heteroscedasticity across the operating range. The error is well-contained across all production cadences.

![Residuals vs Predicted](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/09_residuals_vs_predicted.png)
<!-- slide -->
![Prediction Accuracy Map](file:///C:/Users/issam/.gemini/antigravity/brain/30e4cca7-7c75-4cc5-8307-4bf7d3e867fe/16_prediction_accuracy_map.png)

> [!NOTE]
> All the generated `.pkl`, `.txt`, and `.json` model files have been automatically picked up by the `app.py` Flask backend. The UI is now serving these fully thresholded, high-accuracy models in real-time.
