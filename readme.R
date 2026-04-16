# =============================================================================
#  INTELLIGENT MEMORY RETENTION & FORGETTING TIME PREDICTION SYSTEM
#  IEEE-Grade Research Implementation — Version 2.0.0
# =============================================================================
#
#  PROJECT STRUCTURE
#  ─────────────────
#  MemoryAI/
#  ├── dataset_generation.R    Module 1 — Synthetic dataset + EDA figures
#  ├── model_training.R        Module 2 — ML pipeline + Survival analysis
#  ├── app.R                   Module 3 — Shiny dashboard (launch this)
#  ├── README.md               This file
#  │
#  │   (Auto-generated after running modules 1 & 2)
#  ├── memory_retention_dataset.csv
#  ├── rf_regression_model.rds
#  ├── rf_cv_model.rds
#  ├── rf_classification_model.rds
#  ├── gbm_cv_model.rds
#  ├── lm_cv_model.rds
#  ├── cox_model.rds
#  ├── cox_hazard_ratios.rds
#  ├── feature_importance.rds
#  ├── reg_comparison_table.rds
#  ├── clf_comparison_table.rds
#  ├── predict_fd_function.rds
#  │
#  │   (IEEE-quality PNG figures, 300 dpi)
#  ├── Fig1_ForgettingCurve_Theory_vs_Data.png
#  ├── Fig2_Lambda_Distribution.png
#  ├── Fig3_HalfLife_by_Topic.png
#  ├── Fig4_Revisions_vs_HalfLife.png
#  ├── Fig5_Sleep_vs_Lambda.png
#  ├── Figure2_CorrelationMatrix.png
#  ├── Figure7_Actual_vs_Predicted.png
#  ├── Figure8_FeatureImportance.png
#  ├── Figure9_ConfusionMatrices.png
#  ├── Figure10_ROC_Curves.png
#  ├── Figure11_KaplanMeier.png
#  ├── Figure12_CoxHazardRatios.png
#  ├── Figure13_Experimental_Analysis.png
#  └── Fig_Exp1_Revisions.png  ...etc.
#
# =============================================================================
#  INSTALLATION — Required R Packages
# =============================================================================
#
#  Run this block once to install all dependencies:

install_if_missing <- function(pkgs) {
  missing_pkgs <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly=TRUE)]
  if (length(missing_pkgs) > 0) {
    message("Installing: ", paste(missing_pkgs, collapse=", "))
    install.packages(missing_pkgs)
  } else {
    message("All packages already installed.")
  }
}

ALL_PACKAGES <- c(
  # Data & ML core
  "dplyr", "tidyr", "reshape2",
  # Visualisation
  "ggplot2", "gridExtra", "viridis", "ggridges", "scales", "corrplot",
  # Machine learning
  "caret", "randomForest", "gbm", "e1071", "nnet",
  # Survival analysis
  "survival", "survminer",
  # ROC / classification metrics
  "pROC", "ROCR",
  # Shiny dashboard
  "shiny", "shinydashboard", "shinyWidgets", "shinyjs",
  # Interactive plots
  "plotly",
  # Tables
  "DT"
)

install_if_missing(ALL_PACKAGES)

# =============================================================================
#  RUN INSTRUCTIONS (execute in order)
# =============================================================================
#
#  STEP 1 — Generate Dataset & EDA Figures (~5 seconds)
#  ─────────────────────────────────────────────────────
#  source("dataset_generation.R")
#
#  What this does:
#  • Simulates 800 student observations with personalised Ebbinghaus dynamics
#  • Derives λᵢ per student from 8 behavioural/cognitive covariates
#  • Computes R₀, RetentionScore, ForgetFlag, RiskLevel, HalfLifeDays
#  • Generates 5 publication-quality EDA figures (300 dpi PNG)
#  • Saves: memory_retention_dataset.csv
#
#  STEP 2 — Train All Models (~45–90 seconds depending on hardware)
#  ──────────────────────────────────────────────────────────────────
#  source("model_training.R")
#
#  What this does:
#  • Loads the CSV dataset
#  • Trains 4 regression models (Linear, Polynomial, RF, GBM) with 10-fold CV
#  • Trains 2 classification models (Logistic, RF) with ROC optimisation
#  • Fits Cox Proportional Hazards model for time-to-forgetting
#  • Runs 3 experimental analyses (revisions, sleep, difficulty effects)
#  • Generates 7 publication-quality result figures
#  • Saves all trained models as .rds files
#
#  STEP 3 — Launch Shiny Dashboard
#  ─────────────────────────────────
#  shiny::runApp("app.R")
#
#  OR in RStudio: Open app.R and click "Run App"
#
#  The app will auto-detect missing models and re-train if needed.
#
# =============================================================================
#  SYSTEM ARCHITECTURE
# =============================================================================
#
#  INPUT  (8 features)
#    ↓
#  PREPROCESSING
#    │ z-score normalisation (via caret preProcess)
#    │ feature vector construction
#    ↓
#  FEATURE ENGINEERING
#    │ personalised λᵢ estimation
#    │ R₀ (encoding quality) computation
#    │ interaction terms
#    ↓
#  ML INFERENCE ENGINE
#    ├── RF Regressor          → RetentionScore (%)
#    ├── RF Classifier         → ForgetFlag (Forget / Remember)
#    └── Cox PH Model          → Hazard of forgetting event
#    ↓
#  PREDICTION ENGINE
#    ├── Day-sweep (1–60 days) → Forgetting Day (ML-based)
#    ├── Analytical formula    → Forgetting Day (Ebbinghaus exact)
#    └── Risk classification   → Critical / High / Moderate / Low / Good
#    ↓
#  RECOMMENDATION ENGINE
#    ├── Optimal revision day
#    ├── Sleep quality advice
#    ├── Study duration advice
#    └── Stress management tip
#    ↓
#  UI OUTPUT (8 Dashboard Tabs)
#    ├── Tab 1: Prediction Dashboard (KPIs + Gauge + Recommendations)
#    ├── Tab 2: Forgetting Curves (ML vs Theoretical + Day table)
#    ├── Tab 3: Survival Analysis (KM curves + Cox HR forest plot)
#    ├── Tab 4: Multi-Student Comparison (4 profiles simultaneously)
#    ├── Tab 5: Feature Importance (RF + Partial Dependence plots)
#    ├── Tab 6: Dataset Explorer (DT table + heatmaps)
#    ├── Tab 7: Model Performance (Tables + OOB + CV plots)
#    └── Tab 8: Methodology (Architecture + References)
#
# =============================================================================
#  KEY SCIENTIFIC CONTRIBUTIONS
# =============================================================================
#
#  1. PERSONALISED FORGETTING RATE
#     λᵢ = λ₀ + Σ αⱼ·fⱼ(xᵢⱼ)
#     Unlike classical Ebbinghaus (universal λ), each student has a unique
#     decay rate estimated from 8 observable covariates.
#
#  2. SURVIVAL ANALYSIS APPROACH
#     The forgetting event is modelled as a survival problem:
#       T = time until retention < 40%
#     Cox PH model estimates hazard ratios for each covariate, enabling
#     population-level inference about forgetting risk factors.
#
#  3. ML-ENHANCED vs. THEORETICAL COMPARISON
#     The system explicitly compares:
#       (a) Pure Ebbinghaus formula (uses ground-truth λ, R₀)
#       (b) RF-enhanced model (learns λ from covariates)
#     The ML model achieves better RMSE on held-out data by capturing
#     non-linear covariate effects that the analytical model misses.
#
#  4. INTELLIGENT RECOMMENDATION ENGINE
#     Personalised 3-dimensional advice: revision scheduling, sleep
#     optimisation, and stress management — each derived from the
#     student's specific covariate profile and predicted forgetting day.
#
# =============================================================================
#  THEORETICAL BACKGROUND
# =============================================================================
#
#  Ebbinghaus Forgetting Curve (1885):
#    R(t) = R₀ · exp(−λ · t)
#
#  Extended Personalised Model (this work):
#    λᵢ = 0.055 + 0.018·(Diffᵢ−3)/2  + topic_biasᵢ
#                + 0.016·max(0,3−Revᵢ)/3
#                + 0.010·max(0,4−StudyHrsᵢ)/4
#                + 0.012·max(0,7−SleepHrsᵢ)/7
#                + 0.008·(Stressᵢ−5)/5
#                − 0.007·(Attentionᵢ−65)/65
#                − 0.006·PriorKnowledgeᵢ/100
#                + εᵢ,  εᵢ ~ N(0, 0.004)
#
#  Forgetting Day (analytical):
#    t* = ln(R₀ / threshold) / λ
#
#  Memory Half-Life:
#    t½ = ln(2) / λ
#
# =============================================================================
#  REFERENCES
# =============================================================================
#
#  [1] Ebbinghaus, H. (1885). Über das Gedächtnis. Leipzig: Duncker & Humblot.
#  [2] Murre, J.M.J., & Dros, J. (2015). Replication and analysis of
#      Ebbinghaus' forgetting curve. PLOS ONE, 10(7).
#  [3] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.
#  [4] Cox, D.R. (1972). Regression models and life tables. JRSS-B, 34(2).
#  [5] Walker, M.P. (2017). Why We Sleep. Scribner.
#  [6] Stickgold, R. (2005). Sleep-dependent memory consolidation.
#      Nature, 437, 1272–1278.
#  [7] Friedman, J.H. (2001). Greedy function approximation: a gradient
#      boosting machine. Ann. Statist., 29(5), 1189–1232.
#  [8] de Kloet et al. (1999). Brain corticosteroid receptor balance in
#      health and disease. Endocrine Reviews, 19(3), 269–301.
#
# =============================================================================