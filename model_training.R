# =============================================================================
#  INTELLIGENT MEMORY RETENTION & FORGETTING TIME PREDICTION SYSTEM
#  IEEE-Grade Research Implementation
# =============================================================================
#  MODULE 2 : model_training.R
#  Purpose  : Full ML pipeline — regression models with k-fold CV,
#             classification, survival analysis, experimental analysis,
#             and feature importance. Covers Parts 3–6 of the specification.
#  Author   : Research ML System  |  Version : 2.0.0
# =============================================================================

# ─── 0. Dependencies ─────────────────────────────────────────────────────────
pkgs <- c("dplyr","ggplot2","tidyr","caret","randomForest",
          "gbm","corrplot","gridExtra","scales","e1071",
          "survival","survminer","reshape2","viridis",
          "pROC","ROCR","nnet")
for (p in pkgs) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
  suppressPackageStartupMessages(library(p, character.only = TRUE))
}
set.seed(2024)

# ─── 1. Load Dataset ─────────────────────────────────────────────────────────
if (!file.exists("memory_retention_dataset.csv"))
  stop("❌  Run dataset_generation.R first!")

cat("Loading dataset...\n")
memory_data <- read.csv("memory_retention_dataset.csv",
                        stringsAsFactors = FALSE)
memory_data$ForgetFlag <- factor(memory_data$ForgetFlag,
                                 levels = c("Forget","Remember"))
memory_data$RiskLevel  <- factor(memory_data$RiskLevel,
                                 levels = c("Critical","High","Moderate","Low","Minimal"))
N <- nrow(memory_data)
cat(sprintf("✅  %d rows loaded.\n\n", N))

THEME_PUB <- theme_minimal(base_size = 11) +
  theme(
    plot.title      = element_text(face = "bold", size = 12),
    plot.subtitle   = element_text(size = 9, colour = "#566573"),
    axis.title      = element_text(size = 9),
    legend.position = "bottom",
    panel.grid.minor= element_blank()
  )

# ─── 2. Feature Selection ────────────────────────────────────────────────────
FEATURES <- c("DaysSinceStudy","Revisions","StudyHours","SleepHours",
              "DifficultyLevel","AttentionScore","StressLevel","PriorKnowledge")

# Correlation matrix (numeric features + target)
cat("── Correlation Matrix ───────────────────────────────────────\n")
cor_df    <- memory_data[, c(FEATURES, "RetentionScore")]
cor_mat   <- cor(cor_df)
print(round(cor_mat, 3))

png("Figure2_CorrelationMatrix.png", width = 1000, height = 900, res = 150)
corrplot::corrplot(cor_mat, method = "color", type = "upper",
                   addCoef.col = "black", number.cex = 0.68,
                   tl.col = "black", tl.srt = 45,
                   col = colorRampPalette(c("#c0392b","white","#27ae60"))(200),
                   title = "Feature Correlation Matrix", mar = c(0,0,2,0))
dev.off()
cat("✅  Saved → Figure2_CorrelationMatrix.png\n\n")

# ─── 3. Train / Test Split (80:20, stratified on ForgetFlag) ─────────────────
set.seed(2024)
train_idx  <- caret::createDataPartition(memory_data$ForgetFlag,
                                         p = 0.80, list = FALSE)
train_data <- memory_data[ train_idx, ]
test_data  <- memory_data[-train_idx, ]
cat(sprintf("Train: %d  |  Test: %d\n\n", nrow(train_data), nrow(test_data)))

# ─── Helper metrics ──────────────────────────────────────────────────────────
rmse_fn <- function(a, p) sqrt(mean((a - p)^2))
mae_fn  <- function(a, p) mean(abs(a - p))
r2_fn   <- function(a, p) 1 - sum((a-p)^2) / sum((a - mean(a))^2)

# k-fold CV control (10-fold, 3 repeats)
ctrl_cv <- caret::trainControl(
  method      = "repeatedcv",
  number      = 10,
  repeats     = 3,
  savePredictions = "final",
  verboseIter = FALSE
)

# =============================================================================
# PART 3 — THEORETICAL MODEL vs. ML MODEL COMPARISON
# =============================================================================
cat("═══════════════════════════════════════════════════════════\n")
cat("  PART 3: THEORETICAL vs. ML MODEL\n")
cat("═══════════════════════════════════════════════════════════\n")

# Pure Theoretical Ebbinghaus Prediction (using observed R0 & Lambda)
# This is the ground-truth analytical model
test_data$Theo_Pred <- pmax(0, pmin(100,
                                    test_data$R0 * exp(-test_data$Lambda * test_data$DaysSinceStudy)
))
theo_rmse <- rmse_fn(test_data$RetentionScore, test_data$Theo_Pred)
theo_mae  <- mae_fn(test_data$RetentionScore,  test_data$Theo_Pred)
theo_r2   <- r2_fn(test_data$RetentionScore,   test_data$Theo_Pred)
cat(sprintf("Theoretical (Ebbinghaus exact): RMSE=%.3f  MAE=%.3f  R²=%.4f\n",
            theo_rmse, theo_mae, theo_r2))

# =============================================================================
# PART 4 — REGRESSION MODELS WITH 10-FOLD CROSS-VALIDATION
# =============================================================================
cat("\n═══════════════════════════════════════════════════════════\n")
cat("  PART 4: REGRESSION MODELS\n")
cat("═══════════════════════════════════════════════════════════\n")

reg_formula <- as.formula(
  paste("RetentionScore ~", paste(FEATURES, collapse = " + "))
)

# ── Model R1: Linear Regression ─────────────────────────────────────────────
cat("[R1] Linear Regression (10-fold CV)...\n")
lm_cv <- caret::train(reg_formula, data = train_data,
                      method = "lm", trControl = ctrl_cv,
                      preProcess = c("center","scale"))
lm_pred <- predict(lm_cv, test_data)
r1 <- list(
  name = "Linear Regression",
  RMSE = rmse_fn(test_data$RetentionScore, lm_pred),
  MAE  = mae_fn(test_data$RetentionScore,  lm_pred),
  R2   = r2_fn(test_data$RetentionScore,   lm_pred),
  cv_RMSE = lm_cv$results$RMSE[which.min(lm_cv$results$RMSE)],
  pred = lm_pred
)
cat(sprintf("   Test  →  RMSE=%.3f  MAE=%.3f  R²=%.4f\n",
            r1$RMSE, r1$MAE, r1$R2))
cat(sprintf("   CV    →  RMSE=%.3f (10-fold, 3 repeats)\n", r1$cv_RMSE))

# ── Model R2: Polynomial Regression (degree = 2) ────────────────────────────
cat("[R2] Polynomial Regression (deg=2)...\n")
poly_formula <- as.formula(paste(
  "RetentionScore ~",
  "poly(DaysSinceStudy,2) + poly(StudyHours,2) + poly(SleepHours,2) +",
  "poly(AttentionScore,2) + poly(StressLevel,2) + poly(PriorKnowledge,2) +",
  "Revisions + DifficultyLevel"
))
poly_cv <- caret::train(poly_formula, data = train_data,
                        method = "lm", trControl = ctrl_cv,
                        preProcess = c("center","scale"))
poly_pred <- predict(poly_cv, test_data)
r2_m <- list(
  name = "Polynomial Regression (deg=2)",
  RMSE = rmse_fn(test_data$RetentionScore, poly_pred),
  MAE  = mae_fn(test_data$RetentionScore,  poly_pred),
  R2   = r2_fn(test_data$RetentionScore,   poly_pred),
  cv_RMSE = min(poly_cv$results$RMSE),
  pred = poly_pred
)
cat(sprintf("   Test  →  RMSE=%.3f  MAE=%.3f  R²=%.4f\n",
            r2_m$RMSE, r2_m$MAE, r2_m$R2))

# ── Model R3: Random Forest Regression ──────────────────────────────────────
cat("[R3] Random Forest Regression (ntree=500)...\n")
rf_grid <- expand.grid(mtry = c(2, 3, 4, 5))
rf_cv   <- caret::train(reg_formula, data = train_data,
                        method = "rf", trControl = ctrl_cv,
                        tuneGrid = rf_grid,
                        ntree = 500, importance = TRUE)
rf_pred <- predict(rf_cv, test_data)
r3 <- list(
  name = "Random Forest",
  RMSE = rmse_fn(test_data$RetentionScore, rf_pred),
  MAE  = mae_fn(test_data$RetentionScore,  rf_pred),
  R2   = r2_fn(test_data$RetentionScore,   rf_pred),
  cv_RMSE = min(rf_cv$results$RMSE),
  best_mtry = rf_cv$bestTune$mtry,
  pred = rf_pred
)
cat(sprintf("   Test  →  RMSE=%.3f  MAE=%.3f  R²=%.4f\n",
            r3$RMSE, r3$MAE, r3$R2))
cat(sprintf("   CV    →  RMSE=%.3f  Best mtry=%d\n",
            r3$cv_RMSE, r3$best_mtry))

# ── Model R4: Gradient Boosting Machine ─────────────────────────────────────
cat("[R4] Gradient Boosting Machine (GBM)...\n")
gbm_grid <- expand.grid(
  n.trees           = c(200, 400, 600),
  interaction.depth = c(3, 5),
  shrinkage         = c(0.05, 0.01),
  n.minobsinnode    = 10
)
gbm_cv <- caret::train(reg_formula, data = train_data,
                       method = "gbm", trControl = ctrl_cv,
                       tuneGrid = gbm_grid,
                       verbose = FALSE)
gbm_pred <- predict(gbm_cv, test_data)
r4 <- list(
  name = "Gradient Boosting (GBM)",
  RMSE = rmse_fn(test_data$RetentionScore, gbm_pred),
  MAE  = mae_fn(test_data$RetentionScore,  gbm_pred),
  R2   = r2_fn(test_data$RetentionScore,   gbm_pred),
  cv_RMSE = min(gbm_cv$results$RMSE),
  pred = gbm_pred
)
cat(sprintf("   Test  →  RMSE=%.3f  MAE=%.3f  R²=%.4f\n",
            r4$RMSE, r4$MAE, r4$R2))

# ── Regression Comparison Table ──────────────────────────────────────────────
reg_comparison <- data.frame(
  Model    = c("Theoretical (Ebbinghaus)",
               r1$name, r2_m$name, r3$name, r4$name),
  Test_RMSE = round(c(theo_rmse, r1$RMSE, r2_m$RMSE, r3$RMSE, r4$RMSE), 3),
  Test_MAE  = round(c(theo_mae,  r1$MAE,  r2_m$MAE,  r3$MAE,  r4$MAE),  3),
  Test_R2   = round(c(theo_r2,   r1$R2,   r2_m$R2,   r3$R2,   r4$R2),   4),
  CV_RMSE   = round(c(NA, r1$cv_RMSE, r2_m$cv_RMSE, r3$cv_RMSE, r4$cv_RMSE), 3)
)
reg_comparison <- reg_comparison[order(reg_comparison$Test_RMSE), ]

cat("\n── Table 1: Regression Model Comparison ─────────────────────\n")
print(reg_comparison, row.names = FALSE)
saveRDS(reg_comparison, "reg_comparison_table.rds")

# ── Actual vs Predicted plot ─────────────────────────────────────────────────
avp_df <- data.frame(
  Actual = rep(test_data$RetentionScore, 4),
  Predicted = c(r1$pred, r2_m$pred, r3$pred, r4$pred),
  Model = rep(c("Linear","Polynomial","Random Forest","GBM"), each = nrow(test_data))
)

p_avp <- ggplot(avp_df, aes(Actual, Predicted)) +
  geom_point(alpha = 0.35, colour = "#2980b9", size = 0.9) +
  geom_abline(slope = 1, intercept = 0, colour = "#e74c3c",
              linewidth = 0.9, linetype = "dashed") +
  facet_wrap(~Model, ncol = 2) +
  labs(title = "Fig. 7  Actual vs. Predicted Retention — All Regression Models",
       x = "Actual Retention (%)", y = "Predicted Retention (%)") +
  THEME_PUB

ggsave("Figure7_Actual_vs_Predicted.png", p_avp, width=10, height=8, dpi=200)
cat("\n✅  Fig 7 saved → Figure7_Actual_vs_Predicted.png\n")

# ── Feature Importance (Random Forest) ───────────────────────────────────────
rf_final <- randomForest::randomForest(
  reg_formula, data = train_data,
  ntree = 500, mtry = r3$best_mtry,
  importance = TRUE
)
imp_df <- as.data.frame(randomForest::importance(rf_final, type = 1))
imp_df$Feature    <- rownames(imp_df)
imp_df$Importance <- imp_df[, 1]
imp_df            <- imp_df[order(imp_df$Importance, decreasing = TRUE), ]

p_imp <- ggplot(imp_df, aes(reorder(Feature, Importance),
                            Importance, fill = Importance)) +
  geom_col(width = 0.65, show.legend = FALSE) +
  coord_flip() +
  scale_fill_gradient(low = "#85c1e9", high = "#1a5276") +
  geom_text(aes(label = round(Importance, 2)),
            hjust = -0.1, size = 3.2) +
  expand_limits(x = c(0, max(imp_df$Importance) * 1.15)) +
  labs(title = "Fig. 8  Random Forest Feature Importance (% IncMSE)",
       subtitle = "Higher value = more important predictor",
       x = NULL, y = "% Increase in MSE") +
  THEME_PUB

ggsave("Figure8_FeatureImportance.png", p_imp, width=8, height=5, dpi=200)
cat("✅  Fig 8 saved → Figure8_FeatureImportance.png\n")

# Save models
saveRDS(rf_final,  "rf_regression_model.rds")
saveRDS(rf_cv,     "rf_cv_model.rds")
saveRDS(gbm_cv,    "gbm_cv_model.rds")
saveRDS(lm_cv,     "lm_cv_model.rds")
saveRDS(imp_df,    "feature_importance.rds")

# =============================================================================
# PART 4B — CLASSIFICATION MODELS
# =============================================================================
cat("\n═══════════════════════════════════════════════════════════\n")
cat("  PART 4B: CLASSIFICATION — ForgetFlag Prediction\n")
cat("═══════════════════════════════════════════════════════════\n")

clf_formula <- as.formula(
  paste("ForgetFlag ~", paste(FEATURES, collapse = " + "))
)

# Control with probability output for ROC curve
ctrl_clf <- caret::trainControl(
  method          = "repeatedcv",
  number          = 10,
  repeats         = 3,
  classProbs      = TRUE,
  summaryFunction = caret::twoClassSummary,
  savePredictions = "final"
)

# ── C1: Logistic Regression ──────────────────────────────────────────────────
cat("[C1] Logistic Regression (10-fold CV)...\n")
lr_cv <- caret::train(clf_formula, data = train_data,
                      method = "glm", family = "binomial",
                      trControl = ctrl_clf,
                      metric = "ROC",
                      preProcess = c("center","scale"))
lr_pred       <- predict(lr_cv, test_data)
lr_prob       <- predict(lr_cv, test_data, type = "prob")[,"Forget"]
lr_conf       <- caret::confusionMatrix(lr_pred, test_data$ForgetFlag,
                                        positive = "Forget")

# ── C2: Random Forest Classifier ────────────────────────────────────────────
cat("[C2] Random Forest Classifier (10-fold CV)...\n")
rfc_grid <- expand.grid(mtry = c(2,3,4,5))
rfc_cv   <- caret::train(clf_formula, data = train_data,
                         method = "rf",
                         trControl = ctrl_clf,
                         tuneGrid  = rfc_grid,
                         ntree = 500, metric = "ROC")
rfc_pred  <- predict(rfc_cv, test_data)
rfc_prob  <- predict(rfc_cv, test_data, type = "prob")[,"Forget"]
rfc_conf  <- caret::confusionMatrix(rfc_pred, test_data$ForgetFlag,
                                    positive = "Forget")

# ── Classification Metrics Summary ──────────────────────────────────────────
extract_clf_metrics <- function(conf, prob, actual, name) {
  cm  <- conf$table
  tp  <- cm["Forget","Forget"]
  tn  <- cm["Remember","Remember"]
  fp  <- cm["Forget","Remember"]
  fn  <- cm["Remember","Forget"]
  roc_obj <- pROC::roc(as.numeric(actual == "Forget"), prob,
                       quiet = TRUE)
  data.frame(
    Model     = name,
    Accuracy  = round(conf$overall["Accuracy"], 4),
    Precision = round(conf$byClass["Precision"], 4),
    Recall    = round(conf$byClass["Sensitivity"], 4),
    F1        = round(conf$byClass["F1"], 4),
    AUC       = round(as.numeric(pROC::auc(roc_obj)), 4),
    stringsAsFactors = FALSE
  )
}

clf_comparison <- rbind(
  extract_clf_metrics(lr_conf,  lr_prob,  test_data$ForgetFlag,
                      "Logistic Regression"),
  extract_clf_metrics(rfc_conf, rfc_prob, test_data$ForgetFlag,
                      "Random Forest Classifier")
)

cat("\n── Table 2: Classification Model Comparison ─────────────────\n")
print(clf_comparison, row.names = FALSE)
saveRDS(clf_comparison, "clf_comparison_table.rds")
saveRDS(rfc_cv, "rf_classification_model.rds")

# ── Confusion Matrix Heatmaps ────────────────────────────────────────────────
plot_cm <- function(conf_tbl, title_str) {
  df <- as.data.frame(conf_tbl)
  df$Fill <- df$Predicted == df$Actual
  ggplot(df, aes(Actual, Predicted, fill = Fill)) +
    geom_tile(colour = "white", linewidth = 1.5) +
    geom_text(aes(label = Freq), size = 9, fontface = "bold") +
    scale_fill_manual(values = c(`TRUE` = "#2ecc71",
                                 `FALSE`= "#e74c3c"),
                      guide = "none") +
    labs(title = title_str, x = "Actual", y = "Predicted") +
    theme_minimal(base_size = 13) +
    theme(plot.title = element_text(face = "bold", size = 11))
}

cm1 <- plot_cm(lr_conf$table,  "Logistic Regression")
cm2 <- plot_cm(rfc_conf$table, "Random Forest Classifier")

fig_cm <- gridExtra::grid.arrange(cm1, cm2, ncol = 2,
                                  top = grid::textGrob("Fig. 9  Confusion Matrices — Classification Models",
                                                       gp = grid::gpar(fontface="bold", fontsize=12)))
ggsave("Figure9_ConfusionMatrices.png", fig_cm, width=10, height=5, dpi=200)
cat("✅  Fig 9 saved → Figure9_ConfusionMatrices.png\n")

# ── ROC Curves ───────────────────────────────────────────────────────────────
roc_lr  <- pROC::roc(test_data$ForgetFlag, lr_prob,  levels=c("Remember","Forget"), quiet=TRUE)
roc_rfc <- pROC::roc(test_data$ForgetFlag, rfc_prob, levels=c("Remember","Forget"), quiet=TRUE)

roc_df <- rbind(
  data.frame(FPR=1-roc_lr$specificities,
             TPR=roc_lr$sensitivities,
             Model="Logistic Regression"),
  data.frame(FPR=1-roc_rfc$specificities,
             TPR=roc_rfc$sensitivities,
             Model="Random Forest")
)

p_roc <- ggplot(roc_df, aes(FPR, TPR, colour = Model)) +
  geom_line(linewidth = 1.2) +
  geom_abline(slope = 1, intercept = 0,
              linetype = "dashed", colour = "grey60") +
  annotate("text", x = 0.6, y = 0.25,
           label = paste0("LR  AUC = ", round(pROC::auc(roc_lr), 3),
                          "\nRF  AUC = ", round(pROC::auc(roc_rfc), 3)),
           size = 3.8) +
  scale_colour_manual(values = c("#e74c3c","#2980b9")) +
  labs(title = "Fig. 10  ROC Curves — Classification Models",
       x = "False Positive Rate", y = "True Positive Rate") +
  THEME_PUB

ggsave("Figure10_ROC_Curves.png", p_roc, width=7, height=5, dpi=200)
cat("✅  Fig 10 saved → Figure10_ROC_Curves.png\n")

# =============================================================================
# PART 5 — SURVIVAL ANALYSIS: Time-to-Forgetting
# =============================================================================
cat("\n═══════════════════════════════════════════════════════════\n")
cat("  PART 5: SURVIVAL ANALYSIS — Time-to-Forgetting\n")
cat("═══════════════════════════════════════════════════════════\n")

# Survival setup:
#   event     = ForgetFlag == "Forget"   (1 = forgotten, 0 = censored)
#   time      = DaysSinceStudy           (time to event or censoring)
#
# Interpretation: We model how long a student retains a topic before
# their retention falls below the 40% threshold — analogous to
# time-to-event in clinical survival analysis.

memory_data$event_surv  <- as.integer(memory_data$ForgetFlag == "Forget")
memory_data$time_surv   <- memory_data$DaysSinceStudy

# Create survival object
surv_obj <- survival::Surv(memory_data$time_surv,
                           memory_data$event_surv)

# ── Kaplan-Meier curves by Difficulty Level ──────────────────────────────────
cat("Fitting Kaplan-Meier estimator...\n")
km_diff <- survival::survfit(
  surv_obj ~ DifficultyLevel, data = memory_data
)

p_km <- survminer::ggsurvplot(
  km_diff,
  data         = memory_data,
  pval         = TRUE,
  conf.int     = TRUE,
  risk.table   = TRUE,
  risk.table.col = "strata",
  palette      = viridis::viridis(5),
  legend.labs  = paste0("Difficulty ", 1:5),
  xlab         = "Days Since Study",
  ylab         = "Retention Probability S(t)",
  title        = "Fig. 11  Kaplan-Meier Survival Curves by Difficulty Level",
  subtitle     = "S(t) = probability that retention remains ≥ 40% at day t",
  ggtheme      = THEME_PUB,
  risk.table.height = 0.25
)

ggsave("Figure11_KaplanMeier.png",
       print(p_km), width = 9, height = 7, dpi = 200)
cat("✅  Fig 11 saved → Figure11_KaplanMeier.png\n")

# ── Cox Proportional Hazards Model ───────────────────────────────────────────
cat("Fitting Cox Proportional Hazards Model...\n")

cox_model <- survival::coxph(
  survival::Surv(time_surv, event_surv) ~
    DaysSinceStudy + Revisions + StudyHours + SleepHours +
    DifficultyLevel + AttentionScore + StressLevel + PriorKnowledge,
  data = memory_data
)

cat("\n── Cox PH Model Summary ──────────────────────────────────\n")
print(summary(cox_model))

# Extract hazard ratios
cox_df <- data.frame(
  Feature  = names(cox_model$coefficients),
  HR       = exp(cox_model$coefficients),
  CI_lower = exp(confint(cox_model)[,1]),
  CI_upper = exp(confint(cox_model)[,2]),
  pvalue   = summary(cox_model)$coefficients[,"Pr(>|z|)"]
)
cox_df <- cox_df[order(cox_df$HR, decreasing = TRUE), ]

cat("\n── Table 3: Cox PH Hazard Ratios ─────────────────────────\n")
print(cox_df, row.names = FALSE)
saveRDS(cox_df,    "cox_hazard_ratios.rds")
saveRDS(cox_model, "cox_model.rds")

# ── Forest Plot of Hazard Ratios ─────────────────────────────────────────────
p_cox <- ggplot(cox_df,
                aes(HR, reorder(Feature, HR),
                    xmin = CI_lower, xmax = CI_upper,
                    colour = HR > 1)) +
  geom_point(size = 4) +
  geom_errorbarh(height = 0.3, linewidth = 0.8) +
  geom_vline(xintercept = 1, linetype = "dashed",
             colour = "grey40", linewidth = 0.8) +
  scale_colour_manual(values = c(`TRUE` = "#e74c3c",
                                 `FALSE`= "#27ae60"),
                      labels = c("Protective","Risk factor"),
                      name   = "") +
  labs(title    = "Fig. 12  Cox PH Hazard Ratios (95% CI)",
       subtitle = "HR > 1 = increases forgetting hazard; HR < 1 = protective",
       x = "Hazard Ratio (HR)", y = NULL) +
  THEME_PUB

ggsave("Figure12_CoxHazardRatios.png", p_cox, width=8, height=5, dpi=200)
cat("✅  Fig 12 saved → Figure12_CoxHazardRatios.png\n")

# ── Predicted Survival Curves vs. Regression-based Forgetting Day ────────────
# Compare Cox predicted median survival vs analytical forgetting day
cat("\n── Comparison: Cox Survival vs. Analytical Forgetting Day ──\n")
cox_surv <- survival::survfit(cox_model, newdata = test_data[1:5,])
comp_df  <- data.frame(
  Student         = test_data$StudentID[1:5],
  Analytical_Day  = round(test_data$ForgettingDayAnalytical[1:5], 1),
  Actual_Retention= round(test_data$RetentionScore[1:5], 1),
  DaysSince       = test_data$DaysSinceStudy[1:5]
)
print(comp_df)

# =============================================================================
# PART 6 — EXPERIMENTAL ANALYSIS
# =============================================================================
cat("\n═══════════════════════════════════════════════════════════\n")
cat("  PART 6: EXPERIMENTAL ANALYSIS\n")
cat("═══════════════════════════════════════════════════════════\n")

# ── Experiment 1: Effect of Revisions on Retention ──────────────────────────
cat("Experiment 1: Revisions × Retention\n")
exp1 <- memory_data %>%
  dplyr::group_by(Revisions) %>%
  dplyr::summarise(
    MeanRetention = mean(RetentionScore),
    SD   = sd(RetentionScore),
    SE   = sd(RetentionScore)/sqrt(n()),
    MeanHL= mean(HalfLifeDays),
    n    = n(),
    .groups = "drop"
  )
cat("\nRevision Summary:\n"); print(exp1)

# One-way ANOVA
anova_rev <- aov(RetentionScore ~ factor(Revisions), data = memory_data)
cat("\nANOVA p-value:", summary(anova_rev)[[1]]["Pr(>F)"][[1]][1], "\n")

p_exp1 <- ggplot(exp1, aes(factor(Revisions), MeanRetention)) +
  geom_col(aes(fill = MeanRetention), width = 0.6, show.legend = FALSE) +
  geom_errorbar(aes(ymin = MeanRetention - 1.96*SE,
                    ymax = MeanRetention + 1.96*SE),
                width = 0.25, colour = "#2c3e50") +
  geom_text(aes(label = paste0(round(MeanRetention,1),"%")),
            vjust = -0.8, size = 3.2, fontface = "bold") +
  scale_fill_gradient(low = "#e74c3c", high = "#27ae60") +
  labs(title    = "Experiment 1: Effect of Revisions on Mean Retention",
       subtitle = paste0("One-way ANOVA: p = ",
                         round(summary(anova_rev)[[1]]["Pr(>F)"][[1]][1], 4)),
       x = "Number of Revisions", y = "Mean Retention Score (%)") +
  THEME_PUB

# ── Experiment 2: Effect of Sleep on Retention ──────────────────────────────
cat("\nExperiment 2: Sleep × Retention\n")
memory_data$SleepGroup <- cut(memory_data$SleepHours,
                              breaks = c(2, 5, 6.5, 8, 12),
                              labels = c("<5h (Severe)","5–6.5h (Mild)","6.5–8h (Normal)","8h+ (Optimal)"),
                              right  = TRUE
)

exp2 <- memory_data %>%
  dplyr::group_by(SleepGroup) %>%
  dplyr::summarise(
    MeanRetention = mean(RetentionScore),
    SE = sd(RetentionScore)/sqrt(n()),
    ForgetRate = mean(ForgetFlag=="Forget")*100,
    .groups = "drop"
  )
cat("\nSleep Group Summary:\n"); print(exp2)

anova_sleep <- aov(RetentionScore ~ SleepGroup, data = memory_data)

p_exp2 <- ggplot(memory_data, aes(SleepGroup, RetentionScore,
                                  fill = SleepGroup)) +
  geom_violin(trim = FALSE, alpha = 0.7, colour = "white") +
  geom_boxplot(width = 0.12, fill = "white", outlier.size = 0.5) +
  geom_hline(yintercept = 40, linetype = "dashed",
             colour = "#e74c3c", linewidth = 0.7) +
  scale_fill_viridis_d(option = "cividis", guide = "none") +
  labs(title    = "Experiment 2: Sleep Quality vs. Retention Score",
       subtitle = paste0("ANOVA: p = ",
                         round(summary(anova_sleep)[[1]]["Pr(>F)"][[1]][1], 4)),
       x = "Sleep Group", y = "Retention Score (%)") +
  THEME_PUB

# ── Experiment 3: Effect of Difficulty Level ─────────────────────────────────
cat("\nExperiment 3: Difficulty × Retention × Forgetting Rate\n")
exp3 <- memory_data %>%
  dplyr::group_by(DifficultyLevel) %>%
  dplyr::summarise(
    MeanRetention = mean(RetentionScore),
    ForgetRate    = mean(ForgetFlag=="Forget")*100,
    MeanLambda    = mean(Lambda),
    SE_Ret = sd(RetentionScore)/sqrt(n()),
    .groups = "drop"
  )
cat("\nDifficulty Summary:\n"); print(exp3)

p_exp3a <- ggplot(exp3, aes(factor(DifficultyLevel), MeanRetention,
                            fill = MeanRetention)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  geom_errorbar(aes(ymin = MeanRetention-1.96*SE_Ret,
                    ymax = MeanRetention+1.96*SE_Ret),
                width = 0.25, colour = "#2c3e50") +
  scale_fill_gradient(low = "#e74c3c", high = "#27ae60") +
  labs(title = "Experiment 3a: Difficulty vs. Retention",
       x = "Difficulty Level (1=Easy → 5=Hard)",
       y = "Mean Retention (%)") +
  THEME_PUB

p_exp3b <- ggplot(exp3, aes(factor(DifficultyLevel), ForgetRate,
                            fill = ForgetRate)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  geom_text(aes(label=paste0(round(ForgetRate,1),"%")),
            vjust=-0.4, size=3.2, fontface="bold") +
  scale_fill_gradient(low = "#27ae60", high = "#e74c3c") +
  labs(title = "Experiment 3b: Difficulty vs. Forget Rate",
       x = "Difficulty Level", y = "Forgetting Rate (%)") +
  THEME_PUB

# ── Experiment 4: Interaction — Sleep × Difficulty ────────────────────────
p_exp4 <- ggplot(memory_data,
                 aes(SleepHours, RetentionScore,
                     colour = factor(DifficultyLevel))) +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE,
              linewidth = 1.2) +
  geom_hline(yintercept = 40, linetype = "dashed",
             colour = "#e74c3c", linewidth = 0.6) +
  scale_colour_viridis_d(option = "plasma", direction = -1,
                         name = "Difficulty") +
  labs(title = "Experiment 4: Sleep × Difficulty Interaction on Retention",
       subtitle = "Each line = difficulty-stratified regression slope",
       x = "Sleep Hours", y = "Retention Score (%)") +
  THEME_PUB

# ── Save experimental figures ─────────────────────────────────────────────────
fig_exp <- gridExtra::grid.arrange(p_exp1, p_exp2, p_exp3a, p_exp3b,
                                   p_exp4, p_imp, ncol = 2)
ggsave("Figure13_Experimental_Analysis.png", fig_exp,
       width = 14, height = 20, dpi = 200)
cat("✅  Fig 13 saved → Figure13_Experimental_Analysis.png\n")

# ── Individual saves ─────────────────────────────────────────────────────────
ggsave("Fig_Exp1_Revisions.png",  p_exp1,  width=7, height=4, dpi=300)
ggsave("Fig_Exp2_Sleep.png",      p_exp2,  width=8, height=5, dpi=300)
ggsave("Fig_Exp3a_Difficulty.png",p_exp3a, width=7, height=4, dpi=300)

# =============================================================================
# FORGETTING DAY PREDICTION  (ML-based, used by app.R)
# =============================================================================

#' predict_forgetting_day()
#' Sweeps days 1–horizon using the trained RF model and finds
#' the first day retention drops below `threshold`.
#'
#' @param model     Trained caret or randomForest regression model
#' @param params    Named list of all feature values (DaysSinceStudy overridden)
#' @param threshold Forget threshold (default 40)
#' @param horizon   Days to project (default 60)
#' @return List: forget_day, predictions, days, recommendation, risk_score
predict_forgetting_day <- function(model, params,
                                   threshold = 40,
                                   horizon   = 60) {
  days <- seq_len(horizon)
  preds <- sapply(days, function(d) {
    r <- as.data.frame(as.list(params))
    r$DaysSinceStudy <- d
    val <- tryCatch(
      predict(model, r),
      error = function(e) NA_real_
    )
    max(0, min(100, as.numeric(val)[1]))
  })
  preds[is.na(preds)] <- 0
  
  forget_idx <- which(preds < threshold)
  forget_day <- if (length(forget_idx)) min(forget_idx) else horizon + 1
  
  # Analytical reference using lambda estimation
  # Estimated lambda from current day's prediction
  cur_pred   <- preds[1]
  est_lambda <- if (cur_pred > 0) -log(cur_pred / 100) / 1 else 0.06
  analytical <- round(log(100 / threshold) / max(est_lambda, 0.001), 1)
  
  # Risk score: 0 (minimal) – 100 (critical)
  risk_score <- max(0, min(100,
                           100 * (1 - preds[min(params$DaysSinceStudy, horizon)] / 100)
  ))
  
  # Personalised recommendation
  rec <- dplyr::case_when(
    forget_day <= 3              ~ list(
      msg    = "🚨 CRITICAL — Your memory is about to collapse! Revise immediately today.",
      action = "Revise NOW. Spend ≥ 2 hours on this topic and get 8h sleep tonight.",
      level  = "Critical"),
    forget_day <= 7              ~ list(
      msg    = "🔴 HIGH RISK — Significant forgetting expected within a week.",
      action = "Schedule a 90-minute revision session within the next 2 days.",
      level  = "High"),
    forget_day <= 14             ~ list(
      msg    = "🟠 MODERATE — Weekly revision recommended.",
      action = "Revise in 5–7 days using active recall. Consider mind-mapping.",
      level  = "Moderate"),
    forget_day <= 30             ~ list(
      msg    = "🟡 LOW RISK — Retention is stable but declining.",
      action = "Schedule a revision in 2 weeks. Flashcards are sufficient.",
      level  = "Low"),
    forget_day <= horizon        ~ list(
      msg    = "🟢 GOOD — Memory is well-consolidated.",
      action = "Monthly review is sufficient. Focus on other topics.",
      level  = "Good"),
    TRUE                         ~ list(
      msg    = "✅ EXCELLENT — Outstanding retention trajectory.",
      action = "You have excellent retention. Light monthly review only.",
      level  = "Excellent")
  )
  
  list(
    forget_day   = forget_day,
    analytical   = analytical,
    predictions  = preds,
    days         = days,
    risk_score   = round(risk_score, 1),
    rec_msg      = rec$msg,
    rec_action   = rec$action,
    rec_level    = rec$level
  )
}

saveRDS(predict_forgetting_day, "predict_fd_function.rds")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  MODULE 2 COMPLETE — SUMMARY                             ║\n")
cat("╠══════════════════════════════════════════════════════════╣\n")
cat("║  REGRESSION MODELS (10-fold CV, 3 repeats)              ║\n")
cat("║  ─────────────────────────────────────────────────────  ║\n")
for (i in seq_len(nrow(reg_comparison))) {
  cat(sprintf("║  %-33s  RMSE=%.3f  R²=%.4f  ║\n",
              reg_comparison$Model[i],
              reg_comparison$Test_RMSE[i],
              reg_comparison$Test_R2[i]))
}
cat("║                                                          ║\n")
cat("║  CLASSIFICATION MODELS                                   ║\n")
cat("║  ─────────────────────────────────────────────────────  ║\n")
for (i in seq_len(nrow(clf_comparison))) {
  cat(sprintf("║  %-30s  Acc=%.3f  AUC=%.3f  ║\n",
              clf_comparison$Model[i],
              clf_comparison$Accuracy[i],
              clf_comparison$AUC[i]))
}
cat("╚══════════════════════════════════════════════════════════╝\n")
cat("\n✅  MODULE 2 COMPLETE — Next: app.R\n\n")