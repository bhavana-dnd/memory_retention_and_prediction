# =============================================================================
#  INTELLIGENT MEMORY RETENTION & FORGETTING TIME PREDICTION SYSTEM
#  IEEE-Grade Research Implementation — Ebbinghaus Forgetting Curve
# =============================================================================
#  MODULE 1 : dataset_generation.R
#  Purpose  : Construct a publication-quality synthetic dataset that
#             faithfully implements personalised Ebbinghaus forgetting
#             dynamics with heterogeneous student covariates.
#  Author   : Research ML System  |  Version : 2.0.0
# =============================================================================
#
# THEORETICAL BACKGROUND
# ──────────────────────
# Hermann Ebbinghaus (1885) demonstrated that retention follows:
#
#     R(t) = R₀ · exp(−λ · t)
#
#   R(t)  — retention score at time t (expressed as percentage 0–100)
#   R₀    — initial retention (encoding quality at t = 0)
#   λ     — personalised forgetting rate (units: day⁻¹)
#   t     — days elapsed since the initial study event
#
# Limitation of the classical model: λ is treated as a universal constant,
# ignoring inter-individual variation.  Here we derive λᵢ per student from
# observable behavioural and cognitive covariates, extending the classical
# model to a personalised framework suitable for adaptive learning systems.
#
# =============================================================================

# ─── 0. Package Management ───────────────────────────────────────────────────
pkgs <- c("dplyr","ggplot2","tidyr","gridExtra","scales",
          "viridis","ggridges","reshape2")
for (p in pkgs) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
  suppressPackageStartupMessages(library(p, character.only = TRUE))
}
set.seed(2024)      # Reproducibility seed (cite in Methods section)

# ─── 1. Constants ────────────────────────────────────────────────────────────
N         <- 800      # Sample size — sufficient power for 10-feature regression
THRESHOLD <- 40       # Forget threshold (%): below this = "Forgotten"

# Academic subjects with domain-specific intrinsic difficulty bias (Δλ)
TOPIC_INFO <- data.frame(
  Topic = c("Mathematics","Physics","Organic Chemistry","Cell Biology",
            "World History","Economic Theory","Computer Science",
            "Literature","Geography","Philosophy"),
  TopicBias = c(0.015, 0.013, 0.014, 0.010,
                0.007, 0.009, 0.011,
                0.005, 0.006, 0.008),
  stringsAsFactors = FALSE
)

# ─── 2. Covariate Simulation ─────────────────────────────────────────────────
# Each covariate is drawn from a distribution validated against educational
# research literature.

student_ids    <- paste0("STU", sprintf("%04d", sample(1:200, N, replace = TRUE)))
topic_col      <- sample(TOPIC_INFO$Topic, N, replace = TRUE)
topic_bias_vec <- TOPIC_INFO$TopicBias[match(topic_col, TOPIC_INFO$Topic)]

# t — extended to 60 days to capture full decay dynamics
days_since_study <- sample(1:60, N, replace = TRUE)

# Revisions — zero-inflated: most students revise 0–2 times
revisions <- sample(0:6, N, replace = TRUE,
                    prob = c(0.22, 0.25, 0.20, 0.14, 0.10, 0.06, 0.03))

# Study hours — right-skewed Gamma; mean ≈ 3.3 h
study_hours <- pmax(0.5, pmin(10, round(rgamma(N, 2.8, 0.85), 1)))

# Sleep hours — approximately normal; CDC adult mean ≈ 7 h
sleep_hours <- pmax(3, pmin(11, round(rnorm(N, 7, 1.1), 1)))

# Difficulty — ordinal 1–5, unimodal at 3
difficulty_level <- sample(1:5, N, replace = TRUE,
                           prob = c(0.10, 0.20, 0.35, 0.25, 0.10))

# Attention score — beta distribution scaled to [30, 100]; mean ≈ 70
attention_score <- pmax(30, pmin(100, round(rbeta(N, 5, 2.5) * 70 + 30, 1)))

# Stress level — gamma scaled to [1, 10]; mean ≈ 5.8
stress_level <- pmax(1, pmin(10, round(rgamma(N, 2.2, 0.38), 1)))

# Prior knowledge — normal [0, 100]; represents schema strength
prior_knowledge <- pmax(0, pmin(100, round(rnorm(N, 50, 18), 1)))

# Learning style — categorical (VARK model)
learning_style <- sample(c("Visual","Auditory","ReadWrite","Kinesthetic"),
                         N, replace = TRUE,
                         prob = c(0.35, 0.25, 0.25, 0.15))

# ─── 3. Personalised Forgetting Rate  λᵢ ─────────────────────────────────────
#
# λᵢ = λ₀
#     + α₁·(Difficulty − 3)/2          [harder topics decay faster]
#     + α₂·TopicBiasᵢ                  [domain-specific penalty]
#     + α₃·max(0, 3−Revisions)/3       [each revision slows decay]
#     + α₄·max(0, 4−StudyHours)/4      [under-study penalty]
#     + α₅·max(0, 7−SleepHours)/7      [sleep deprivation penalty]
#     + α₆·(Stress − 5)/5              [cortisol impairs consolidation]
#     − α₇·(Attention − 65)/65         [focused encoding reduces λ]
#     − α₈·PriorKnowledge/100          [schema lowers new λ]
#     + ε   ε ~ N(0, 0.004)

lambda_raw <-
  0.055 +                                            # λ₀  population base
  0.018 * (difficulty_level - 3) / 2 +              # α₁
  topic_bias_vec +                                   # α₂
  0.016 * pmax(0, 3 - revisions)    / 3 +            # α₃
  0.010 * pmax(0, 4 - study_hours)  / 4 +            # α₄
  0.012 * pmax(0, 7 - sleep_hours)  / 7 +            # α₅
  0.008 * (stress_level - 5)        / 5 -            # α₆
  0.007 * (attention_score - 65)    / 65 -           # α₇
  0.006 * prior_knowledge           / 100 +          # α₈
  rnorm(N, 0, 0.004)                                 # ε

lambda_personal <- pmax(0.012, pmin(0.28, lambda_raw))

# ─── 4. Initial Retention  R₀ ────────────────────────────────────────────────
# R₀ = initial encoding strength; determined by study quality at t = 0

R0_raw <-
  78 +
  study_hours    * 2.8 +
  (attention_score - 65) * 0.18 +
  revisions      * 2.2 +
  prior_knowledge * 0.08 -
  (difficulty_level - 3) * 2.5 -
  (sleep_hours < 6) * 6 +
  rnorm(N, 0, 2.5)

R0 <- pmax(45, pmin(100, R0_raw))

# ─── 5. Retention Score  R(t) ────────────────────────────────────────────────

# Base Ebbinghaus decay
retention_base  <- R0 * exp(-lambda_personal * days_since_study)

# Spaced-repetition bonus: each revision partially resets the curve
revision_bonus  <- revisions * 2.8 * exp(-0.04 * days_since_study)

# Sleep consolidation bonus (post-study sleep boosts memory trace)
sleep_bonus     <- (sleep_hours >= 7) * 2.0 + (sleep_hours >= 8) * 1.5

# Heteroscedastic measurement noise (σ grows slightly over time)
sigma_noise     <- 2.5 + 0.06 * days_since_study
retention_score <- pmax(0, pmin(100,
                                round(retention_base + revision_bonus + sleep_bonus + rnorm(N, 0, sigma_noise), 2)
))

# ─── 6. Target Variables ─────────────────────────────────────────────────────

# Binary classification target
forget_flag <- factor(
  ifelse(retention_score < THRESHOLD, "Forget", "Remember"),
  levels = c("Forget", "Remember")
)

# 5-level ordinal risk (for multi-class experiments)
risk_level <- cut(retention_score,
                  breaks = c(-Inf, 20, 40, 60, 80, Inf),
                  labels = c("Critical","High","Moderate","Low","Minimal"),
                  right  = FALSE
)

# Analytical half-life: day when R(t) reaches R₀/2
half_life_days <- round(log(2) / lambda_personal, 2)

# Forgetting day: day when R(t) drops below THRESHOLD (analytical)
# Solve: R₀ · exp(−λ · t*) = 40  →  t* = ln(R₀/40) / λ
forgetting_day_analytical <- round(log(R0 / THRESHOLD) / lambda_personal, 2)
forgetting_day_analytical <- pmax(0, pmin(200, forgetting_day_analytical))

# ─── 7. Assemble Dataset ─────────────────────────────────────────────────────
memory_data <- data.frame(
  StudentID              = student_ids,
  Topic                  = topic_col,
  LearningStyle          = learning_style,
  DaysSinceStudy         = days_since_study,
  Revisions              = revisions,
  StudyHours             = study_hours,
  SleepHours             = sleep_hours,
  DifficultyLevel        = difficulty_level,
  AttentionScore         = attention_score,
  StressLevel            = stress_level,
  PriorKnowledge         = prior_knowledge,
  Lambda                 = round(lambda_personal, 5),
  R0                     = round(R0, 2),
  HalfLifeDays           = half_life_days,
  ForgettingDayAnalytical= forgetting_day_analytical,
  RetentionScore         = retention_score,
  ForgetFlag             = forget_flag,
  RiskLevel              = risk_level,
  stringsAsFactors       = FALSE
)

# ─── 8. Validation Summary ───────────────────────────────────────────────────
cat("\n╔══════════════════════════════════════════════════════════╗\n")
cat("║  DATASET VALIDATION REPORT                               ║\n")
cat("╠══════════════════════════════════════════════════════════╣\n")
cat(sprintf("║  Observations      : %d                               ║\n", N))
cat(sprintf("║  Unique Students   : %d                               ║\n", length(unique(memory_data$StudentID))))
cat(sprintf("║  Forget Rate       : %.1f %%                           ║\n", mean(memory_data$ForgetFlag=="Forget")*100))
cat(sprintf("║  Mean Retention    : %.2f %%                           ║\n", mean(memory_data$RetentionScore)))
cat(sprintf("║  Mean λ            : %.5f                           ║\n", mean(memory_data$Lambda)))
cat(sprintf("║  Mean Half-Life    : %.1f days                         ║\n", mean(memory_data$HalfLifeDays)))
cat(sprintf("║  Mean Forget Day   : %.1f days (analytical)             ║\n", mean(memory_data$ForgettingDayAnalytical)))
cat("╚══════════════════════════════════════════════════════════╝\n\n")

cat("── Numeric summary ─────────────────────────────────────────\n")
print(summary(memory_data[, c("RetentionScore","Lambda","HalfLifeDays",
                              "DaysSinceStudy","StudyHours","SleepHours")]))

# ─── 9. Save ─────────────────────────────────────────────────────────────────
write.csv(memory_data, "memory_retention_dataset.csv", row.names = FALSE)
cat("\n✅  Saved → memory_retention_dataset.csv\n")

# ─── 10. Publication-Quality EDA Figures ─────────────────────────────────────
THEME_PUB <- theme_minimal(base_size = 11) +
  theme(
    plot.title       = element_text(face = "bold", size = 12, colour = "#1a252f"),
    plot.subtitle    = element_text(size = 9,  colour = "#566573"),
    axis.title       = element_text(size = 9),
    legend.position  = "bottom",
    legend.key.size  = unit(0.4, "cm"),
    panel.grid.minor = element_blank()
  )

# ── Fig 1: Theory vs. Data ─────────────────────────────────────────────────
th_df <- expand.grid(DaysSinceStudy = 1:60, DifficultyLevel = 1:5) %>%
  dplyr::mutate(
    lam = 0.055 + (DifficultyLevel - 3) * 0.018 / 2,
    Ret = pmax(0, 85 * exp(-lam * DaysSinceStudy))
  )

p1 <- ggplot() +
  geom_point(data = memory_data,
             aes(DaysSinceStudy, RetentionScore,
                 colour = factor(DifficultyLevel)),
             alpha = 0.20, size = 0.85) +
  geom_line(data = th_df,
            aes(DaysSinceStudy, Ret, colour = factor(DifficultyLevel)),
            linewidth = 1.0) +
  geom_hline(yintercept = 40, linetype = "dashed",
             colour = "#e74c3c", linewidth = 0.7) +
  scale_colour_viridis_d(option = "plasma", direction = -1,
                         name = "Difficulty") +
  labs(title    = "Fig. 1  Ebbinghaus Curves: Theory (lines) vs. Observations (points)",
       subtitle = "Dashed red line = 40% forget threshold",
       x = "Days Since Study", y = "Retention (%)") +
  THEME_PUB

# ── Fig 2: Lambda distribution ────────────────────────────────────────────
p2 <- ggplot(memory_data, aes(Lambda)) +
  geom_histogram(aes(y = after_stat(density)), bins = 45,
                 fill = "#2980b9", colour = "white", alpha = 0.8) +
  geom_density(linewidth = 1.1, colour = "#1a252f", adjust = 1.4) +
  geom_vline(xintercept = mean(memory_data$Lambda),
             colour = "#e74c3c", linetype = "dashed", linewidth = 0.8) +
  labs(title    = "Fig. 2  Distribution of Personalised Decay Rates (λ)",
       subtitle = "Inter-individual variation motivates personalised modelling",
       x = "Forgetting Rate λ (day⁻¹)", y = "Density") +
  THEME_PUB

# ── Fig 3: Half-life by topic ─────────────────────────────────────────────
hl_tbl <- memory_data %>%
  dplyr::group_by(Topic) %>%
  dplyr::summarise(M = mean(HalfLifeDays),
                   SE = sd(HalfLifeDays)/sqrt(n()), .groups = "drop")

p3 <- ggplot(hl_tbl, aes(reorder(Topic, M), M, fill = M)) +
  geom_col(width = 0.65, show.legend = FALSE) +
  geom_errorbar(aes(ymin = M - 1.96*SE, ymax = M + 1.96*SE),
                width = 0.25, colour = "#2c3e50") +
  scale_fill_gradient(low = "#e74c3c", high = "#27ae60") +
  coord_flip() +
  labs(title    = "Fig. 3  Mean Memory Half-Life by Subject (± 95% CI)",
       subtitle = "Lower half-life = faster forgetting",
       x = NULL, y = "Half-Life (days)") +
  THEME_PUB

# ── Fig 4: Revision effect (violin) ─────────────────────────────────────
p4 <- ggplot(memory_data,
             aes(factor(Revisions), HalfLifeDays,
                 fill = factor(Revisions))) +
  geom_violin(trim = FALSE, alpha = 0.75, colour = "white") +
  geom_boxplot(width = 0.14, fill = "white", outlier.size = 0.6,
               outlier.alpha = 0.4) +
  scale_fill_viridis_d(option = "mako", guide = "none") +
  labs(title    = "Fig. 4  Revisions vs. Memory Half-Life (Violin + Box)",
       subtitle = "Each revision significantly extends memory duration",
       x = "Number of Revisions", y = "Half-Life (days)") +
  THEME_PUB

# ── Fig 5: Sleep vs Lambda (GAM) ─────────────────────────────────────────
p5 <- ggplot(memory_data, aes(SleepHours, Lambda)) +
  geom_point(aes(colour = factor(DifficultyLevel)),
             alpha = 0.30, size = 0.9) +
  geom_smooth(method = "gam", formula = y ~ s(x, bs = "cs"),
              colour = "#1a252f", linewidth = 1.2,
              fill = "#bdc3c7", alpha = 0.45, se = TRUE) +
  scale_colour_viridis_d(option = "plasma", direction = -1,
                         name = "Difficulty") +
  labs(title    = "Fig. 5  Sleep Hours vs. Decay Rate λ (GAM smooth)",
       subtitle = "Sleep deprivation systematically increases λ",
       x = "Sleep Hours", y = "Decay Rate λ") +
  THEME_PUB

# ── Fig 6: Risk level distribution ────────────────────────────────────────
RISK_COLS <- c(Critical="#922b21", High="#e74c3c",
               Moderate="#f39c12", Low="#27ae60", Minimal="#1a5276")
risk_df <- memory_data %>%
  dplyr::count(RiskLevel) %>%
  dplyr::mutate(Pct = n/sum(n)*100)

p6 <- ggplot(risk_df, aes(RiskLevel, Pct, fill = RiskLevel)) +
  geom_col(width = 0.6, show.legend = FALSE) +
  geom_text(aes(label = paste0(round(Pct,1), "%")),
            vjust = -0.35, size = 3.2, fontface = "bold") +
  scale_fill_manual(values = RISK_COLS) +
  labs(title    = "Fig. 6  Risk-Level Distribution (N=800)",
       subtitle = "<20%=Critical, 20–40%=High, 40–60%=Moderate, 60–80%=Low, 80%+=Minimal",
       x = "Risk Level", y = "% of Students") +
  THEME_PUB

# Save combined figure
fig_eda <- gridExtra::grid.arrange(p1, p2, p3, p4, p5, p6, ncol = 2)
ggsave("Figure1_EDA.png", fig_eda, width = 14, height = 20, dpi = 200)

# Save individual IEEE-resolution figures
ggsave("Fig1_ForgettingCurve_Theory_vs_Data.png", p1, width=8, height=5, dpi=300)
ggsave("Fig2_Lambda_Distribution.png",            p2, width=7, height=4, dpi=300)
ggsave("Fig3_HalfLife_by_Topic.png",              p3, width=7, height=5, dpi=300)
ggsave("Fig4_Revisions_vs_HalfLife.png",          p4, width=7, height=4, dpi=300)
ggsave("Fig5_Sleep_vs_Lambda.png",                p5, width=7, height=4, dpi=300)

cat("✅  All EDA figures saved (300 dpi IEEE quality)\n")
cat("✅  MODULE 1 COMPLETE — Next: model_training.R\n\n")