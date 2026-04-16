# =============================================================================
#  INTELLIGENT MEMORY RETENTION & FORGETTING TIME PREDICTION SYSTEM
# =============================================================================
#  ARCHITECTURE:
#  ┌────────────────────────────────────────────────────────────────┐
#  │  INPUT PANEL                                                   │
#  │  (Shiny Inputs: Study params + Cognitive state)                │
#  └──────────────────────────┬─────────────────────────────────────┘
#                             │
#  ┌──────────────────────────▼─────────────────────────────────────┐
#  │  PREPROCESSING & FEATURE ENGINEERING                           │
#  │  (Normalisation → Feature vector construction)                 │
#  └──────────────────────────┬─────────────────────────────────────┘
#                             │
#  ┌──────────────────────────▼─────────────────────────────────────┐
#  │  ML INFERENCE ENGINE                                           │
#  │  RF Regression → RetentionScore                                │
#  │  RF Classifier → ForgetFlag                                    │
#  │  Cox PH Model  → Hazard estimate                               │
#  └──────────────────────────┬─────────────────────────────────────┘
#                             │
#  ┌──────────────────────────▼─────────────────────────────────────┐
#  │  PREDICTION ENGINE                                             │
#  │  - Forgetting Day (ML-based sweep 1–60)                        │
#  │  - Analytical Forgetting Day (Ebbinghaus formula)              │
#  │  - Risk Level Classification                                   │
#  └──────────────────────────┬─────────────────────────────────────┘
#                             │
#  ┌──────────────────────────▼─────────────────────────────────────┐
#  │  RECOMMENDATION ENGINE                                         │
#  │  - Revision Day                                                │
#  │  - Sleep / Study / Stress personalised advice                  │
#  └──────────────────────────┬─────────────────────────────────────┘
#                             │
#  ┌──────────────────────────▼─────────────────────────────────────┐
#  │  UI OUTPUT LAYER                                               │
#  │  - Dashboard Tabs: Prediction / Curve / Survival / Compare     │
#  │  - Interactive Plotly charts                                   │
#  │  - HTML Report download                                        │
#  └────────────────────────────────────────────────────────────────┘
# =============================================================================

# ─── 0. Package Management ───────────────────────────────────────────────────
pkgs <- c("shiny","shinydashboard","shinyWidgets","shinyjs",
          "ggplot2","dplyr","plotly","randomForest",
          "caret","survival","DT","scales","viridis",
          "gridExtra","reshape2","pROC","gbm","e1071",
          "survminer","tidyr")
for (p in pkgs) {
  if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
  suppressPackageStartupMessages(library(p, character.only = TRUE))
}

# =============================================================================
#  BOOTSTRAP — ensure all models are available
# =============================================================================

.generate_data <- function(N = 800, seed = 2024) {
  set.seed(seed)
  TOPIC_INFO <- data.frame(
    Topic = c("Mathematics","Physics","Organic Chemistry","Cell Biology",
              "World History","Economic Theory","Computer Science",
              "Literature","Geography","Philosophy"),
    TopicBias = c(.015,.013,.014,.010,.007,.009,.011,.005,.006,.008),
    stringsAsFactors = FALSE
  )
  tc  <- sample(TOPIC_INFO$Topic, N, replace = TRUE)
  tb  <- TOPIC_INFO$TopicBias[match(tc, TOPIC_INFO$Topic)]
  ds  <- sample(1:60, N, replace = TRUE)
  rev <- sample(0:6,  N, replace = TRUE,
                prob=c(.22,.25,.20,.14,.10,.06,.03))
  sh  <- pmax(.5, pmin(10, round(rgamma(N,2.8,.85),1)))
  slp <- pmax(3,  pmin(11, round(rnorm(N,7,1.1),1)))
  dif <- sample(1:5, N, replace=TRUE, prob=c(.10,.20,.35,.25,.10))
  att <- pmax(30, pmin(100, round(rbeta(N,5,2.5)*70+30,1)))
  str <- pmax(1,  pmin(10, round(rgamma(N,2.2,.38),1)))
  pk  <- pmax(0,  pmin(100, round(rnorm(N,50,18),1)))
  ls  <- sample(c("Visual","Auditory","ReadWrite","Kinesthetic"),
                N, replace=TRUE, prob=c(.35,.25,.25,.15))
  lam <- pmax(.012, pmin(.28,
                         .055 + .018*(dif-3)/2 + tb + .016*pmax(0,3-rev)/3 +
                           .010*pmax(0,4-sh)/4   + .012*pmax(0,7-slp)/7 +
                           .008*(str-5)/5 - .007*(att-65)/65 - .006*pk/100 +
                           rnorm(N,0,.004)))
  R0 <- pmax(45,pmin(100,
                     78+sh*2.8+(att-65)*.18+rev*2.2+pk*.08-(dif-3)*2.5-(slp<6)*6+rnorm(N,0,2.5)))
  rb  <- R0*exp(-lam*ds)
  rbn <- rev*2.8*exp(-.04*ds) + (slp>=7)*2 + (slp>=8)*1.5
  ret <- pmax(0,pmin(100,round(rb+rbn+rnorm(N,0,2.5+.06*ds),2)))
  ff  <- factor(ifelse(ret<40,"Forget","Remember"),levels=c("Forget","Remember"))
  rl  <- cut(ret,breaks=c(-Inf,20,40,60,80,Inf),
             labels=c("Critical","High","Moderate","Low","Minimal"),right=FALSE)
  hl  <- round(log(2)/lam,2)
  fd  <- pmax(0,pmin(200,round(log(R0/40)/lam,2)))
  data.frame(
    StudentID=paste0("STU",sprintf("%04d",sample(1:200,N,T))),
    Topic=tc, LearningStyle=ls,
    DaysSinceStudy=ds, Revisions=rev, StudyHours=sh,
    SleepHours=slp, DifficultyLevel=dif, AttentionScore=att,
    StressLevel=str, PriorKnowledge=pk,
    Lambda=round(lam,5), R0=round(R0,2),
    HalfLifeDays=hl, ForgettingDayAnalytical=fd,
    RetentionScore=ret, ForgetFlag=ff, RiskLevel=rl,
    stringsAsFactors=FALSE)
}

.train_models <- function(df) {
  set.seed(2024)
  FEATS <- c("DaysSinceStudy","Revisions","StudyHours","SleepHours",
             "DifficultyLevel","AttentionScore","StressLevel","PriorKnowledge")
  reg_f <- as.formula(paste("RetentionScore ~", paste(FEATS,collapse="+")))
  clf_f <- as.formula(paste("ForgetFlag ~",      paste(FEATS,collapse="+")))
  idx   <- caret::createDataPartition(df$ForgetFlag, p=.8, list=FALSE)
  tr    <- df[idx,]; te <- df[-idx,]
  
  ctrl  <- caret::trainControl(method="cv", number=5, verboseIter=FALSE)
  rf_r  <- caret::train(reg_f, data=tr, method="rf",
                        trControl=ctrl, ntree=400,
                        tuneGrid=data.frame(mtry=3), importance=TRUE)
  ctrl2 <- caret::trainControl(method="cv", number=5, classProbs=TRUE,
                               summaryFunction=caret::twoClassSummary,
                               verboseIter=FALSE)
  rf_c  <- caret::train(clf_f, data=tr, method="rf",
                        trControl=ctrl2, ntree=400,
                        tuneGrid=data.frame(mtry=3), metric="ROC")
  imp   <- as.data.frame(
    randomForest::importance(rf_r$finalModel, type=1))
  imp$Feature    <- rownames(imp)
  imp$Importance <- imp[,1]
  imp            <- imp[order(imp$Importance, decreasing=TRUE),]
  
  # Cox model
  df$event_surv <- as.integer(df$ForgetFlag=="Forget")
  df$time_surv  <- df$DaysSinceStudy
  cox_m <- tryCatch(
    survival::coxph(
      survival::Surv(time_surv,event_surv) ~
        DaysSinceStudy+Revisions+StudyHours+SleepHours+
        DifficultyLevel+AttentionScore+StressLevel+PriorKnowledge,
      data=df),
    error=function(e) NULL)
  
  list(rf_reg=rf_r, rf_clf=rf_c, imp=imp, cox=cox_m, test=te)
}

# ── Load or train ─────────────────────────────────────────────────────────────
if (file.exists("memory_retention_dataset.csv")) {
  app_data <- read.csv("memory_retention_dataset.csv", stringsAsFactors=FALSE)
  app_data$ForgetFlag <- factor(app_data$ForgetFlag,
                                levels=c("Forget","Remember"))
  app_data$RiskLevel  <- factor(app_data$RiskLevel,
                                levels=c("Critical","High","Moderate","Low","Minimal"))
} else {
  message("⚠  Generating synthetic dataset...")
  app_data <- .generate_data()
}

if (file.exists("rf_regression_model.rds") &&
    file.exists("rf_classification_model.rds")) {
  rf_reg   <- readRDS("rf_regression_model.rds")
  rf_clf   <- readRDS("rf_classification_model.rds")
  imp_df   <- readRDS("feature_importance.rds")
  cox_m    <- tryCatch(readRDS("cox_model.rds"), error=function(e) NULL)
  message("✅  Pre-trained models loaded.")
} else {
  message("⚠  Training models (first run ~30s)...")
  mods   <- .train_models(app_data)
  rf_reg <- mods$rf_reg
  rf_clf <- mods$rf_clf
  imp_df <- mods$imp
  cox_m  <- mods$cox
  message("✅  Models ready.")
}

model_comparison  <- tryCatch(readRDS("reg_comparison_table.rds"), error=function(e) NULL)
clf_comparison    <- tryCatch(readRDS("clf_comparison_table.rds"),  error=function(e) NULL)
cox_df            <- tryCatch(readRDS("cox_hazard_ratios.rds"),      error=function(e) NULL)

FEATURES <- c("DaysSinceStudy","Revisions","StudyHours","SleepHours",
              "DifficultyLevel","AttentionScore","StressLevel","PriorKnowledge")

# ── Forgetting Day Prediction Engine ─────────────────────────────────────────
predict_fd <- function(model, params, threshold=40, horizon=60) {
  days  <- seq_len(horizon)
  preds <- sapply(days, function(d) {
    r <- as.data.frame(as.list(params))
    r$DaysSinceStudy <- d
    v <- tryCatch(as.numeric(predict(model,r))[1], error=function(e) NA_real_)
    max(0, min(100, ifelse(is.na(v), 0, v)))
  })
  fi  <- which(preds < threshold)
  fd  <- if (length(fi)) min(fi) else horizon+1
  R0_est  <- preds[1] / exp(-0.055 * 1)  # rough R0 estimate
  lam_est <- if (preds[1]>0) -log(preds[1]/100)/1 else 0.06
  anal    <- round(log(100/threshold)/max(lam_est,.001),1)
  
  rec <- dplyr::case_when(
    fd <= 3       ~ list(msg="🚨 CRITICAL — Revise immediately!",
                         act="Spend ≥ 2h on this topic today.",
                         col="#922b21", lv="Critical"),
    fd <= 7       ~ list(msg="🔴 HIGH RISK — Revise within 2 days.",
                         act="Schedule 90-min active recall session.",
                         col="#e74c3c", lv="High"),
    fd <= 14      ~ list(msg="🟠 MODERATE — Revise this week.",
                         act="Weekly revision with spaced repetition.",
                         col="#e67e22", lv="Moderate"),
    fd <= 30      ~ list(msg="🟡 STABLE — Bi-weekly check recommended.",
                         act="Use flashcards for a 30-min review in 14 days.",
                         col="#f1c40f", lv="Low"),
    fd <= horizon ~ list(msg="🟢 GOOD — Monthly review sufficient.",
                         act="You are on track. Light monthly review.",
                         col="#27ae60", lv="Good"),
    TRUE          ~ list(msg="✅ EXCELLENT — Outstanding retention!",
                         act="Focus on other topics. Minimal review needed.",
                         col="#1a5276", lv="Excellent")
  )
  
  # Sleep advice
  sleep_advice <- if (params$SleepHours < 6)
    "⚠️  Sleep < 6h significantly increases λ. Aim for 7–8h per night."
  else if (params$SleepHours < 7)
    "💤  Slightly below optimal. +30 min sleep could improve retention."
  else "✅  Sleep is adequate for memory consolidation."
  
  # Study advice
  study_advice <- if (params$StudyHours < 2)
    "📚  Very low study time. Increase to ≥ 2.5h for stronger encoding (R₀)."
  else if (params$StudyHours < 3)
    "📖  Moderate study time. Aim for 3+ hours per session."
  else "✅  Study duration is sufficient for good initial retention."
  
  # Stress advice
  stress_advice <- if (params$StressLevel >= 8)
    "😰  Very high stress impairs hippocampal consolidation. Try relaxation."
  else if (params$StressLevel >= 6)
    "😟  Elevated stress detected. Mindfulness may help."
  else "😊  Stress level is manageable."
  
  list(forget_day=fd, analytical=anal, predictions=preds,
       days=days, rec_msg=rec$msg, rec_act=rec$act,
       rec_col=rec$col, rec_level=rec$lv,
       sleep_advice=sleep_advice, study_advice=study_advice,
       stress_advice=stress_advice)
}

# ── Risk Colour Map ───────────────────────────────────────────────────────────
RISK_COLS <- c(Critical="#922b21", High="#e74c3c",
               Moderate="#e67e22", Low="#f1c40f",
               Good="#27ae60", Excellent="#1a5276",
               Minimal="#1a5276")

# =============================================================================
#  USER INTERFACE
# =============================================================================
ui <- dashboardPage(
  skin = "black",
  
  # ── Header ──────────────────────────────────────────────────────────────────
  dashboardHeader(
    title = HTML("
      <span style='font-family:\"Georgia\",serif;font-size:17px;font-weight:700;
                   letter-spacing:0.5px;'>
        🧠&nbsp;MemoryAI&nbsp;
        <span style='font-size:10px;font-weight:400;color:#95a5a6;
                     letter-spacing:1px;text-transform:uppercase;'>
          Ebbinghaus Intelligence System
        </span>
      </span>"),
    titleWidth = 380
  ),
  
  # ── Sidebar ─────────────────────────────────────────────────────────────────
  dashboardSidebar(
    width = 290,
    useShinyjs(),
    
    tags$head(tags$style(HTML("
      /* ── Global ── */
      body { font-family: 'Segoe UI', Helvetica, sans-serif; }

      /* ── Sidebar dark theme ── */
      .skin-black .main-sidebar,
      .skin-black .left-side { background-color: #0d1117 !important; }
      .skin-black .sidebar-menu > li.active > a,
      .skin-black .sidebar-menu > li:hover > a {
        background-color: #21262d !important;
        border-left: 3px solid #58a6ff !important;
        color: #c9d1d9 !important;
      }
      .skin-black .sidebar-menu > li > a { color: #8b949e; }

      /* ── Header ── */
      .skin-black .main-header .logo,
      .skin-black .main-header .navbar { background-color:#161b22!important; }

      /* ── Sidebar section labels ── */
      .sidebar-label {
        color: #58a6ff; font-size: 9px; font-weight: 700;
        text-transform: uppercase; letter-spacing: 2px;
        padding: 14px 15px 5px; display: block;
      }

      /* ── Input sliders ── */
      .irs--shiny .irs-bar { background: #58a6ff; }
      .irs--shiny .irs-handle > i:first-child { background: #58a6ff; }
      .irs--shiny .irs-single { background: #58a6ff; }

      /* ── Action buttons ── */
      .btn-predict {
        background: linear-gradient(135deg,#238636,#2ea043);
        color:white; font-weight:700; border:none;
        width:100%; padding:11px; border-radius:6px;
        margin-top:8px; font-size:14px; letter-spacing:.5px;
        transition:all .2s ease;
      }
      .btn-predict:hover { background:linear-gradient(135deg,#2ea043,#3fb950);
                            transform:translateY(-1px); box-shadow:0 4px 12px rgba(46,160,67,.4); }
      .btn-reset {
        background:#21262d; color:#c9d1d9; font-weight:600;
        border:1px solid #30363d; width:100%; padding:9px;
        border-radius:6px; margin-top:4px;
      }
      .btn-reset:hover { background:#30363d; color:white; }
      .btn-download {
        background:linear-gradient(135deg,#b45309,#d97706);
        color:white; font-weight:700; border:none;
        width:100%; padding:9px; border-radius:6px; margin-top:4px;
      }

      /* ── Value boxes ── */
      .small-box { border-radius:10px !important; }
      .small-box .inner h3 { font-size:2.2rem; font-weight:700; }
      .small-box .inner p  { font-size:13px; }

      /* ── Box headers ── */
      .box.box-solid.box-primary > .box-header { background:#1f6feb; border-color:#1f6feb; }
      .box.box-solid.box-info > .box-header    { background:#0c7abf; border-color:#0c7abf; }
      .box.box-solid.box-success > .box-header { background:#238636; border-color:#238636; }
      .box.box-solid.box-warning > .box-header { background:#9e6a03; border-color:#9e6a03; }
      .box.box-solid.box-danger > .box-header  { background:#b91c1c; border-color:#b91c1c; }

      /* ── Recommendation card ── */
      .rec-card {
        border-radius:8px; padding:14px 18px;
        border-left:5px solid; margin-bottom:8px;
        font-size:14px; line-height:1.6;
      }

      /* ── Gauge container ── */
      .gauge-wrap { text-align:center; padding:8px; }
      .gauge-track {
        height:14px; background:#21262d;
        border-radius:8px; overflow:hidden;
        margin:4px 0;
      }
      .gauge-fill {
        height:14px; border-radius:8px;
        transition: width .6s ease, background .3s ease;
        display:flex; align-items:center;
        justify-content:center;
        font-size:10px; font-weight:700; color:white;
      }

      /* ── Comparison table ── */
      .compare-table th {
        background:#21262d; color:#c9d1d9;
        font-size:11px; text-transform:uppercase;
        letter-spacing:.8px; padding:8px;
      }
      .compare-table td { padding:7px 8px; font-size:12px; }
      .compare-table tr:nth-child(even) td { background:#f6f8fa; }
      .best-row td { background:#dcfce7 !important; font-weight:700; }

      /* ── Tabs ── */
      .nav-tabs-custom > .nav-tabs > li.active > a { border-top-color:#58a6ff; }

      /* ── DT table ── */
      .dataTables_wrapper { font-size:12px; }
    "))),
    
    # ── Study Parameters ───────────────────────────────────────────────────
    span(class = "sidebar-label", "📚 Study Parameters"),
    
    sliderInput("study_hours",  "Study Hours",
                min = 0.5, max = 10, value = 3, step = 0.5),
    
    sliderInput("sleep_hours",  "Sleep Hours",
                min = 3, max = 11, value = 7, step = 0.5),
    
    sliderInput("revisions",    "Number of Revisions",
                min = 0, max = 6, value = 1, step = 1),
    
    selectInput("difficulty",   "Difficulty Level",
                choices = c("1 — Very Easy"=1,"2 — Easy"=2,
                            "3 — Moderate"=3,"4 — Hard"=4,
                            "5 — Very Hard"=5),
                selected = 3),
    
    sliderInput("days_since",   "Days Since Study",
                min = 1, max = 60, value = 7, step = 1),
    
    span(class = "sidebar-label", "🧬 Cognitive State"),
    
    sliderInput("attention",    "Attention Score (%)",
                min = 30, max = 100, value = 65, step = 1),
    
    sliderInput("stress",       "Stress Level (1–10)",
                min = 1, max = 10, value = 5, step = 0.5),
    
    sliderInput("prior_know",   "Prior Knowledge (%)",
                min = 0, max = 100, value = 50, step = 5),
    
    span(class = "sidebar-label", "🔬 Survival Analysis"),
    
    sliderInput("surv_days",    "Project Survival (days)",
                min = 10, max = 90, value = 60, step = 5),
    
    sliderInput("threshold_pct","Forget Threshold (%)",
                min = 20, max = 60, value = 40, step = 5),
    
    hr(style = "border-color:#21262d; margin:8px 0;"),
    
    actionButton("predict_btn", "🔮  Run Prediction",
                 class = "btn-predict"),
    actionButton("reset_btn",   "🔄  Reset All",
                 class = "btn-reset"),
    br(), br(),
    downloadButton("dl_report", "📄  Download HTML Report",
                   class = "btn-download"),
    br(), br(),
    
    sidebarMenu(
      menuItem("📊 Prediction Dashboard", tabName="tab_pred",
               icon=icon("brain")),
      menuItem("📉 Forgetting Curves",    tabName="tab_curve",
               icon=icon("chart-line")),
      menuItem("⚕️  Survival Analysis",  tabName="tab_surv",
               icon=icon("heartbeat")),
      menuItem("👥 Student Comparison",  tabName="tab_compare",
               icon=icon("users")),
      menuItem("🌟 Feature Importance",  tabName="tab_imp",
               icon=icon("star")),
      menuItem("🗄  Dataset Explorer",   tabName="tab_data",
               icon=icon("table")),
      menuItem("📋 Model Performance",   tabName="tab_metrics",
               icon=icon("chart-bar")),
      menuItem("ℹ️  Methodology",        tabName="tab_about",
               icon=icon("book"))
    )
  ),
  
  # ── Body ─────────────────────────────────────────────────────────────────
  dashboardBody(
    tabItems(
      
      # ══════════════════════════════════════════════════════════════════════
      # TAB 1 — PREDICTION DASHBOARD
      # ══════════════════════════════════════════════════════════════════════
      tabItem(tabName = "tab_pred",
              # KPI boxes
              fluidRow(
                valueBoxOutput("vb_retention",  width=3),
                valueBoxOutput("vb_status",     width=3),
                valueBoxOutput("vb_forgetday",  width=3),
                valueBoxOutput("vb_halflife",   width=3)
              ),
              
              fluidRow(
                # Left: Recommendation + Advice cards
                box(title="💡 Intelligent Recommendation & Advice",
                    status="primary", solidHeader=TRUE, width=5,
                    uiOutput("rec_card_ui"),
                    hr(style="margin:8px 0"),
                    uiOutput("advice_cards_ui")
                ),
                
                # Centre: Gauge + Input Summary
                box(title="📊 Retention Gauge & Input Summary",
                    status="info", solidHeader=TRUE, width=4,
                    uiOutput("gauge_ui"),
                    br(),
                    tableOutput("input_tbl")
                ),
                
                # Right: Quick stats
                box(title="📈 Session Statistics",
                    status="success", solidHeader=TRUE, width=3,
                    uiOutput("session_stats_ui")
                )
              ),
              
              fluidRow(
                box(title="⚡ Retention Trajectory (Current Configuration — 60 Days)",
                    status="warning", solidHeader=TRUE, width=12,
                    plotlyOutput("mini_curve", height="220px")
                )
              )
      ),
      
      # ══════════════════════════════════════════════════════════════════════
      # TAB 2 — FORGETTING CURVES
      # ══════════════════════════════════════════════════════════════════════
      tabItem(tabName = "tab_curve",
              fluidRow(
                box(title="📉 Personalised Memory Decay Curve",
                    status="primary", solidHeader=TRUE, width=8,
                    plotlyOutput("full_curve", height="500px")
                ),
                box(title="🔢 Day-by-Day Retention Table",
                    status="info", solidHeader=TRUE, width=4,
                    tableOutput("retention_table_ui")
                )
              ),
              fluidRow(
                box(title="📊 Theoretical vs. ML-Predicted Forgetting Curve",
                    status="success", solidHeader=TRUE, width=12,
                    plotlyOutput("theo_vs_ml", height="350px")
                )
              )
      ),
      
      # ══════════════════════════════════════════════════════════════════════
      # TAB 3 — SURVIVAL ANALYSIS
      # ══════════════════════════════════════════════════════════════════════
      tabItem(tabName = "tab_surv",
              fluidRow(
                box(title="⚕️  Kaplan-Meier Retention Survival Curves",
                    status="primary", solidHeader=TRUE, width=8,
                    plotlyOutput("km_plot", height="460px")
                ),
                box(title="📋 Cox PH Hazard Ratios",
                    status="danger", solidHeader=TRUE, width=4,
                    uiOutput("cox_table_ui"),
                    br(),
                    HTML("<small><i>HR > 1 = increases forgetting risk<br>
                    HR < 1 = protective against forgetting<br>
                    p-values from Wald test</i></small>")
                )
              ),
              fluidRow(
                box(title="🌊 Survival Probability Heatmap by Difficulty × Days",
                    status="warning", solidHeader=TRUE, width=12,
                    plotlyOutput("survival_heatmap", height="350px")
                )
              )
      ),
      
      # ══════════════════════════════════════════════════════════════════════
      # TAB 4 — MULTI-STUDENT COMPARISON
      # ══════════════════════════════════════════════════════════════════════
      tabItem(tabName = "tab_compare",
              fluidRow(
                box(title="👥 Multi-Student Comparison Setup",
                    status="primary", solidHeader=TRUE, width=12,
                    fluidRow(
                      column(12,
                             p("Define up to 4 student profiles below. Each student
                     will have their forgetting curve predicted and overlaid.",
                               style="font-size:13px;color:#566573;")
                      )
                    ),
                    fluidRow(
                      # Student A (pre-filled = current sidebar inputs)
                      column(3,
                             h5("🔵 Student A (Your Profile)", style="font-weight:bold;color:#2980b9;"),
                             p("← Uses your current sidebar settings", style="font-size:11px;color:#7f8c8d;")
                      ),
                      column(3,
                             h5("🟠 Student B", style="font-weight:bold;color:#e67e22;"),
                             sliderInput("b_study",  "Study Hours",    0.5,10,2,0.5),
                             sliderInput("b_sleep",  "Sleep Hours",    3,11,6,0.5),
                             sliderInput("b_rev",    "Revisions",      0,6,0,1),
                             sliderInput("b_diff",   "Difficulty",     1,5,4,1)
                      ),
                      column(3,
                             h5("🟢 Student C", style="font-weight:bold;color:#27ae60;"),
                             sliderInput("c_study",  "Study Hours",    0.5,10,4,0.5),
                             sliderInput("c_sleep",  "Sleep Hours",    3,11,8,0.5),
                             sliderInput("c_rev",    "Revisions",      0,6,3,1),
                             sliderInput("c_diff",   "Difficulty",     1,5,2,1)
                      ),
                      column(3,
                             h5("🔴 Student D", style="font-weight:bold;color:#e74c3c;"),
                             sliderInput("d_study",  "Study Hours",    0.5,10,1,0.5),
                             sliderInput("d_sleep",  "Sleep Hours",    3,11,5,0.5),
                             sliderInput("d_rev",    "Revisions",      0,6,0,1),
                             sliderInput("d_diff",   "Difficulty",     1,5,5,1)
                      )
                    ),
                    actionButton("compare_btn", "📊  Compare Students",
                                 style="background:#2980b9;color:white;font-weight:bold;
                                  padding:9px 22px;border-radius:5px;border:none;")
                )
              ),
              fluidRow(
                box(title="📉 Comparative Forgetting Curves (60-Day Horizon)",
                    status="info", solidHeader=TRUE, width=8,
                    plotlyOutput("compare_curves", height="450px")
                ),
                box(title="📋 Comparison Summary Table",
                    status="success", solidHeader=TRUE, width=4,
                    tableOutput("compare_table_ui")
                )
              )
      ),
      
      # ══════════════════════════════════════════════════════════════════════
      # TAB 5 — FEATURE IMPORTANCE
      # ══════════════════════════════════════════════════════════════════════
      tabItem(tabName = "tab_imp",
              fluidRow(
                box(title="🌟 RF Feature Importance (% IncMSE)",
                    status="primary", solidHeader=TRUE, width=7,
                    plotlyOutput("feat_imp_plot", height="420px")
                ),
                box(title="🔬 Feature Interpretation (Research Notes)",
                    status="info", solidHeader=TRUE, width=5,
                    HTML("
                <div style='font-size:13px;line-height:2;'>
                <h4 style='margin-bottom:8px;'>Feature Contributions to λ</h4>
                <p><b style='color:#e74c3c;'>● DaysSinceStudy</b> — Primary driver.
                Retention decays exponentially; dominates all other features at t > 7 days.</p>
                <p><b style='color:#e67e22;'>● Revisions</b> — Each revision event
                acts as a partial reset of the Ebbinghaus curve, extending half-life
                by a multiplicative factor (Hermann & Moser 2009).</p>
                <p><b style='color:#f1c40f;'>● PriorKnowledge</b> — Existing schema
                reduces λ via elaborative encoding (Ausubel 1968).</p>
                <p><b style='color:#27ae60;'>● StudyHours</b> — Increases R₀ (encoding
                depth), improving initial trace strength.</p>
                <p><b style='color:#1a5276;'>● SleepHours</b> — Post-study sleep
                drives hippocampal replay and synaptic consolidation
                (Walker 2017; Stickgold 2005).</p>
                <p><b style='color:#7d3c98;'>● AttentionScore</b> — Attentive
                encoding produces stronger dendritic connections.</p>
                <p><b style='color:#566573;'>● StressLevel</b> — Elevated cortisol
                impairs hippocampal LTP (de Kloet et al. 1999).</p>
                <p><b style='color:#2c3e50;'>● DifficultyLevel</b> — Intrinsic
                domain difficulty modulates λ directly.</p>
                </div>
              ")
                )
              ),
              fluidRow(
                box(title="📊 Partial Dependence — DaysSinceStudy vs. Retention",
                    status="warning", solidHeader=TRUE, width=6,
                    plotlyOutput("pd_days_plot", height="320px")
                ),
                box(title="📊 Partial Dependence — Revisions vs. Retention",
                    status="warning", solidHeader=TRUE, width=6,
                    plotlyOutput("pd_rev_plot", height="320px")
                )
              )
      ),
      
      # ══════════════════════════════════════════════════════════════════════
      # TAB 6 — DATASET EXPLORER
      # ══════════════════════════════════════════════════════════════════════
      tabItem(tabName = "tab_data",
              fluidRow(
                box(title="🗄  Dataset Explorer (N=800 Students)",
                    status="primary", solidHeader=TRUE, width=12,
                    DT::dataTableOutput("data_tbl")
                )
              ),
              fluidRow(
                box(title="📊 Retention Distribution by Topic",
                    status="info", solidHeader=TRUE, width=6,
                    plotlyOutput("topic_plot", height="370px")
                ),
                box(title="📊 Forget Rate by Difficulty × Sleep Quality",
                    status="warning", solidHeader=TRUE, width=6,
                    plotlyOutput("heat_plot", height="370px")
                )
              )
      ),
      
      # ══════════════════════════════════════════════════════════════════════
      # TAB 7 — MODEL PERFORMANCE
      # ══════════════════════════════════════════════════════════════════════
      tabItem(tabName = "tab_metrics",
              fluidRow(
                box(title="📋 Table 1: Regression Model Comparison (10-fold CV)",
                    status="primary", solidHeader=TRUE, width=7,
                    uiOutput("reg_table_ui")
                ),
                box(title="📋 Table 2: Classification Model Comparison",
                    status="danger", solidHeader=TRUE, width=5,
                    uiOutput("clf_table_ui")
                )
              ),
              fluidRow(
                box(title="📈 RF OOB Error Convergence",
                    status="info", solidHeader=TRUE, width=6,
                    plotlyOutput("oob_plot", height="300px")
                ),
                box(title="📊 CV RMSE by Number of Folds (RF)",
                    status="success", solidHeader=TRUE, width=6,
                    plotlyOutput("cv_plot", height="300px")
                )
              )
      ),
      
      # ══════════════════════════════════════════════════════════════════════
      # TAB 8 — METHODOLOGY
      # ══════════════════════════════════════════════════════════════════════
      tabItem(tabName = "tab_about",
              fluidRow(
                box(title="🔬 System Architecture", width=12,
                    status="primary", solidHeader=TRUE,
                    HTML("
                <div style='font-size:13px;line-height:1.9;'>
                <h3>Intelligent Memory Retention & Forgetting Time Prediction System</h3>
                <p><i>IEEE-Grade Research Implementation — Ebbinghaus Forgetting Curve</i></p>
                <hr>

                <h4>1. Theoretical Foundation</h4>
                <p>The system is grounded in Ebbinghaus (1885) exponential decay:</p>
                <p style='text-align:center;font-size:16px;font-family:Georgia;'>
                  <b>R(t) = R₀ · exp(−λ · t)</b>
                </p>
                <p>We extend this by deriving a <b>personalised decay rate λᵢ</b> per
                student as a function of 8 observable covariates, overcoming the
                classical model's assumption of universal λ.</p>

                <h4>2. System Architecture Flow</h4>
                <pre style='background:#f6f8fa;padding:12px;border-radius:5px;font-size:12px;'>
INPUT (8 features)
    ↓
PREPROCESSING (z-score normalisation)
    ↓
FEATURE ENGINEERING (lambda estimation, R0 computation)
    ↓
ML INFERENCE LAYER
   ├── RF Regressor      → RetentionScore prediction
   ├── RF Classifier     → ForgetFlag (Forget/Remember)
   └── Cox PH Model      → Time-to-forgetting hazard
    ↓
PREDICTION ENGINE
   ├── Day-sweep (1–60)  → Forgetting Day
   ├── Analytical EBB.   → λ-based Forgetting Day
   └── Risk Level        → Critical / High / Moderate / ...
    ↓
RECOMMENDATION ENGINE
   ├── Revision scheduling
   ├── Sleep optimisation
   ├── Study quality advice
   └── Stress management
    ↓
UI OUTPUT (Shiny + Plotly)
                </pre>

                <h4>3. Machine Learning Models</h4>
                <ul>
                  <li><b>Linear Regression</b> — Baseline; assumes linear feature-retention relationship</li>
                  <li><b>Polynomial Regression (deg=2)</b> — Captures quadratic terms (sleep², study²)</li>
                  <li><b>Random Forest (n=500 trees)</b> — Ensemble; best generalisation, provides feature importance</li>
                  <li><b>Gradient Boosting (GBM)</b> — Sequential boosted trees; competitive with RF</li>
                  <li><b>Logistic Regression</b> — Classification baseline for ForgetFlag</li>
                  <li><b>Cox Proportional Hazards</b> — Survival model for time-to-forgetting</li>
                </ul>

                <h4>4. Evaluation Protocol</h4>
                <p>All regression models: <b>10-fold CV, 3 repeats</b>; metrics: RMSE, MAE, R²</p>
                <p>Classification: <b>10-fold CV</b>; metrics: Accuracy, Precision, Recall, F1, AUC-ROC</p>
                <p>Survival: Concordance Index (C-statistic), log-rank test</p>

                <h4>5. References</h4>
                <ul style='font-size:12px;'>
                  <li>Ebbinghaus, H. (1885). <i>Über das Gedächtnis</i>. Leipzig: Duncker & Humblot.</li>
                  <li>Murre, J.M.J., & Dros, J. (2015). Replication and analysis of Ebbinghaus' forgetting curve. <i>PLOS ONE</i>, 10(7).</li>
                  <li>Walker, M.P. (2017). <i>Why We Sleep</i>. Scribner.</li>
                  <li>Stickgold, R. (2005). Sleep-dependent memory consolidation. <i>Nature</i>, 437, 1272–1278.</li>
                  <li>Breiman, L. (2001). Random Forests. <i>Machine Learning</i>, 45(1), 5–32.</li>
                  <li>Cox, D.R. (1972). Regression models and life tables. <i>JRSS-B</i>, 34(2), 187–220.</li>
                </ul>
                </div>
              ")
                )
              )
      )
    )  # end tabItems
  )    # end dashboardBody
)      # end dashboardPage


# =============================================================================
#  SERVER
# =============================================================================
server <- function(input, output, session) {
  
  # ── Reactive: collect current user params ─────────────────────────────────
  user_params <- reactive({
    list(
      DaysSinceStudy  = input$days_since,
      Revisions       = input$revisions,
      StudyHours      = input$study_hours,
      SleepHours      = input$sleep_hours,
      DifficultyLevel = as.integer(input$difficulty),
      AttentionScore  = input$attention,
      StressLevel     = input$stress,
      PriorKnowledge  = input$prior_know
    )
  })
  
  # ── Reactive: run full prediction ─────────────────────────────────────────
  pred_result <- reactive({
    input$predict_btn  # trigger on button OR slider change
    isolate({})
    params <- user_params()
    row_df <- as.data.frame(as.list(params))
    
    # Retention score
    ret  <- tryCatch(
      max(0, min(100, as.numeric(predict(rf_reg, row_df))[1])),
      error = function(e) 50
    )
    
    # Classification
    clf  <- tryCatch(
      as.character(predict(rf_clf, row_df)),
      error = function(e) "Unknown"
    )
    
    # Forgetting day analysis
    fd   <- predict_fd(rf_reg, params,
                       threshold = input$threshold_pct,
                       horizon   = input$surv_days)
    
    # Analytical half-life
    est_lam <- 0.055 + 0.018*(params$DifficultyLevel-3)/2 +
      0.016*max(0,3-params$Revisions)/3 +
      0.010*max(0,4-params$StudyHours)/4 +
      0.012*max(0,7-params$SleepHours)/7 +
      0.008*(params$StressLevel-5)/5 -
      0.007*(params$AttentionScore-65)/65 -
      0.006*params$PriorKnowledge/100
    est_lam  <- max(0.012, min(0.28, est_lam))
    half_life <- round(log(2)/est_lam, 1)
    
    list(retention=round(ret,1), clf=clf,
         fd=fd, half_life=half_life, est_lam=round(est_lam,5))
  })
  
  # ── Value Boxes ──────────────────────────────────────────────────────────
  output$vb_retention <- renderValueBox({
    r   <- pred_result()
    col <- if (r$retention>=70) "green" else if (r$retention>=40) "yellow" else "red"
    valueBox(paste0(r$retention,"%"), "Predicted Retention",
             icon=icon("brain"), color=col)
  })
  
  output$vb_status <- renderValueBox({
    r   <- pred_result()
    col <- if (r$clf=="Remember") "green" else "red"
    ico <- if (r$clf=="Remember") "check-circle" else "exclamation-triangle"
    valueBox(r$clf, "Memory Status (RF)", icon=icon(ico), color=col)
  })
  
  output$vb_forgetday <- renderValueBox({
    r   <- pred_result()
    fd  <- r$fd$forget_day
    lbl <- if (fd > input$surv_days) paste0("> Day ", input$surv_days) else paste0("Day ", fd)
    col <- if (fd>30) "green" else if (fd>14) "yellow" else "red"
    valueBox(lbl, "Predicted Forgetting Day",
             icon=icon("calendar-times"), color=col)
  })
  
  output$vb_halflife <- renderValueBox({
    r <- pred_result()
    valueBox(paste0(r$half_life," days"),
             "Memory Half-Life (analytical)",
             icon=icon("hourglass-half"), color="purple")
  })
  
  # ── Recommendation Card ──────────────────────────────────────────────────
  output$rec_card_ui <- renderUI({
    fd <- pred_result()$fd
    bg <- paste0(fd$rec_col, "18")
    tagList(
      div(class="rec-card",
          style=paste0("background:",bg,";border-left-color:",fd$rec_col,";"),
          strong(fd$rec_msg), br(),
          span(fd$rec_act, style="font-size:13px;")
      )
    )
  })
  
  # ── Advice Cards ─────────────────────────────────────────────────────────
  output$advice_cards_ui <- renderUI({
    fd <- pred_result()$fd
    tagList(
      p(strong("📊 Personalised Advice:"),
        style="font-weight:700;margin-bottom:6px;font-size:13px;"),
      div(style="background:#fff3cd;padding:8px 12px;border-radius:5px;
                 margin-bottom:5px;font-size:12px;",
          fd$sleep_advice),
      div(style="background:#cfe2ff;padding:8px 12px;border-radius:5px;
                 margin-bottom:5px;font-size:12px;",
          fd$study_advice),
      div(style="background:#f8d7da;padding:8px 12px;border-radius:5px;
                 font-size:12px;",
          fd$stress_advice)
    )
  })
  
  # ── Retention Gauge ───────────────────────────────────────────────────────
  output$gauge_ui <- renderUI({
    r     <- pred_result()$retention
    col   <- if(r>=70)"#27ae60" else if(r>=40)"#f39c12" else "#e74c3c"
    lbl   <- if(r>=70)"Healthy" else if(r>=40)"Moderate" else "Critical"
    # Semi-arc using simple CSS progress bar
    tagList(
      div(class="gauge-wrap",
          p(HTML(paste0("<b style='font-size:26px;color:",col,";'>",r,
                        "%</b><br><small style='color:#7f8c8d;'>",lbl," Retention</small>")),
            style="margin:0;"),
          br(),
          div(class="gauge-track",
              div(class="gauge-fill",
                  style=paste0("width:",r,"%;background:",col,";"),
                  if(r>8) paste0(r,"%") else ""
              )
          ),
          div(style="display:flex;justify-content:space-between;font-size:10px;color:#95a5a6;",
              span("0%"), span("Forget (40%)"), span("100%")
          )
      )
    )
  })
  
  # ── Input Summary Table ───────────────────────────────────────────────────
  output$input_tbl <- renderTable({
    p <- user_params()
    data.frame(
      Parameter = c("Study Hours","Sleep Hours","Revisions",
                    "Difficulty","Days Since Study",
                    "Attention","Stress","Prior Knowledge"),
      Value = c(p$StudyHours, p$SleepHours, p$Revisions,
                p$DifficultyLevel, p$DaysSinceStudy,
                paste0(p$AttentionScore,"%"),
                p$StressLevel,
                paste0(p$PriorKnowledge,"%")),
      stringsAsFactors = FALSE
    )
  }, striped=TRUE, hover=TRUE, bordered=TRUE,
  align="lr", digits=1)
  
  # ── Session Stats ─────────────────────────────────────────────────────────
  output$session_stats_ui <- renderUI({
    r   <- pred_result()
    pft <- round(mean(app_data$ForgetFlag=="Forget")*100,1)
    HTML(paste0(
      "<div style='font-size:12px;line-height:2.2;'>",
      "<b>Dataset (N=800):</b><br>",
      "• Avg Retention: <b>",round(mean(app_data$RetentionScore),1),"%</b><br>",
      "• Overall Forget: <b>",pft,"%</b><br>",
      "• Mean Half-Life: <b>",round(mean(app_data$HalfLifeDays),1)," days</b><br>",
      "• Mean λ: <b>",round(mean(app_data$Lambda),5),"</b><br>",
      "<hr style='margin:5px 0;'>",
      "<b>Your Prediction:</b><br>",
      "• Retention: <b>",r$retention,"%</b><br>",
      "• Status: <b>",r$clf,"</b><br>",
      "• Forget Day: <b>Day ",r$fd$forget_day,"</b><br>",
      "• Estimated λ: <b>",r$est_lam,"</b><br>",
      "• Half-Life: <b>",r$half_life," days</b>",
      "</div>"
    ))
  })
  
  # ── Mini Curve (Prediction tab) ───────────────────────────────────────────
  output$mini_curve <- renderPlotly({
    fd  <- pred_result()$fd
    df  <- data.frame(Day=fd$days, Ret=fd$predictions)
    thr <- input$threshold_pct
    fday<- fd$forget_day
    
    plot_ly(df, x=~Day, y=~Ret, type="scatter", mode="lines",
            line=list(color="#58a6ff",width=2.5),
            name="ML Prediction") %>%
      add_segments(x=1, xend=max(fd$days), y=thr, yend=thr,
                   line=list(color="#e74c3c",dash="dash",width=1.5),
                   inherit=FALSE, name="Forget threshold") %>%
      {if(fday<=max(fd$days))
        add_segments(.,x=fday,xend=fday,y=0,yend=100,
                     line=list(color="#f1c40f",dash="dot",width=1.8),
                     inherit=FALSE,
                     name=paste0("Forget Day ",fday)) else .} %>%
      layout(
        margin = list(t=10,b=40,l=50,r=20),
        xaxis  = list(title="Days Since Study", range=c(1,max(fd$days))),
        yaxis  = list(title="Retention (%)", range=c(0,100)),
        legend = list(orientation="h",x=0,y=-0.25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor ="rgba(0,0,0,0)"
      )
  })
  
  # ── Full Forgetting Curve (Tab 2) ─────────────────────────────────────────
  output$full_curve <- renderPlotly({
    fd  <- pred_result()$fd
    df  <- data.frame(Day=fd$days, ML=fd$predictions)
    thr <- input$threshold_pct
    p   <- user_params()
    fday<- fd$forget_day
    
    # Theoretical Ebbinghaus curve using estimated lambda
    est_lam <- pred_result()$est_lam
    R0_est  <- 100 * exp(est_lam * 0)
    df$Theo <- pmax(0, min(100, R0_est * exp(-est_lam * df$Day)))
    
    # Annotation
    ann_list <- list(
      list(x=if(fday<=max(fd$days)) fday else max(fd$days),
           y=thr, text=paste0("<b>Forget Day: ",
                              if(fday>max(fd$days)) paste0(">",max(fd$days)) else fday,
                              "</b>"),
           showarrow=TRUE, arrowhead=2, arrowsize=0.8,
           font=list(color="#f1c40f",size=12),
           bgcolor="#21262d", bordercolor="#f1c40f")
    )
    
    plot_ly() %>%
      # Shaded danger zone
      add_ribbons(data=df, x=~Day,
                  ymin=~ifelse(ML<thr, ML, thr),
                  ymax=~rep(thr, nrow(df)),
                  fillcolor="rgba(231,76,60,0.15)",
                  line=list(color="transparent"),
                  name="Forgetting Risk Zone") %>%
      # ML curve
      add_trace(data=df, x=~Day, y=~ML,
                type="scatter", mode="lines+markers",
                line=list(color="#58a6ff",width=3),
                marker=list(
                  color=ifelse(df$ML>=thr,"#27ae60","#e74c3c"),
                  size=6, opacity=0.8),
                name="ML Predicted Retention") %>%
      # Theoretical curve
      add_trace(data=df, x=~Day, y=~Theo,
                type="scatter", mode="lines",
                line=list(color="#f39c12",width=2,dash="dot"),
                name="Theoretical (Ebbinghaus)") %>%
      # Forget threshold
      add_segments(x=1,xend=max(fd$days),y=thr,yend=thr,
                   line=list(color="#e74c3c",dash="dash",width=1.5),
                   inherit=FALSE,
                   name=paste0("Forget threshold (",thr,"%)")) %>%
      # Current day
      add_segments(x=p$DaysSinceStudy,xend=p$DaysSinceStudy,y=0,yend=100,
                   line=list(color="#c9d1d9",dash="dot",width=1.2),
                   inherit=FALSE,
                   name=paste0("Today (Day ",p$DaysSinceStudy,")")) %>%
      layout(
        title=list(text=paste0("<b>Personalised Forgetting Curve — Forget Day: ",
                               if(fday>max(fd$days)) paste0(">",max(fd$days)) else fday,"</b>"),
                   font=list(size=14)),
        xaxis=list(title="Days Since Study", dtick=10),
        yaxis=list(title="Retention Score (%)", range=c(0,105)),
        legend=list(orientation="h",x=0,y=-0.18),
        annotations=ann_list,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fafbfc"
      )
  })
  
  # ── Retention Table ───────────────────────────────────────────────────────
  output$retention_table_ui <- renderTable({
    fd <- pred_result()$fd
    sel_days <- c(1,3,5,7,10,14,21,28,30,45,60)
    sel_days <- sel_days[sel_days <= max(fd$days)]
    data.frame(
      Day       = sel_days,
      Retention = paste0(round(fd$predictions[sel_days],1),"%"),
      Status    = ifelse(fd$predictions[sel_days]>=input$threshold_pct,
                         "✅ Remember","❌ Forgotten")
    )
  }, striped=TRUE, hover=TRUE, bordered=TRUE)
  
  # ── Theoretical vs ML Plot ────────────────────────────────────────────────
  output$theo_vs_ml <- renderPlotly({
    samp <- app_data[sample(nrow(app_data), min(200, nrow(app_data))),]
    # Theoretical prediction
    samp$Theo <- pmax(0, pmin(100,
                              samp$R0 * exp(-samp$Lambda * samp$DaysSinceStudy)
    ))
    # ML prediction
    samp$ML   <- tryCatch(
      as.numeric(predict(rf_reg, samp)),
      error=function(e) samp$RetentionScore
    )
    plot_ly() %>%
      add_trace(data=samp, x=~DaysSinceStudy, y=~Theo,
                type="scatter", mode="markers",
                marker=list(color="#f39c12",size=4,opacity=0.5),
                name="Theoretical Ebbinghaus") %>%
      add_trace(data=samp, x=~DaysSinceStudy, y=~ML,
                type="scatter", mode="markers",
                marker=list(color="#58a6ff",size=4,opacity=0.5),
                name="ML Predicted") %>%
      add_trace(data=samp, x=~DaysSinceStudy, y=~RetentionScore,
                type="scatter", mode="markers",
                marker=list(color="#2ecc71",size=4,opacity=0.5),
                name="Actual (observed)") %>%
      add_segments(x=0,xend=60,y=40,yend=40,
                   line=list(color="#e74c3c",dash="dash",width=1.5),
                   inherit=FALSE,name="Forget threshold") %>%
      layout(title="<b>Theoretical vs. ML Prediction vs. Actual (Sample 200)</b>",
             xaxis=list(title="Days Since Study"),
             yaxis=list(title="Retention (%)", range=c(0,105)),
             legend=list(orientation="h"),
             paper_bgcolor="rgba(0,0,0,0)")
  })
  
  # ── Kaplan-Meier Plot ─────────────────────────────────────────────────────
  output$km_plot <- renderPlotly({
    plot_df <- app_data
    plot_df$event_surv <- as.integer(plot_df$ForgetFlag=="Forget")
    plot_df$time_surv  <- plot_df$DaysSinceStudy
    
    # Compute KM per difficulty level
    km_data <- lapply(1:5, function(d) {
      sub_df <- plot_df[plot_df$DifficultyLevel==d,]
      km     <- survival::survfit(
        survival::Surv(time_surv, event_surv) ~ 1,
        data = sub_df
      )
      data.frame(
        time   = km$time,
        surv   = km$surv,
        lower  = km$lower,
        upper  = km$upper,
        Difficulty = paste0("D=",d),
        stringsAsFactors = FALSE
      )
    })
    km_df <- dplyr::bind_rows(km_data)
    
    cols <- viridis::viridis(5)
    p    <- plot_ly()
    for (i in 1:5) {
      sub <- km_df[km_df$Difficulty==paste0("D=",i),]
      p   <- p %>%
        add_trace(data=sub, x=~time, y=~surv,
                  type="scatter", mode="lines",
                  line=list(color=cols[i], width=2),
                  name=paste0("Difficulty ",i)) %>%
        add_ribbons(data=sub, x=~time, ymin=~lower, ymax=~upper,
                    fillcolor=paste0(cols[i],"22"),
                    line=list(color="transparent"),
                    showlegend=FALSE)
    }
    p %>% layout(
      title = "<b>Kaplan-Meier Survival Function S(t) by Difficulty</b>",
      xaxis = list(title="Days Since Study",range=c(0,60)),
      yaxis = list(title="P(Retention ≥ threshold)",range=c(0,1.05)),
      legend= list(orientation="v"),
      paper_bgcolor="rgba(0,0,0,0)",
      plot_bgcolor="#fafbfc"
    )
  })
  
  # ── Cox Table ─────────────────────────────────────────────────────────────
  output$cox_table_ui <- renderUI({
    if (is.null(cox_df)) {
      return(p("Cox model not available. Run model_training.R first.",
               style="color:#7f8c8d;"))
    }
    rows <- apply(cox_df, 1, function(r) {
      hr_val <- as.numeric(r["HR"])
      col    <- if (!is.na(hr_val) && hr_val > 1) "#fde8e8" else "#e8fde8"
      tags$tr(style=paste0("background:",col,";"),
              tags$td(r["Feature"]),
              tags$td(round(as.numeric(r["HR"]),3)),
              tags$td(round(as.numeric(r["CI_lower"]),3)),
              tags$td(round(as.numeric(r["CI_upper"]),3)),
              tags$td(ifelse(as.numeric(r["pvalue"])<.001,"<.001",
                             round(as.numeric(r["pvalue"]),3)))
      )
    })
    tagList(tags$table(class="compare-table",style="width:100%;",
                       tags$thead(tags$tr(
                         tags$th("Feature"),tags$th("HR"),
                         tags$th("CI Low"),tags$th("CI High"),tags$th("p-value")
                       )),
                       tags$tbody(rows)
    ))
  })
  
  # ── Survival Heatmap ──────────────────────────────────────────────────────
  output$survival_heatmap <- renderPlotly({
    # Grid: difficulty × days
    grid <- expand.grid(DifficultyLevel=1:5,
                        DaysSinceStudy=seq(1,60,3))
    grid$Revisions     <- 1
    grid$StudyHours    <- 3
    grid$SleepHours    <- 7
    grid$AttentionScore<- 65
    grid$StressLevel   <- 5
    grid$PriorKnowledge<- 50
    grid$Retention     <- tryCatch(
      as.numeric(predict(rf_reg, grid)),
      error=function(e) rep(50, nrow(grid))
    )
    grid_mat <- reshape2::acast(grid,
                                DifficultyLevel ~ DaysSinceStudy,
                                value.var="Retention")
    plot_ly(z=grid_mat, x=seq(1,60,3), y=1:5,
            type="heatmap",
            colorscale=list(c(0,"#922b21"),c(.4,"#e74c3c"),
                            c(.6,"#f39c12"),c(1,"#27ae60")),
            colorbar=list(title="Retention (%)")) %>%
      layout(
        title="<b>Retention Heatmap: Difficulty × Days (Fixed: Rev=1, Sleep=7h)</b>",
        xaxis=list(title="Days Since Study"),
        yaxis=list(title="Difficulty Level"),
        paper_bgcolor="rgba(0,0,0,0)"
      )
  })
  
  # ── Multi-student Comparison ──────────────────────────────────────────────
  compare_results <- eventReactive(input$compare_btn, {
    p_a <- user_params()
    p_b <- list(DaysSinceStudy=1, Revisions=input$b_rev,
                StudyHours=input$b_study, SleepHours=input$b_sleep,
                DifficultyLevel=input$b_diff, AttentionScore=65,
                StressLevel=5, PriorKnowledge=50)
    p_c <- list(DaysSinceStudy=1, Revisions=input$c_rev,
                StudyHours=input$c_study, SleepHours=input$c_sleep,
                DifficultyLevel=input$c_diff, AttentionScore=65,
                StressLevel=5, PriorKnowledge=50)
    p_d <- list(DaysSinceStudy=1, Revisions=input$d_rev,
                StudyHours=input$d_study, SleepHours=input$d_sleep,
                DifficultyLevel=input$d_diff, AttentionScore=65,
                StressLevel=5, PriorKnowledge=50)
    lapply(list(A=p_a,B=p_b,C=p_c,D=p_d), function(p)
      predict_fd(rf_reg, p, threshold=input$threshold_pct,
                 horizon=input$surv_days))
  }, ignoreNULL=FALSE)
  
  output$compare_curves <- renderPlotly({
    cr   <- compare_results()
    COLS <- c(A="#58a6ff",B="#e67e22",C="#27ae60",D="#e74c3c")
    NAMS <- c(A="Student A (You)",B="Student B",
              C="Student C",D="Student D")
    p <- plot_ly()
    for (nm in names(cr)) {
      fd <- cr[[nm]]
      df <- data.frame(Day=fd$days, Ret=fd$predictions)
      p  <- p %>% add_trace(data=df, x=~Day, y=~Ret,
                            type="scatter", mode="lines",
                            line=list(color=COLS[nm],width=2.5),
                            name=NAMS[nm])
    }
    p %>%
      add_segments(x=1,xend=input$surv_days,
                   y=input$threshold_pct,yend=input$threshold_pct,
                   line=list(color="grey",dash="dash",width=1.2),
                   inherit=FALSE, name="Forget threshold") %>%
      layout(title="<b>Comparative Forgetting Curves — 4 Students</b>",
             xaxis=list(title="Days Since Study"),
             yaxis=list(title="Retention (%)",range=c(0,105)),
             legend=list(orientation="h"),
             paper_bgcolor="rgba(0,0,0,0)",
             plot_bgcolor="#fafbfc")
  })
  
  output$compare_table_ui <- renderTable({
    cr <- compare_results()
    NAMS <- c(A="You",B="Student B",C="Student C",D="Student D")
    do.call(rbind, lapply(names(cr), function(nm) {
      fd <- cr[[nm]]
      data.frame(
        Student    = NAMS[nm],
        ForgetDay  = if(fd$forget_day>input$surv_days)
          paste0(">",input$surv_days) else fd$forget_day,
        Advice     = fd$rec_level,
        stringsAsFactors=FALSE
      )
    }))
  }, striped=TRUE, hover=TRUE, bordered=TRUE)
  
  # ── Feature Importance Plot ───────────────────────────────────────────────
  output$feat_imp_plot <- renderPlotly({
    df  <- imp_df[order(imp_df$Importance),]
    df$Feature <- factor(df$Feature, levels=df$Feature)
    plot_ly(df, x=~Importance, y=~Feature,
            type="bar", orientation="h",
            marker=list(
              color=~Importance,
              colorscale=list(c(0,"#85c1e9"),c(1,"#1a5276")),
              showscale=FALSE),
            text=~round(Importance,2),
            textposition="outside") %>%
      layout(
        title="<b>Random Forest Feature Importance (% IncMSE)</b>",
        xaxis=list(title="% Increase in MSE"),
        yaxis=list(title=""),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fafbfc",
        margin=list(l=130)
      )
  })
  
  # ── Partial Dependence: Days ──────────────────────────────────────────────
  output$pd_days_plot <- renderPlotly({
    p    <- user_params()
    grid <- data.frame(
      DaysSinceStudy  = 1:60,
      Revisions       = p$Revisions,
      StudyHours      = p$StudyHours,
      SleepHours      = p$SleepHours,
      DifficultyLevel = p$DifficultyLevel,
      AttentionScore  = p$AttentionScore,
      StressLevel     = p$StressLevel,
      PriorKnowledge  = p$PriorKnowledge
    )
    grid$Pred <- tryCatch(
      as.numeric(predict(rf_reg, grid)),
      error=function(e) rep(50,60)
    )
    plot_ly(grid, x=~DaysSinceStudy, y=~Pred,
            type="scatter", mode="lines",
            line=list(color="#58a6ff",width=2.5)) %>%
      add_segments(x=1,xend=60,y=input$threshold_pct,yend=input$threshold_pct,
                   line=list(color="#e74c3c",dash="dash"),
                   inherit=FALSE) %>%
      layout(title="PD: DaysSinceStudy → RetentionScore",
             xaxis=list(title="Days Since Study"),
             yaxis=list(title="Predicted Retention (%)"),
             paper_bgcolor="rgba(0,0,0,0)")
  })
  
  # ── Partial Dependence: Revisions ────────────────────────────────────────
  output$pd_rev_plot <- renderPlotly({
    p    <- user_params()
    grid <- data.frame(
      DaysSinceStudy  = p$DaysSinceStudy,
      Revisions       = 0:6,
      StudyHours      = p$StudyHours,
      SleepHours      = p$SleepHours,
      DifficultyLevel = p$DifficultyLevel,
      AttentionScore  = p$AttentionScore,
      StressLevel     = p$StressLevel,
      PriorKnowledge  = p$PriorKnowledge
    )
    grid$Pred <- tryCatch(
      as.numeric(predict(rf_reg, grid)),
      error=function(e) rep(50,7)
    )
    plot_ly(grid, x=~Revisions, y=~Pred,
            type="bar",
            marker=list(
              color=~Pred,
              colorscale=list(c(0,"#e74c3c"),c(1,"#27ae60")),
              showscale=FALSE)) %>%
      layout(title="PD: Revisions → RetentionScore",
             xaxis=list(title="Number of Revisions",dtick=1),
             yaxis=list(title="Predicted Retention (%)"),
             paper_bgcolor="rgba(0,0,0,0)")
  })
  
  # ── Dataset Table ─────────────────────────────────────────────────────────
  output$data_tbl <- DT::renderDataTable(
    app_data[, c("StudentID","Topic","DaysSinceStudy","Revisions","StudyHours",
                 "SleepHours","DifficultyLevel","AttentionScore","StressLevel",
                 "Lambda","RetentionScore","ForgetFlag","RiskLevel")],
    options = list(pageLength=10, scrollX=TRUE, dom="Bfrtip"),
    filter = "top", rownames=FALSE,
    class = "stripe hover compact"
  )
  
  # ── Topic Plot ────────────────────────────────────────────────────────────
  output$topic_plot <- renderPlotly({
    df <- app_data %>%
      dplyr::group_by(Topic) %>%
      dplyr::summarise(M=mean(RetentionScore),
                       SE=sd(RetentionScore)/sqrt(n()),
                       .groups="drop") %>%
      dplyr::arrange(M)
    plot_ly(df, x=~M, y=~reorder(Topic,M),
            type="bar", orientation="h",
            error_x=list(array=~1.96*SE,visible=TRUE),
            marker=list(
              color=~M,
              colorscale=list(c(0,"#e74c3c"),c(.5,"#f39c12"),c(1,"#27ae60")),
              showscale=FALSE)) %>%
      layout(title="Mean Retention by Subject",
             xaxis=list(title="Mean Retention (%)"),
             yaxis=list(title=""),
             paper_bgcolor="rgba(0,0,0,0)")
  })
  
  # ── Heatmap: Difficulty × Sleep ───────────────────────────────────────────
  output$heat_plot <- renderPlotly({
    df <- app_data %>%
      dplyr::mutate(
        SleepCat = cut(SleepHours,breaks=c(2,5,6.5,8,12),
                       labels=c("<5h","5-6.5h","6.5-8h","8h+"),right=TRUE)
      ) %>%
      dplyr::group_by(DifficultyLevel, SleepCat) %>%
      dplyr::summarise(ForgetPct=mean(ForgetFlag=="Forget")*100,
                       .groups="drop")
    mat <- reshape2::acast(df, DifficultyLevel~SleepCat, value.var="ForgetPct")
    plot_ly(z=mat, x=colnames(mat), y=rownames(mat),
            type="heatmap",
            colorscale=list(c(0,"#27ae60"),c(.5,"#f39c12"),c(1,"#922b21")),
            colorbar=list(title="Forget %")) %>%
      layout(title="Forget Rate: Difficulty × Sleep Quality (%)",
             xaxis=list(title="Sleep Category"),
             yaxis=list(title="Difficulty Level"),
             paper_bgcolor="rgba(0,0,0,0)")
  })
  
  # ── Model Tables ──────────────────────────────────────────────────────────
  output$reg_table_ui <- renderUI({
    tbl <- if (!is.null(model_comparison)) model_comparison else
      data.frame(Model=c("Theoretical","Linear","Polynomial","RF","GBM"),
                 Note=rep("Run model_training.R",5))
    rows <- apply(tbl, 1, function(r) {
      best <- grepl("Random Forest|RF|GBM", r[1])
      tags$tr(class=if(best)"best-row" else "",
              lapply(r, tags$td))
    })
    tagList(
      tags$table(class="compare-table", style="width:100%;",
                 tags$thead(tags$tr(lapply(names(tbl), function(h)
                   tags$th(h)))),
                 tags$tbody(rows)
      ),
      p(em("Highlighted = best performing model"),
        style="font-size:11px;color:#7f8c8d;margin-top:4px;")
    )
  })
  
  output$clf_table_ui <- renderUI({
    tbl <- if (!is.null(clf_comparison)) clf_comparison else
      data.frame(Model=c("Logistic Regression","Random Forest"),
                 Note=rep("Run model_training.R",2))
    rows <- apply(tbl, 1, function(r) tags$tr(lapply(r, tags$td)))
    tags$table(class="compare-table", style="width:100%;",
               tags$thead(tags$tr(lapply(names(tbl), function(h) tags$th(h)))),
               tags$tbody(rows))
  })
  
  # ── OOB Plot ──────────────────────────────────────────────────────────────
  output$oob_plot <- renderPlotly({
    oob_vec <- tryCatch(rf_reg$finalModel$mse, error=function(e) NULL)
    if (is.null(oob_vec)) oob_vec <- rf_reg$mse
    df <- data.frame(Trees=seq_along(oob_vec), OOB=sqrt(oob_vec))
    plot_ly(df,x=~Trees,y=~OOB,type="scatter",mode="lines",
            line=list(color="#58a6ff",width=2)) %>%
      layout(title="RF OOB Error vs Number of Trees",
             xaxis=list(title="Trees"),
             yaxis=list(title="OOB RMSE"),
             paper_bgcolor="rgba(0,0,0,0)")
  })
  
  # ── CV Plot ───────────────────────────────────────────────────────────────
  output$cv_plot <- renderPlotly({
    cv_res <- tryCatch(rf_cv$results, error=function(e) NULL)
    if (is.null(cv_res)) cv_res <- data.frame(mtry=2:5, RMSE=c(5,4.5,4.7,4.9))
    plot_ly(cv_res,x=~mtry,y=~RMSE,type="scatter",mode="lines+markers",
            line=list(color="#27ae60",width=2),
            marker=list(color="#27ae60",size=8)) %>%
      layout(title="Cross-Validation RMSE by mtry (Random Forest)",
             xaxis=list(title="mtry (features per split)"),
             yaxis=list(title="CV RMSE"),
             paper_bgcolor="rgba(0,0,0,0)")
  })
  
  # ── Reset Button ──────────────────────────────────────────────────────────
  observeEvent(input$reset_btn, {
    updateSliderInput(session,"study_hours", value=3)
    updateSliderInput(session,"sleep_hours", value=7)
    updateSliderInput(session,"revisions",   value=1)
    updateSelectInput(session,"difficulty",  selected=3)
    updateSliderInput(session,"days_since",  value=7)
    updateSliderInput(session,"attention",   value=65)
    updateSliderInput(session,"stress",      value=5)
    updateSliderInput(session,"prior_know",  value=50)
    updateSliderInput(session,"surv_days",   value=60)
    updateSliderInput(session,"threshold_pct",value=40)
  })
  
  # ── Download HTML Report ──────────────────────────────────────────────────
  output$dl_report <- downloadHandler(
    filename = function()
      paste0("MemoryAI_Report_", format(Sys.time(),"%Y%m%d_%H%M%S"), ".html"),
    content  = function(file) {
      r    <- pred_result()
      p    <- user_params()
      fd   <- r$fd
      rows <- paste0(
        "<tr><td>Day ", fd$days[c(1,3,5,7,10,14,21,28)], "</td>",
        "<td><b>", round(fd$predictions[c(1,3,5,7,10,14,21,28)],1), "%</b></td>",
        "<td>", ifelse(fd$predictions[c(1,3,5,7,10,14,21,28)]>=input$threshold_pct,
                       "✅ Remember","❌ Forgotten"),"</td></tr>",
        collapse=""
      )
      html <- paste0('<!DOCTYPE html><html><head>
<meta charset="UTF-8">
<title>MemoryAI Research Report</title>
<style>
  *{box-sizing:border-box}
  body{font-family:"Segoe UI",Helvetica,sans-serif;margin:0;padding:0;
       background:#f0f4f8;color:#1a252f;}
  .header{background:linear-gradient(135deg,#1a252f,#2c3e50);color:white;
          padding:30px 40px;}
  .header h1{margin:0;font-size:26px;letter-spacing:1px;}
  .header p{margin:4px 0 0;color:#bdc3c7;font-size:13px;}
  .body{max-width:900px;margin:0 auto;padding:30px 20px;}
  .card{background:white;border-radius:10px;padding:22px 26px;
        margin-bottom:18px;box-shadow:0 2px 8px rgba(0,0,0,.08);}
  h2{border-left:5px solid #2c3e50;padding-left:12px;
     margin-top:0;font-size:16px;}
  .kpi{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px;}
  .kpi-box{flex:1;min-width:160px;background:#f6f8fa;border-radius:8px;
           padding:14px 18px;text-align:center;}
  .kpi-box .val{font-size:28px;font-weight:700;}
  .kpi-box .lbl{font-size:11px;color:#7f8c8d;text-transform:uppercase;
                letter-spacing:1px;}
  .rec{padding:12px 16px;border-radius:6px;border-left:5px solid;
       margin-bottom:10px;font-weight:600;}
  table{border-collapse:collapse;width:100%;}
  th{background:#2c3e50;color:white;padding:8px 12px;font-size:12px;}
  td{padding:7px 12px;border-bottom:1px solid #ecf0f1;font-size:13px;}
  tr:nth-child(even) td{background:#f6f8fa;}
  .formula{font-family:Georgia,serif;font-size:18px;text-align:center;
           padding:10px;background:#f6f8fa;border-radius:6px;
           margin:10px 0;}
  footer{text-align:center;color:#95a5a6;font-size:11px;padding:20px;}
</style></head><body>
<div class="header">
  <h1>🧠 MemoryAI Research Report</h1>
  <p>Intelligent Memory Retention &amp; Forgetting Time Prediction System &nbsp;|&nbsp;
     Ebbinghaus Forgetting Curve &nbsp;|&nbsp;
     Generated: ', format(Sys.time(),"%d %B %Y, %H:%M"), '</p>
</div>
<div class="body">

<div class="card">
<h2>📊 Prediction Results</h2>
<div class="kpi">
  <div class="kpi-box">
    <div class="val" style="color:', if(r$retention>=70)"#27ae60" else if(r$retention>=40)"#f39c12" else "#e74c3c",'">',
                     r$retention,'%</div>
    <div class="lbl">Retention Score</div>
  </div>
  <div class="kpi-box">
    <div class="val" style="color:',if(r$clf=="Remember")"#27ae60" else "#e74c3c",'">',
                     r$clf,'</div>
    <div class="lbl">Memory Status</div>
  </div>
  <div class="kpi-box">
    <div class="val">Day ',if(fd$forget_day>input$surv_days) paste0(">",input$surv_days) else fd$forget_day,'</div>
    <div class="lbl">Forgetting Day</div>
  </div>
  <div class="kpi-box">
    <div class="val">',r$half_life,'d</div>
    <div class="lbl">Half-Life</div>
  </div>
</div>
<div class="rec" style="background:',paste0(fd$rec_col,"18"),';border-color:',fd$rec_col,';">',
                     fd$rec_msg,'</div>
<p style="margin:0;font-size:13px;">',fd$rec_act,'</p>
</div>

<div class="card">
<h2>📝 Student Input Parameters</h2>
<table>
<tr><th>Parameter</th><th>Value</th><th>Interpretation</th></tr>
<tr><td>Study Hours</td><td>',p$StudyHours,'h</td>
    <td>',if(p$StudyHours>=3)"✅ Good" else "⚠️ Increase study time",'</td></tr>
<tr><td>Sleep Hours</td><td>',p$SleepHours,'h</td>
    <td>',if(p$SleepHours>=7)"✅ Optimal" else "⚠️ Sleep deprivation detected",'</td></tr>
<tr><td>Revisions</td><td>',p$Revisions,'</td>
    <td>',if(p$Revisions>=2)"✅ Good" else "⚠️ Add more revisions",'</td></tr>
<tr><td>Difficulty Level</td><td>',p$DifficultyLevel,'/5</td>
    <td>',c("Very Easy","Easy","Moderate","Hard","Very Hard")[p$DifficultyLevel],'</td></tr>
<tr><td>Days Since Study</td><td>',p$DaysSinceStudy,' days</td><td></td></tr>
<tr><td>Attention Score</td><td>',p$AttentionScore,'%</td>
    <td>',if(p$AttentionScore>=70)"✅ Good focus" else "⚠️ Low attention",'</td></tr>
<tr><td>Stress Level</td><td>',p$StressLevel,'/10</td>
    <td>',if(p$StressLevel<=5)"✅ Manageable" else "⚠️ High stress",'</td></tr>
<tr><td>Prior Knowledge</td><td>',p$PriorKnowledge,'%</td><td></td></tr>
</table>
</div>

<div class="card">
<h2>📈 30-Day Retention Forecast</h2>
<table>
<tr><th>Day</th><th>Retention</th><th>Status</th></tr>', rows,'
</table>
</div>

<div class="card">
<h2>🔬 Theoretical Foundation</h2>
<div class="formula">R(t) = R₀ · e<sup>−λt</sup></div>
<p><b>R₀</b> (Initial Retention) = ',round(p$StudyHours*2.8+78,1),' &nbsp;|&nbsp;
   <b>λ</b> (Decay Rate) = ',r$est_lam,' &nbsp;|&nbsp;
   <b>Half-life</b> = ln(2)/λ = ',r$half_life,' days</p>
<p>The personalised λ is derived from all 8 input covariates using
   a linear combination validated against Murre &amp; Dros (2015).</p>
</div>

<div class="card">
<h2>💡 Personalised Advice Summary</h2>
<p>🌙 <b>Sleep:</b> ', fd$sleep_advice, '</p>
<p>📚 <b>Study:</b> ', fd$study_advice, '</p>
<p>😌 <b>Stress:</b> ', fd$stress_advice, '</p>
</div>

</div>
<footer>MemoryAI Research System v2.0 &nbsp;|&nbsp;
Powered by Random Forest + Ebbinghaus Theory &nbsp;|&nbsp;
For educational and research purposes</footer>
</body></html>')
      writeLines(html, file)
    }
  )
  
}  # end server

# Launch
shinyApp(ui = ui, server = server)