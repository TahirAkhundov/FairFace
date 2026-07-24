# Demographic Fairness in Face Attribute Recognition

**Course:** Machine Learning (Summer 2026)  
**Deadline:** Sunday, 28 June 2026 (no extension)  
**Main file:** `demographic-fairness-in-face-attribute-recognition-local.ipynb`

> Fill in before presentation: **Group #**, **Team members**, **Matriculation numbers**

---

## What this project is about (30-second version)

We study whether a face attribute model is **fair across demographic groups**. We use **FairFace** (race, age, gender labels), convert each face to a **512-number ArcFace vector**, train small **MLP classifiers**, and compare accuracy for **well-represented vs under-represented groups**.

**Main answer:** High overall accuracy does **not** mean fair performance. Minority / scarce groups often do worse — especially at **age extremes** (infants and elderly).

---

## What the course expects (from project instructions)

This is **not** a “download data + train one model + report accuracy” task. You must show:

| Requirement | What it means for us |
|-------------|----------------------|
| Problem understanding | Explain *why* subgroup analysis matters for face attributes |
| Data review | Know FairFace labels, splits, imbalance, missing values |
| Justified methodology | ArcFace + MLP baseline, then fairness metrics + mitigations |
| Correct evaluation | Subgroup accuracy, **scarcity gap**, bootstrap CI — not only overall accuracy |
| Baseline | Unmitigated MLP on frozen ArcFace embeddings |
| Error analysis | Show failure cases (rare race×age cells, age extremes) |
| Limitations | Be honest (frozen embeddings, sparse cells, CPU/GPU runtime) |
| Live demo | Notebook must run; dependencies installed **before** presentation |
| All members know everything | Any member can answer Q&A |

### Required notebook sections (presentation order)

1. Title slide (group, members, matric numbers, date)
2. Problem statement
3. Dataset
4. Methodology
5. Selected models
6. Evaluation criteria
7. Results
8. Error analysis & limitations
9. Conclusion
10. Runnable code demonstration

### Before presentation — team checklist

- [ ] Every member can explain problem, data, method, metrics, results, limits
- [ ] Notebook runs top-to-bottom (or you have a fast demo path + saved outputs)
- [ ] Dependencies installed on **all** laptops
- [ ] Files on GitHub/Drive **and** locally + backup copy
- [ ] Charger + USB-C adapter ready
- [ ] No “AI wrote it” answers — you must own every choice

---

## Folder structure

```
demographic-fairness-in-face-attribute-recognition/
├── demographic-fairness-in-face-attribute-recognition-local.ipynb   # main notebook
├── fairface/
│   ├── train/                          # 86,744 face images
│   ├── val/                            # 10,954 face images
│   ├── fairface_label_train.csv
│   └── fairface_label_val.csv
└── outputs/                            # generated plots & cached embeddings
    ├── eda_distributions.png
    ├── gap_by_task.png
    ├── joint_subgroup.png
    ├── scarcity_vs_accuracy.png
    ├── results_summary.txt
    ├── run_log.txt
    ├── X_train.npy                     # cached ArcFace features (train)
    └── X_val.npy                       # cached ArcFace features (val)
```

**CSV columns:** `file`, `age`, `gender`, `race`, `service_test`

**Label counts:**
- Gender: 2 (Male, Female)
- Age: 9 bins (0-2 … more than 70)
- Race: 7 classes

---

## Setup (do this once per laptop)

1. **Python 3.10+** with Jupyter
2. Open the notebook → run **CELL 03** (install packages) → **Kernel → Restart**
3. Run from **CELL 04** onward
4. Set `DATA_DIR` in **CELL 06** if your FairFace path differs

**Packages:** `insightface`, `opencv-python-headless`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`, `onnxruntime` (GPU if available)

**GPU strongly recommended.** ArcFace on CPU for ~97k images can take **many hours**. Cached `X_train.npy` / `X_val.npy` in `outputs/` skip re-extraction.

---

## Pipeline overview (big picture)

```
FairFace images + CSV labels
        ↓
   EDA (distributions, imbalance)
        ↓
   Define subgroups (race × age) + under/well flag
        ↓
   ArcFace → 512-d embeddings (frozen, not retrained)
        ↓
   MLP heads → predict gender / age / race
        ↓
   Fairness metrics (gap, bootstrap CI, Spearman)
        ↓
   Mitigations (reweight, threshold, TTA, expert heads)
        ↓
   Error analysis + conclusions
```

---

## Code explained (short & simple)

Each notebook cell is numbered (CELL 03, CELL 04, …). Below is what the important blocks **do** in plain language.

### Setup (Cells 03–08)

| Cell | What it does (simple) |
|------|------------------------|
| **03** | Installs all Python libraries |
| **04** | Checks if GPU is available (faster ArcFace) |
| **05–08** | Sets folder paths (`fairface/`, `outputs/`) and random seed |

### Load data (Cells 09–12)

| Cell | What it does (simple) |
|------|------------------------|
| **09** | Reads train/val CSV into pandas tables |
| **11** | Fixes image paths so `train/1.jpg` opens correctly |
| **12** | Checks no missing labels; prints race/age/gender categories |

### EDA (Cells 13–16)

| Cell | What it does (simple) |
|------|------------------------|
| **14** | Draws bar charts of race, gender, age counts → saves `eda_distributions.png` |
| **16** | Builds **subgroup** = `race + age` (63 groups). Marks bottom 33% as **under-represented** |

**Key idea:** “Under-represented” = rare in **training** data, not validation.

### ArcFace embeddings (Cells 17–21)

| Cell | What it does (simple) |
|------|------------------------|
| **18** | Loads pretrained ArcFace model (`buffalo_l`) |
| **19** | `extract_embeddings()` — resize face to 112×112 → get 512 numbers per image |
| **21** | Saves/loads `X_train.npy`, `X_val.npy` so you don’t recompute every run |

**Simple analogy:** ArcFace turns each face photo into a **fingerprint vector**. We don’t retrain it — we only train small classifiers on top.

### Baseline MLP (Cells 22–24)

| Cell | What it does (simple) |
|------|------------------------|
| **23** | Scales features; converts text labels to numbers |
| **24** | Trains 3 identical MLPs (256→64 neurons) for gender, age, race |

**Why MLP?** Cheap and good enough once ArcFace already extracted strong features.

### Fairness toolkit (Cells 25–32)

| Function / cell | What it does (simple) |
|-----------------|------------------------|
| `per_subgroup_accuracy()` | Accuracy per race×age group (only if ≥30 val samples) |
| `cohort_gap()` | Compares **under** vs **well** groups; adds 95% confidence interval |
| `scarcity_eval()` | Prints overall accuracy + gap for one task |

**Scarcity gap** = `well_accuracy − under_accuracy`  
Lower gap = fairer. But also check **under accuracy** didn’t drop (avoid “leveling down”).

### Balanced evaluation (Cells 33–35) — important for Q&A

| Cell | What it does (simple) |
|------|------------------------|
| **34** | Makes **50 faces per subgroup** for fair comparison. If val set is too small, borrows from train **and removes those from training**, then **retrains** (no leakage) |
| **35** | Compares balanced vs natural split; runs Spearman test |

**Why?** Tiny groups have noisy accuracy. Balancing fixes that without cheating.

### Mitigations

| Section | What it tries (simple) |
|---------|-------------------------|
| **6 – Reweighting (V2)** | Up-weight rare groups during training (via resampling) |
| **7 – Threshold (V3)** | Different decision threshold per age group for **gender only** |
| **7b – Flip TTA** | Average embedding of original + horizontally flipped face |
| **7c – MoE experts** | Separate MLP per age region (young / middle / old), routed by a gate |

### Results & errors (Cells 45–55)

| Cell | What it does (simple) |
|------|------------------------|
| **46–47** | Summary table + bar chart of gaps → `gap_by_task.png` |
| **49–51** | Error rates by cohort; worst subgroups; example wrong faces |
| **52, 55** | Limitations and written conclusions |

---

## Key numbers to remember (baseline run)

From `outputs/results_summary.txt` (subset mode: 3000 train / 800 val):

| Task | Overall acc | Under acc | Well acc | Gap |
|------|-------------|-----------|----------|-----|
| Gender | 84.3% | 70.9% | 85.2% | **14.3%** |
| Age | 45.9% | 34.6% | 46.7% | **12.2%** |
| Race | 50.5% | 52.7% | 50.3% | −2.4% |

Full notebook run (documented in Section 11) shows significant gaps on the **balanced** split — methodology matters for what you measure.

**Main findings (full run):**
- Scarcity gap is **real** (CIs exclude zero on balanced eval)
- Gap grows: gender < age < race < joint (all 3 correct)
- Worst errors: **infants (0-2)** and **elderly (50+)** in specific races
- **Best mitigation:** age-region expert heads (MoE) — raises under-group accuracy without only hurting the majority
- **Reweighting** often “levels down” (makes everyone worse instead of helping minorities)

---

## Suggested division of prep (adjust for your team size)

| Topic | Who should master it |
|-------|----------------------|
| Problem + research questions | Member A |
| Dataset + EDA + subgroup definition | Member B |
| ArcFace + MLP baseline | Member C |
| Fairness metrics (gap, bootstrap, Spearman) | Member D |
| Mitigations (TTA, MoE, reweight, threshold) | Member E |
| Error analysis + limitations + demo | All |

Everyone still reads the full README and runs the notebook once.

---

## Presentation demo tips

1. **Fast path:** If embeddings exist in `outputs/`, skip Cells 18–21 extraction (loads cache in seconds).
2. **Show live:** EDA plot → baseline accuracies → one gap table → one failure-image grid.
3. **Have screenshots** of full-run outputs if GPU/time is limited.
4. **Explain one mitigation live** (e.g. MoE four-way comparison table).

---

## Potential Q&A (study these)

### Problem & motivation

**Q: What is the main research question?**  
A: Do face attribute models perform equally across demographic groups, or do under-represented groups get lower accuracy?

**Q: Why is overall accuracy not enough for fairness?**  
A: A model can be 85% accurate overall but much worse on rare groups (e.g. elderly Black faces). Fairness needs **subgroup** metrics.

**Q: What is “demographic fairness” in our project?**  
A: We measure whether prediction accuracy differs between well-represented and under-represented **race×age** subgroups.

---

### Dataset

**Q: Why FairFace?**  
A: It has labeled race, age, and gender with official train/val splits — needed for subgroup analysis.

**Q: How big is the dataset?**  
A: ~86.7k train + ~11k val images; 63 race×age intersection subgroups.

**Q: How do you define under-represented groups?**  
A: Subgroups in the **bottom third** of training frequency (≤ 33rd percentile count in train set). Same flag applied to validation rows.

**Q: Did you use the full dataset?**  
A: Full dataset is supported; some runs use a subset for speed. Subset must be **random with fixed seed** and justified as representative.

**Q: Any missing labels or leakage?**  
A: No missing values in CSV. We use official val split; balanced eval borrows from train only with **retrain after removal** to avoid leakage.

---

### Models & methodology

**Q: Why ArcFace instead of training CNN from scratch?**  
A: Strong pretrained face representations; saves time and gives stable 512-d features without fine-tuning a deep network.

**Q: Why not fine-tune ArcFace?**  
A: Limited compute; frozen embeddings isolate how much fairness can be fixed **only at the classifier head**. Limitation: bias in the backbone stays.

**Q: Why MLP with (256, 64)?**  
A: Simple baseline on high-dim embeddings; same architecture for all three tasks so differences come from data/task, not model capacity.

**Q: What is an embedding?**  
A: A fixed-length numeric vector summarizing the face. Similar faces → similar vectors.

**Q: What is TTA (flip)?**  
A: Test-time augmentation: average embedding of original and left-right flipped image → slightly cleaner features.

**Q: What is MoE / expert heads?**  
A: Three specialists (young / middle / old age regions). A **gate** picks which expert predicts. Helps because infant and elderly faces look very different.

**Q: Why three mitigations?**  
A: Course expects thoughtful analysis beyond one model — we compare training-time (reweight), post-processing (threshold), feature (TTA), and architecture (MoE).

---

### Evaluation

**Q: What metrics do you use?**  
A: Accuracy overall; **subgroup accuracy**; **scarcity gap** (well − under); **bootstrap 95% CI**; **Spearman ρ** between training count and subgroup accuracy.

**Q: What is the scarcity gap?**  
A: Difference in accuracy between well-represented and under-represented cohorts. Lower = more fair.

**Q: What is bootstrap CI?**  
A: Resample predictions many times to estimate uncertainty. If CI for gap doesn’t include 0, the gap is likely real.

**Q: What is Spearman correlation here?**  
A: Tests if subgroups with **more training samples** tend to have **higher accuracy**. Positive ρ supports “scarcity hurts performance.”

**Q: Why balanced 50-per-subgroup evaluation?**  
A: Rare groups have too few val images → noisy accuracy. Balancing gives fair comparison; retrain prevents train/test leakage.

**Q: What is “leveling down”?**  
A: Gap shrinks because **well-represented** accuracy drops, not because minorities improve. Bad fairness fix — we report it honestly.

**Q: Why is gender gap smaller than race/age?**  
A: Gender signal is strong in ArcFace features; age (9 classes) and race (7 classes) are harder and more imbalance-sensitive.

**Q: What is the joint (3/3) task?**  
A: Face is “correct” only if gender **and** age **and** race are all right — errors multiply, gap gets worse.

---

### Results & interpretation

**Q: Which groups perform worst?**  
A: Under-represented cells at age extremes — e.g. `0-2` and `more than 70` crossed with various races.

**Q: Which mitigation worked best?**  
A: **Age-region expert heads (MoE)** — biggest gain on under-represented accuracy and joint task. TTA helps moderately. Reweighting mostly levels down.

**Q: Can we claim the model is fair?**  
A: No. We show **significant gaps** remain. Mitigations help but don’t remove bias entirely (especially with frozen ArcFace).

---

### Limitations & ethics

**Q: Main limitations?**  
A: Frozen ArcFace (inherited bias); scarcity confounded with hard ages; sparse cells; gate ~84% accurate; results specific to FairFace crops/labels.

**Q: Ethical concerns?**  
A: Face attribute classification can harm privacy and reinforce stereotypes. Fairness analysis is needed before deployment in biometrics/surveillance.

**Q: Would results generalize to other datasets?**  
A: Not guaranteed — label definitions, image quality, and demographics differ across datasets.

---

### Technical / demo

**Q: Why is extraction slow on CPU?**  
A: ArcFace runs a deep network on every image. GPU uses CUDA; CPU is much slower.

**Q: What if a face image is missing?**  
A: Code uses a blank 112×112 image placeholder (shouldn’t happen if paths are correct).

**Q: Why StandardScaler?**  
A: Puts embedding dimensions on similar scale so MLP trains stably. Fit on train only, apply to val.

**Q: Why threshold tuning only for gender?**  
A: Thresholding needs **binary** scores. Age and race are multiclass — different tools (reweight, experts).

**Q: Did you use AI tools?**  
A: Allowed for help, but team must understand and verify all code, metrics, and claims (course rule).

---

## One-line answers (rapid fire)

| Question | One-line answer |
|----------|-----------------|
| Baseline? | ArcFace embeddings + MLP, no fairness fix |
| Fairness metric? | Scarcity gap between under vs well cohorts |
| Best fix? | Age-region expert MLPs (MoE) |
| Worst failure pattern? | Elderly and infant faces in rare race×age cells |
| Biggest mistake to avoid in Q&A? | “High accuracy = fair model” |

---

## Contact / repo

- Update this section with your **GitHub / Drive link** and team contact.
- Keep notebook + `fairface/` + `outputs/` in sync across all members before 28 June 2026.

---

*Last updated for group prep — align numbers with your latest notebook run before presenting.*
