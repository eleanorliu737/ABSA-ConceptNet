# Enhancing Aspect-Based Sentiment Analysis with ConceptNet

MSc Computer Science (Artificial Intelligence) thesis project — School of Computer Science, University of Galway (June 2024). A controlled study of whether enriching text with the **ConceptNet** knowledge graph improves **Aspect-Based Sentiment Analysis (ABSA)**, specifically the Aspect Sentiment Classification (ASC) sub-task, on top of BERT features and an SVM classifier.

> 用 ConceptNet 知识图谱增强的方面级情感分析 —— 爱尔兰国立高威大学计算机学院人工智能硕士毕业项目（2024 年 6 月）。这是一项对照实验研究：在 BERT 特征 + SVM 分类器的基础上，探究引入 **ConceptNet** 知识图谱对文本做语义增强，是否能提升**方面级情感分析（ABSA）**，具体针对方面情感分类（ASC）子任务。

---

## Overview

Traditional sentiment analysis judges the polarity of a whole text, but real reviews mix opinions — a restaurant's *food* can be praised while its *service* is criticised in the same sentence. ABSA breaks a review into individual aspects and predicts the sentiment of each. This project asks a focused question: **does injecting external commonsense knowledge from ConceptNet into the input text help a BERT+SVM ASC model?**

The design is a controlled comparison between a **baseline** experiment (BERT features only) and a **ConceptNet-enhanced** experiment (text enriched with ConceptNet related terms before BERT encoding), evaluated on two domains (restaurant and laptop reviews), followed by optimisation experiments (feature selection and class-imbalance handling).

> 传统情感分析只判断整段文本的情感倾向，但真实评论往往观点混杂——同一句话里餐厅的*食物*被称赞、*服务*却被批评。ABSA 把评论拆成一个个方面，分别预测每个方面的情感。本项目聚焦一个问题：**把 ConceptNet 的外部常识知识注入输入文本，能否帮助 BERT+SVM 的 ASC 模型？**
>
> 实验设计是一个对照比较：**基线**实验（仅用 BERT 特征）对比 **ConceptNet 增强**实验（在 BERT 编码前，用 ConceptNet 相关词对文本做增强），在餐厅和笔记本电脑两个领域上评估，随后再做优化实验（特征选择与类别不平衡处理）。

---

## Method / Pipeline

```
TSV review data  →  preprocess (align each review to one label; NULL for implicit terms)
                 →  [optional] ConceptNet enrichment of review / aspect_term / sentiment_term
                 →  BERT feature extraction  (bert-base-uncased, mean-pooled last hidden state → 768-dim vector)
                 →  SVM classifier  (GridSearchCV over C / kernel / gamma)
                 →  evaluation  (accuracy, precision/recall/F1, macro & weighted averages)
                 →  optimisation  (SelectKBest feature selection, SMOTE for class imbalance)
```

- **Input format** fed to BERT: `[CLS] review [SEP] aspect_term [SEP] sentiment_term [SEP]`, truncated/padded to 512 tokens.
- **ConceptNet enrichment** queries the ConceptNet API and keeps the most relevant edges — `IsA`, `RelatedTo`, `Synonym`, `HasA`, `PartOf`, `UsedFor`, `CapableOf` — with a local pickle cache (`conceptnet_cache.pkl`) so runs are fast and resumable. Reviews are POS-tagged and only nouns are enriched; aspect/sentiment terms are enriched word by word.
- **Labels**: `0` = negative, `1` = neutral, `2` = positive.

> **方法 / 流程**：TSV 评论数据 → 预处理（每条评论对齐到单一标签，隐式项用 NULL 填充）→〔可选〕对 review / aspect_term / sentiment_term 做 ConceptNet 增强 → BERT 特征提取（bert-base-uncased，对最后一层隐状态做平均池化得到 768 维向量）→ SVM 分类器（用 GridSearchCV 搜索 C / 核函数 / gamma）→ 评估（准确率、精确率/召回率/F1、宏平均与加权平均）→ 优化（SelectKBest 特征选择、SMOTE 处理类别不平衡）。
>
> 喂给 BERT 的输入格式为 `[CLS] review [SEP] aspect_term [SEP] sentiment_term [SEP]`，截断/补齐到 512 个 token。ConceptNet 增强会调用 ConceptNet API，保留最相关的边（`IsA`、`RelatedTo`、`Synonym`、`HasA`、`PartOf`、`UsedFor`、`CapableOf`），并用本地 pickle 缓存（`conceptnet_cache.pkl`）加速、支持断点续跑。评论经词性标注后只增强名词；aspect/sentiment 词则逐词增强。标签：`0`=负面，`1`=中性，`2`=正面。

---

## Repository structure

| File | Description |
|------|-------------|
| `ASC_Baseline_rest.ipynb` | Baseline experiment (BERT + SVM) on the restaurant-ACOS dataset |
| `ASC_Conceptnet_rest.ipynb` | ConceptNet-enhanced experiment + SelectKBest / SMOTE tuning on restaurant-ACOS |
| `ASC_Conceptnet_laptop.ipynb` | Baseline vs. ConceptNet-enhanced experiment on the larger laptop-ACOS dataset |
| `conceptnet_cache.pkl` | Cached ConceptNet API responses (pickle) to avoid repeated network calls |

> **仓库结构**：`ASC_Baseline_rest.ipynb`—餐厅数据集上的基线实验（BERT+SVM）；`ASC_Conceptnet_rest.ipynb`—餐厅数据集上的 ConceptNet 增强实验，含 SelectKBest / SMOTE 调优；`ASC_Conceptnet_laptop.ipynb`—在更大的笔记本电脑数据集上的基线对比 ConceptNet 增强实验；`conceptnet_cache.pkl`—缓存的 ConceptNet API 响应（pickle 格式），避免重复网络请求。

---

## Key results (restaurant-ACOS, test set = 916 samples)

**Baseline — feature combination matters:**

| Features fed to BERT | Accuracy |
|----------------------|:--------:|
| reviews | 84.17% |
| reviews + aspect_terms | 84.17% |
| reviews + aspect_terms + sentiment_terms | **84.83%** |

**ConceptNet enrichment — which term to enrich:**

| Enrichment target | Accuracy |
|-------------------|:--------:|
| reviews | 73.25% |
| aspect_terms | 83.30% |
| sentiment_terms | **84.83%** |

**Baseline vs. ConceptNet, and optimisation:**

| Configuration | Accuracy |
|---------------|:--------:|
| Baseline (best) | 84.83% |
| ConceptNet enrichment (sentiment_terms) | 84.83% |
| + SelectKBest feature selection | **85.15%** |
| + SelectKBest + SMOTE | 83.95% |
| Baseline on laptop-ACOS (larger dataset) | 87.25% |

> **主要结果**（餐厅数据集，测试集 916 条）：基线实验中特征组合很关键——同时用 reviews + aspect_terms + sentiment_terms 三种特征效果最好（84.83%）。ConceptNet 增强中，以 sentiment_terms 作为增强对象效果最佳（84.83%）。对比之下：ConceptNet 增强（84.83%）与基线（84.83%）总体准确率**持平**；加 SelectKBest 特征选择略升到 85.15%；再加 SMOTE 反而降到 83.95%。在更大的笔记本电脑数据集上，基线准确率为 87.25%。

---

## Key findings

1. **More features help BERT.** Concatenating review + aspect_term + sentiment_term gives the best baseline extraction.
2. **For ASC, enrich the sentiment terms.** When adding ConceptNet knowledge, using `sentiment_terms` as the enrichment target beats enriching reviews or aspect terms.
3. **ConceptNet did not improve overall accuracy** here — enhanced and baseline models tie at 84.83%. Naively injecting external knowledge is not enough; the *how* matters more than the *whether*.
4. **SMOTE was not effective** at fixing class imbalance in this setup — it slightly raised minority-class recall but lowered overall accuracy.
5. **SelectKBest gave a small, honest gain** (84.83% → 85.15%).

This is deliberately reported as a **nuanced / partly-negative result**: the study's value is in the rigorous controlled design and the map it draws for future knowledge-graph + ABSA work (deeper knowledge-injection layers, graph embeddings / knowledge distillation for efficiency, better data-augmentation for class imbalance), not in a headline accuracy win.

> **主要发现**：(1) 特征越多，BERT 提取越好——拼接 review + aspect_term + sentiment_term 是最优基线。(2) 做 ASC 时，增强 sentiment 词最有效——ConceptNet 增强以 `sentiment_terms` 为对象优于增强评论或方面词。(3) ConceptNet 在本实验中**没有提升总体准确率**——增强与基线都停在 84.83%；简单粗暴地注入外部知识并不够，"怎么用"比"用不用"更关键。(4) SMOTE 在此设置下**并不有效**——略微提高少数类召回，却拉低总体准确率。(5) SelectKBest 带来了小而真实的提升（84.83% → 85.15%）。
>
> 这里刻意如实呈现一个**审慎/部分为负**的结果：本研究的价值在于严谨的对照设计，以及为未来"知识图谱 + ABSA"工作绘制的路线图（更深的知识注入层、用图嵌入 / 知识蒸馏提升效率、用更好的数据增强解决类别不平衡），而不在于某个抢眼的准确率提升。

---

## Data

The **ACOS** datasets (restaurant & laptop) are used — quadruple-annotated (aspect, category, opinion, sentiment) reviews with explicit and **implicit** aspect/sentiment terms.

- restaurant-ACOS: ~2,484 processed training records; 916 test samples.
- laptop-ACOS: 2,934 train / 816 test / 326 dev reviews (~2× larger).

Datasets are **not** redistributed here. Download them from the original source: <https://github.com/NUSTM/ACOS/tree/main/data>

> **数据**：使用 **ACOS** 数据集（餐厅与笔记本电脑）——四元组标注（方面、类别、观点、情感），包含显式与**隐式**的方面/情感项。餐厅集约 2,484 条处理后训练记录、916 条测试样本；笔记本电脑集为 2,934 训练 / 816 测试 / 326 开发（约大一倍）。本仓库**不**转发数据集，请从原始来源下载：<https://github.com/NUSTM/ACOS/tree/main/data>

---

## How to run

1. Install dependencies:
   ```bash
   pip install torch transformers scikit-learn imbalanced-learn pandas numpy nltk
   ```
2. Download the ACOS data (link above) and place the TSV files where the notebooks expect them (adjust the paths at the top of each notebook).
3. Open a notebook in Jupyter and run the cells top to bottom:
   - `ASC_Baseline_rest.ipynb` for the baseline,
   - `ASC_Conceptnet_rest.ipynb` for the ConceptNet-enhanced run (uses/updates `conceptnet_cache.pkl`),
   - `ASC_Conceptnet_laptop.ipynb` for the larger laptop-domain comparison.

The first ConceptNet run populates the cache by calling the ConceptNet API; later runs reuse `conceptnet_cache.pkl` and are much faster. A GPU is recommended for BERT feature extraction.

> **运行方式**：(1) 安装依赖：`pip install torch transformers scikit-learn imbalanced-learn pandas numpy nltk`。(2) 下载 ACOS 数据（见上方链接），把 TSV 文件放到 notebook 期望的位置（在每个 notebook 顶部调整路径）。(3) 用 Jupyter 打开 notebook 从上到下运行：`ASC_Baseline_rest.ipynb` 跑基线，`ASC_Conceptnet_rest.ipynb` 跑 ConceptNet 增强（会读写 `conceptnet_cache.pkl`），`ASC_Conceptnet_laptop.ipynb` 跑更大的笔记本电脑领域对比。首次 ConceptNet 运行会调用 API 填充缓存，之后复用 `conceptnet_cache.pkl` 会快很多。建议用 GPU 做 BERT 特征提取。

---

## Tech stack

`BERT (bert-base-uncased)` · `Transformers` · `PyTorch` · `scikit-learn (SVM, GridSearchCV, SelectKBest)` · `imbalanced-learn (SMOTE)` · `ConceptNet API` · `pandas` · `NLTK`

---

## Citation & credits

- **Author:** Yujia Liu
- **Supervisors:** Prof. Dr. Paul Buitelaar & Gaurav Negi
- **Institution:** School of Computer Science, University of Galway — MSc in Computer Science (Artificial Intelligence), June 2024
- **Thesis:** *Enhancing Aspect-Based Sentiment Analysis with ConceptNet*

> **引用与致谢**：作者 Yujia Liu；导师 Prof. Dr. Paul Buitelaar 与 Gaurav Negi；单位为高威大学计算机学院人工智能硕士（2024 年 6 月）；论文题为 *Enhancing Aspect-Based Sentiment Analysis with ConceptNet*。
