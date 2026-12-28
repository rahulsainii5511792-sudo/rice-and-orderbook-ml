# Rice classification and order-book forecasting

Two machine learning projects from my Introduction to Machine Learning course, both run as Kaggle competitions (Oct–Nov 2026).

**Final result: 2nd of 66 teams** in the CNN rice competition, and 39th of 159 in order-book forecasting.

| Task | Approach | Validation | Best Kaggle score |
|---|---|---|---|
| Rice, CNNs allowed | ConvNeXt-Tiny + EfficientNetV2-S, 5 folds | 99.44% (out-of-fold) | **99.48%** (private) |
| Rice, classical models only | Hand-crafted features + 34-model stack | 99.28% (out-of-fold) | **99.36%** (public) |
| Order book | Causal features + MLP | 0.455 ± 0.015 (200 held-out sequences) | **0.4486** (public) |

The order-book metric is weighted Pearson correlation; the GRU baseline given with the task scores 0.421.

### Scores by notebook

| Notebooks | Public | Private |
|---|---|---|
| `rice/01` 34-model stack | 0.99360 | not scored |
| `rice/02` 10-model fast version | 0.99200 | 0.99100 (late submission) |
| `rice/03`, `rice/04` CNN ensemble | 0.99460 | 0.99480 |
| `tabular/01`, `tabular/02` MLP | 0.44861 | 0.43642 |
| `tabular/03` LightGBM + MLP blend | 0.44235 | not scored |
| `tabular/04` blend, bonus track | 0.44115 | 0.41489 |

"Not scored" means the notebook was only run on the public test set, before the private data was released.

## Rice varieties

Classify 250×250 photos of single grains as Arborio, Basmati, Ipsala, Jasmine or Karacadag (25,000 training and 15,000 test images).

**Classical pipeline.** Each grain is segmented from its background, rotated to a standard pose and described by shape, contour, texture and HOG features. Most of the remaining errors were Arborio/Karacadag and Basmati/Jasmine, which look alike in overall shape. Fisher vectors of dense SIFT descriptors capture the finer local detail and gave the largest late improvement:

| Version | Main change | Out-of-fold | Public |
|---|---|---|---|
| v6 | MLPs and a stacker | 99.06% | 99.24% |
| v10 | Scale-invariant shape block, more augmentation | 99.19% | 99.16% |
| v11 | Fisher vectors | 99.26% | 99.22% |
| v17 | SVM, Extra-Trees and more Fisher-vector models | 99.28% | 99.36% |

One public-leaderboard image is worth about 0.06%, so I compared versions on the out-of-fold score.

The task had a one-hour limit for test predictions. `02_classical_inference.ipynb` is a 10-model version that handles all 15,000 images in 11 minutes on CPU, at 99.12% out-of-fold.

**CNNs.** Two pretrained backbones fine-tuned with the same folds, averaged over 8 rotations and flips. Training took 3 hours on two T4 GPUs.

## Order-book forecasting

Predict two future price-movement targets at each step of 20,000-row sequences. The training file has 103.8 million rows, and a prediction may only use rows up to the current one.

- 947 causal features per row: EMA deviations, differences, activity and volatility averages, bid/ask aggregates
- MLP averaged over 4 seeds, trained with a loss weighted by |target| to match the metric
- Validation splits whole sequences, with separate sets for tuning and for the final score
- Inference on 300 sequences (5.97 million predictions) takes 23 minutes

`03_blend_training.ipynb` is a second approach: LightGBM, MLPs and ridge on importance-sampled rows. It scored lower on its own held-out set (0.432).

## Layout

```
rice/
  01_classical_training.ipynb    features, 34 models, stacking
  02_classical_inference.ipynb   10-model fast version
  03_cnn_training.ipynb          ConvNeXt + EfficientNetV2
  04_cnn_inference.ipynb
tabular/
  01_mlp_training.ipynb
  02_mlp_inference.ipynb
  03_blend_training.ipynb        LightGBM + MLP + ridge
  04_blend_inference.ipynb
```

## Running

The notebooks were written for Kaggle and read from `/kaggle/input`. Attach the competition data, and for an inference notebook also the output of its training notebook. The data and trained weights are not included here.

For a local environment: `pip install -r requirements.txt`, then change the input paths.
