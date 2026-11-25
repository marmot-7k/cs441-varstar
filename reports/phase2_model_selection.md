# Phase 2 model selection (OGLE cross-validation only)

Data: `data\processed\ogle_features.parquet` (md5 6679683d21; features v3, augmentation v5), 9549 stars, 28647 rows. 5-fold CV by star; trained on original + ZTF-like rows; selection = mean macro-F1 on held-out ZTF-like rows. Model input: 26 of 33 features (not used: from_bls, odd_log10_p, log_bdip2_snr_base, bdip2_sep, doubled, bdip2_rel, log_bdip2_snr).

**Selected: `hgb lr=0.05 leaves=31 l2=1`** -- ZTF-like macro-F1 0.947 ± 0.004 (sd over folds), balanced accuracy 0.947; OGLE macro-F1 0.976. Calibration: **temperature**.

The winner's CV score is slightly optimistic (the same folds chose it); the honest estimate is the ZTF test set.

## All configurations

```
                             ztf_macro_f1  ztf_macro_f1_sd  ztf_balanced_acc  ogle_macro_f1  ogle_balanced_acc     fit_s
hgb lr=0.05 leaves=31 l2=1         0.9472           0.0040            0.9472         0.9760             0.9760   59.6196
hgb lr=0.1 leaves=63 l2=1          0.9472           0.0047            0.9472         0.9765             0.9765   69.6619
hgb lr=0.1 leaves=31 l2=1          0.9472           0.0045            0.9472         0.9754             0.9754   54.0076
hgb lr=0.05 leaves=31 l2=0         0.9471           0.0036            0.9472         0.9760             0.9760   53.6314
hgb lr=0.05 leaves=63 l2=0         0.9469           0.0035            0.9469         0.9761             0.9761   65.9804
hgb lr=0.1 leaves=63 l2=0          0.9468           0.0041            0.9469         0.9762             0.9762   42.7506
hgb lr=0.05 leaves=63 l2=1         0.9468           0.0050            0.9469         0.9761             0.9761   81.5276
hgb lr=0.05 leaves=15 l2=1         0.9465           0.0051            0.9465         0.9755             0.9755   37.8824
hgb lr=0.1 leaves=31 l2=0          0.9464           0.0036            0.9465         0.9753             0.9754   41.6575
hgb lr=0.05 leaves=15 l2=0         0.9461           0.0049            0.9461         0.9758             0.9758   36.4885
hgb lr=0.1 leaves=15 l2=0          0.9460           0.0046            0.9460         0.9752             0.9753   35.2353
hgb lr=0.1 leaves=15 l2=1          0.9460           0.0035            0.9460         0.9759             0.9759   36.7450
rf leaf=1 max_features=sqrt        0.9457           0.0045            0.9458         0.9752             0.9752  102.1061
rf leaf=3 max_features=0.33        0.9449           0.0039            0.9450         0.9739             0.9739  143.9231
rf leaf=3 max_features=sqrt        0.9449           0.0042            0.9450         0.9752             0.9753   92.5617
rf leaf=1 max_features=0.33        0.9448           0.0039            0.9449         0.9748             0.9748  157.0528
et leaf=1                          0.9427           0.0034            0.9427         0.9735             0.9735   21.4014
mlp 128-64 alpha=0.01              0.9414           0.0029            0.9414         0.9707             0.9707   11.5294
svc-rbf C=10                       0.9407           0.0030            0.9407         0.9728             0.9728    4.2741
mlp 128-64 alpha=0.0001            0.9405           0.0028            0.9405         0.9717             0.9717   10.6409
et leaf=3                          0.9398           0.0049            0.9398         0.9720             0.9720   21.7000
svc-rbf C=1                        0.9386           0.0047            0.9386         0.9702             0.9702    4.8051
logreg C=10                        0.9209           0.0046            0.9209         0.9598             0.9598    2.4944
logreg C=1                         0.9191           0.0053            0.9191         0.9586             0.9585    1.5508
logreg C=0.1                       0.9117           0.0059            0.9116         0.9547             0.9547    0.9293
knn k=15                           0.9103           0.0067            0.9098         0.9526             0.9523    0.2195
```

## Ablations of the selected configuration (same folds)

```
                                                    ztf_macro_f1  ztf_macro_f1_sd  ogle_macro_f1
selected (26 model features, OGLE + ZTF-like rows)        0.9472           0.0040         0.9760
A: train on OGLE rows only                                0.9344           0.0064         0.9768
B: all 33 features (incl. 7 least-stable)                 0.9473           0.0032         0.9764
```

## Per class (out-of-fold, uncalibrated)

```
       ZTF-like recall  OGLE recall  ZTF-like F1
RRab             0.980        0.989        0.982
RRc              0.959        0.971        0.953
DCEP             0.976        0.992        0.977
DSCT             0.951        0.988        0.940
EB_NC            0.909        0.959        0.921
EB_C             0.908        0.958        0.910
```

## Permutation importance on held-out ZTF-like rows (top 12)

```
                     mean      sd
log10_period_base  0.3355  0.0227
skew               0.0310  0.0031
log10_period       0.0147  0.0047
r21                0.0125  0.0029
ls_power           0.0122  0.0031
amp_fit            0.0068  0.0028
sin_phi21_base     0.0059  0.0032
r21_base           0.0051  0.0008
amp_p5_95          0.0034  0.0016
bic_gap            0.0030  0.0017
asym_base          0.0027  0.0010
cos_phi21_base     0.0026  0.0014
```

## Calibration (held-out ZTF-like rows of the outer folds)

Calibrators fitted inside each outer training set on 5 inner folds split by star, using the inner held-out ZTF-like rows. Chosen by log-loss.

```
             log_loss     ece   brier  macro_f1  mean_confidence  accuracy
none           0.2078  0.0323  0.0861    0.9472           0.9794    0.9471
temperature    0.1551  0.0048  0.0779    0.9474           0.9500    0.9473
sigmoid        0.1674  0.0154  0.0801    0.9473           0.9331    0.9472
isotonic       0.1717  0.0132  0.0805    0.9472           0.9356    0.9471
```

Figures: `reports/figures/phase2_model_comparison.png`, `phase2_confusion_ztf_like.png`, `phase2_permutation_importance.png`, `phase2_calibration.png`.
Model: `models/classifier.joblib` + `models/classifier.json` (git 6439a03-dirty; NOT frozen: uncommitted changes).
