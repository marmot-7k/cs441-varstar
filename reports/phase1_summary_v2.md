# Phase 1 feature report (OGLE only)

Stars: 9549, rows: 28035 (versions: ogle, ztf1, ztf2)

## Period recovery (within 1% of catalog)

```
       OGLE original  ZTF-like
label                         
RRab           0.979     0.939
RRc            0.928     0.867
DCEP           0.962     0.924
DSCT           0.933     0.744
EB_NC          0.872     0.512
EB_C           0.936     0.824
```

Mean per class: original 0.935, ZTF-like 0.802

## Feature stability (Spearman rho original vs ZTF-like, median over classes)

```
                      rho
odd_log10_p         0.289
bdip2_sep           0.291
log_bdip2_snr_base  0.304
doubled             0.311
bdip2_rel           0.335
from_bls            0.340
log_bdip2_snr       0.378
r31                 0.431
bic_gap             0.458
sin_phi21           0.483
cos_phi21           0.484
sin_phi21_base      0.494
sin_phi31           0.494
cos_phi31           0.497
odd_amp_ratio       0.530
cos_phi21_base      0.542
r21                 0.544
beyond1std          0.585
asym                0.607
asym_base           0.617
k_best              0.641
stetson_k           0.642
ls_power            0.653
kurtosis            0.671
resid_frac          0.677
r21_base            0.711
frac_faint          0.716
skew                0.746
frac_faint_base     0.749
log10_period        0.837
log10_period_base   0.894
amp_p5_95           0.940
amp_fit             0.963
```

## Sanity baseline (HistGradientBoosting, 5-fold CV by star; not model selection)

- OGLE original: macro-F1 0.976, balanced accuracy 0.976
- ZTF-like: macro-F1 0.941, balanced accuracy 0.941
