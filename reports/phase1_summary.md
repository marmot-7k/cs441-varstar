# Phase 1 feature report (OGLE only)

Stars: 9549, rows: 28647 (versions: ogle, ztf1, ztf2)

## Period recovery (within 1% of catalog)

```
       OGLE original  ZTF-like
label                         
RRab           0.979     0.957
RRc            0.928     0.878
DCEP           0.962     0.936
DSCT           0.933     0.785
EB_NC          0.872     0.517
EB_C           0.936     0.845
```

Mean per class: original 0.935, ZTF-like 0.820

## Feature stability (Spearman rho original vs ZTF-like, median over classes)

```
                      rho
from_bls            0.249
bdip2_sep           0.367
odd_log10_p         0.392
doubled             0.400
bdip2_rel           0.442
log_bdip2_snr_base  0.454
log_bdip2_snr       0.490
r31                 0.500
bic_gap             0.518
cos_phi21           0.552
cos_phi31           0.560
sin_phi21           0.568
odd_amp_ratio       0.571
sin_phi31           0.584
sin_phi21_base      0.586
cos_phi21_base      0.613
beyond1std          0.624
r21                 0.624
ls_power            0.659
asym                0.670
asym_base           0.674
stetson_k           0.675
k_best              0.690
resid_frac          0.701
kurtosis            0.705
r21_base            0.749
frac_faint          0.753
frac_faint_base     0.786
skew                0.826
log10_period        0.876
log10_period_base   0.924
amp_p5_95           0.946
amp_fit             0.971
```

## Sanity baseline (HistGradientBoosting, 5-fold CV by star; not model selection)

- OGLE original: macro-F1 0.976, balanced accuracy 0.976
- ZTF-like: macro-F1 0.946, balanced accuracy 0.946
