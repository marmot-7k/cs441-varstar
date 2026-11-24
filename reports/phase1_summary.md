# Phase 1 feature report (OGLE only)

Stars: 9549, rows: 28643 (versions: ogle, ztf1, ztf2)

## Period recovery (within 1% of catalog)

```
       OGLE original  ZTF-like
label                         
RRab           0.979     0.948
RRc            0.928     0.868
DCEP           0.962     0.928
DSCT           0.933     0.739
EB_NC          0.872     0.513
EB_C           0.936     0.829
```

Mean per class: original 0.935, ZTF-like 0.804

## Feature stability (Spearman rho original vs ZTF-like, median over classes)

```
                      rho
from_bls            0.191
odd_log10_p         0.302
log_bdip2_snr_base  0.304
bdip2_sep           0.304
doubled             0.326
bdip2_rel           0.353
log_bdip2_snr       0.389
r31                 0.455
bic_gap             0.462
cos_phi21           0.493
cos_phi31           0.504
sin_phi21           0.507
sin_phi31           0.507
sin_phi21_base      0.518
odd_amp_ratio       0.532
cos_phi21_base      0.554
r21                 0.557
beyond1std          0.580
asym                0.613
asym_base           0.621
ls_power            0.636
k_best              0.647
stetson_k           0.654
resid_frac          0.667
kurtosis            0.669
frac_faint          0.715
r21_base            0.724
skew                0.748
frac_faint_base     0.752
log10_period        0.845
log10_period_base   0.907
amp_p5_95           0.938
amp_fit             0.966
```

## Sanity baseline (HistGradientBoosting, 5-fold CV by star; not model selection)

- OGLE original: macro-F1 0.976, balanced accuracy 0.976
- ZTF-like: macro-F1 0.943, balanced accuracy 0.943
