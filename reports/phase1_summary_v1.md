# Phase 1 feature report (OGLE only)

Stars: 9549, rows: 27807 (versions: ogle, ztf1, ztf2)

## Period recovery (within 1% of catalog)

```
       OGLE original  ZTF-like
label                         
RRab           0.977     0.937
RRc            0.927     0.868
DCEP           0.962     0.918
DSCT           0.933     0.745
EB_NC          0.872     0.489
EB_C           0.935     0.817
```

Mean per class: original 0.934, ZTF-like 0.796

## Feature stability (Spearman rho original vs ZTF-like, median over classes)

```
                      rho
odd_log10_p         0.290
doubled             0.292
bdip2_sep           0.293
log_bdip2_snr_base  0.302
from_bls            0.333
bdip2_rel           0.336
log_bdip2_snr       0.369
r31                 0.440
bic_gap             0.453
sin_phi21           0.480
cos_phi21           0.484
sin_phi21_base      0.490
cos_phi31           0.494
sin_phi31           0.498
odd_amp_ratio       0.524
r21                 0.543
cos_phi21_base      0.543
beyond1std          0.590
asym                0.605
asym_base           0.617
k_best              0.638
stetson_k           0.644
ls_power            0.655
kurtosis            0.671
resid_frac          0.681
r21_base            0.706
frac_faint          0.711
frac_faint_base     0.744
skew                0.745
log10_period        0.841
log10_period_base   0.882
amp_p5_95           0.939
amp_fit             0.960
```

## Sanity baseline (HistGradientBoosting, 5-fold CV by star; not model selection)

- OGLE original: macro-F1 0.975, balanced accuracy 0.975
- ZTF-like: macro-F1 0.939, balanced accuracy 0.939
