# Dense-night check (B5)

120 synthetic stars (20 OGLE templates per class) sampled at the times of random ZTF cadence-reference stars; 76 have > 1.5 points per night (median 1.59).

Shift = |feature(all points) - feature(one point per night)| / IQR of the feature over OGLE training rows. 'old' = features.py at 6439a03 (no night weighting); 'new' = current (night-weighted). The 'one point per night' version is what the training data look like, so smaller is better.

```
                    old: median  old: median, dense stars  old: 90th pct  new: median  new: median, dense stars  new: 90th pct in model
odd_log10_p               0.382                     0.414          3.470        0.111                     0.128          0.701  no (B1)
log_bdip2_snr_base        0.201                     0.279          0.742        0.079                     0.084          0.483  no (B1)
stetson_k                 0.133                     0.200          0.518        0.020                     0.022          0.090      yes
bic_gap                   0.125                     0.220          0.938        0.019                     0.023          0.512      yes
beyond1std                0.121                     0.146          0.409        0.025                     0.025          0.092      yes
skew                      0.120                     0.186          0.521        0.011                     0.012          0.060      yes
kurtosis                  0.104                     0.149          0.774        0.013                     0.013          0.084      yes
log_bdip2_snr             0.058                     0.077          0.201        0.020                     0.023          0.126  no (B1)
sin_phi31                 0.050                     0.051          0.537        0.019                     0.025          0.155      yes
odd_amp_ratio             0.048                     0.061          0.333        0.020                     0.024          0.120      yes
r31                       0.033                     0.042          1.031        0.011                     0.014          0.302      yes
ls_power                  0.030                     0.039          0.118        0.030                     0.039          0.118      yes
r21_base                  0.028                     0.038          1.920        0.014                     0.018          0.621      yes
cos_phi21                 0.026                     0.038          0.291        0.010                     0.014          0.113      yes
cos_phi31                 0.026                     0.028          0.241        0.012                     0.015          0.162      yes
frac_faint                0.025                     0.025          0.148        0.012                     0.012          0.052      yes
frac_faint_base           0.024                     0.024          0.133        0.012                     0.012          0.048      yes
asym                      0.019                     0.027          0.171        0.008                     0.008          0.058      yes
sin_phi21                 0.018                     0.024          0.293        0.006                     0.011          0.187      yes
asym_base                 0.017                     0.026          0.127        0.007                     0.008          0.044      yes
amp_p5_95                 0.016                     0.026          0.092        0.005                     0.005          0.019      yes
resid_frac                0.016                     0.020          0.119        0.006                     0.005          0.046      yes
bdip2_rel                 0.016                     0.020          0.116        0.011                     0.014          0.072  no (B1)
cos_phi21_base            0.015                     0.018          0.152        0.006                     0.007          0.051      yes
amp_fit                   0.013                     0.019          0.049        0.004                     0.006          0.022      yes
sin_phi21_base            0.013                     0.019          0.198        0.005                     0.008          0.105      yes
r21                       0.003                     0.004          0.736        0.002                     0.002          0.192      yes
log10_period              0.000                     0.000          0.000        0.000                     0.000          0.000      yes
log10_period_base         0.000                     0.000          0.000        0.000                     0.000          0.000      yes
from_bls                  0.000                     0.000          0.000        0.000                     0.000          0.000  no (B1)
doubled                   0.000                     0.000          0.000        0.000                     0.000          0.000  no (B1)
bdip2_sep                 0.000                     0.000          0.280        0.000                     0.000          0.255  no (B1)
k_best                    0.000                     0.000          1.000        0.000                     0.000          0.250      yes
```

Median over model features: old: median 0.024, old: median, dense stars 0.026, old: 90th pct 0.266, new: median 0.011, new: median, dense stars 0.012, new: 90th pct 0.091
