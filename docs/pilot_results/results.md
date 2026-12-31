# Results

CODE-15% labels are self-reported, so section 1 measures agreement with weak labels, not diagnostic accuracy. Intervals: 95% patient-level bootstrap.

## 1. CODE-15% test, ordered by validation PR-AUC
```
                       model  val_pr_auc  pr_auc  pr_auc_lo  pr_auc_hi  roc_auc  roc_auc_lo  roc_auc_hi  tpr_at_capacity  tpr_at_capacity_lo  tpr_at_capacity_hi  brier
    dl_main_reliability_sami      0.2073  0.0771     0.0555     0.1112   0.7202      0.6794      0.7651           0.2800              0.2067              0.3547 0.0189
dl_main_reliability_shuffled      0.2025  0.0835     0.0584     0.1218   0.7400      0.7008      0.7822           0.2629              0.1965              0.3371 0.0187
                 dl_main_bce      0.1998  0.0962     0.0676     0.1365   0.7460      0.7063      0.7863           0.2914              0.2235              0.3632 0.0186
                  dl_cnn_bce      0.1905  0.0956     0.0654     0.1407   0.7336      0.6905      0.7728           0.2800              0.2143              0.3524 0.0186
            dl_main_bce+demo      0.1899  0.0827     0.0593     0.1203   0.7424      0.7016      0.7808           0.3029              0.2303              0.3675 0.0188
           dl_main_bootstrap      0.1885  0.0907     0.0634     0.1316   0.7456      0.7042      0.7807           0.2971              0.2262              0.3713 0.0187
         dl_main_reliability      0.1848  0.0778     0.0569     0.1085   0.7413      0.7024      0.7829           0.2914              0.2151              0.3631 0.0190
               dl_resnet_bce      0.1848  0.1001     0.0690     0.1423   0.7510      0.7114      0.7899           0.3200              0.2470              0.3910 0.0186
        dl_main_patient_soft      0.1843  0.0836     0.0607     0.1196   0.7494      0.7107      0.7886           0.2686              0.2011              0.3426 0.0187
           dl_main_bce_noaug      0.1811  0.0904     0.0607     0.1399   0.7409      0.6997      0.7807           0.2629              0.1954              0.3333 0.0186
            dl_inception_bce      0.1765  0.0989     0.0704     0.1417   0.7549      0.7143      0.7927           0.3086              0.2308              0.3757 0.0186
         dl_main_bce_minimal      0.1657  0.0966     0.0667     0.1432   0.7735      0.7380      0.8088           0.2914              0.2228              0.3642 0.0186
               dl_main_focal      0.1491  0.0822     0.0549     0.1242   0.7159      0.6730      0.7592           0.2857              0.2150              0.3523 0.0188
                 dl_main_gce      0.1445  0.0640     0.0461     0.0913   0.6875      0.6429      0.7294           0.2743              0.2030              0.3377 0.0190
                 ml_lightgbm      0.1429  0.0944     0.0625     0.1367   0.7312      0.6902      0.7704           0.2571              0.1871              0.3237 0.0188
            ml_lightgbm+demo      0.1329  0.1087     0.0715     0.1596   0.7481      0.7115      0.7852           0.2629              0.1964              0.3317 0.0186
                  ml_xgboost      0.1254  0.0863     0.0569     0.1318   0.7174      0.6735      0.7597           0.2571              0.1896              0.3253 0.0187
            ml_random_forest      0.1205  0.0683     0.0499     0.0985   0.7122      0.6672      0.7537           0.2629              0.1980              0.3333 0.0190
      ml_lightgbm_only_morph      0.1197  0.0822     0.0581     0.1245   0.7456      0.7068      0.7863           0.2411              0.1756              0.3093 0.0187
              ml_extra_trees      0.1168  0.0749     0.0523     0.1130   0.7073      0.6632      0.7489           0.2571              0.1867              0.3253 0.0188
       ml_lightgbm_only_freq      0.1017  0.0552     0.0392     0.0862   0.6865      0.6448      0.7297           0.1943              0.1350              0.2582 0.0190
                   ml_logreg      0.0957  0.0631     0.0457     0.0940   0.6941      0.6510      0.7364           0.2343              0.1675              0.3000 0.0190
       ml_lightgbm_only_time      0.0956  0.0687     0.0484     0.1023   0.6925      0.6460      0.7347           0.2400              0.1778              0.3093 0.0189
               ml_linear_svm      0.0815  0.0634     0.0459     0.0955   0.6928      0.6485      0.7350           0.2457              0.1854              0.3187 0.0190
       ml_lightgbm_only_wave      0.0731  0.0436     0.0335     0.0623   0.6514      0.6067      0.6963           0.1886              0.1329              0.2451 0.0191
                    ml_dummy      0.0191  0.0197        NaN        NaN   0.5000         NaN         NaN           0.0500                 NaN                 NaN 0.0193
```

## 2. Operating points of `dl_main_reliability_sami` (thresholds from validation)
```
                   model operating_point  threshold  tp  fp  fn   tn  accuracy  precision  sensitivity  specificity     f1  macro_f1  balanced_accuracy    mcc
dl_main_reliability_sami         top5pct     0.0601  48 362 127 8366    0.9451     0.1171       0.2743       0.9585 0.1641    0.5679             0.6164 0.1542
dl_main_reliability_sami          spec90     0.0327  65 808 110 7920    0.8969     0.0745       0.3714       0.9074 0.1240    0.5346             0.6394 0.1302
dl_main_reliability_sami          spec95     0.0543  51 414 124 8314    0.9396     0.1097       0.2914       0.9526 0.1594    0.5640             0.6220 0.1522
dl_main_reliability_sami           maxF1     0.1297  31 160 144 8568    0.9659     0.1623       0.1771       0.9817 0.1694    0.5760             0.5794 0.1522
```

## 3. SaMi-Trop: share of confirmed positives captured
Positive-only cohort, so no specificity or AUC. `dl_main_reliability_sami` saw the other half of SaMi-Trop in training.
```
                       model        cohort operating_point   n  captured  capture_rate     lo     hi  median_risk  code_test_flagged
                  dl_cnn_bce held-out half         top5pct 824       270        0.3277 0.2965 0.3605       0.0281             0.0496
                  dl_cnn_bce held-out half          spec95 824       285        0.3459 0.3142 0.3790       0.0281             0.0562
            dl_inception_bce held-out half         top5pct 824       247        0.2998 0.2695 0.3319       0.0254             0.0494
            dl_inception_bce held-out half          spec95 824       257        0.3119 0.2812 0.3443       0.0254             0.0554
            dl_main_bce+demo held-out half         top5pct 824       272        0.3301 0.2988 0.3629       0.0302             0.0470
            dl_main_bce+demo held-out half          spec95 824       279        0.3386 0.3071 0.3716       0.0302             0.0517
                 dl_main_bce held-out half         top5pct 824       287        0.3483 0.3165 0.3815       0.0271             0.0491
                 dl_main_bce held-out half          spec95 824       294        0.3568 0.3248 0.3901       0.0271             0.0562
         dl_main_bce_minimal held-out half         top5pct 824       155        0.1881 0.1629 0.2162       0.0133             0.0493
         dl_main_bce_minimal held-out half          spec95 824       163        0.1978 0.1720 0.2264       0.0133             0.0551
           dl_main_bce_noaug held-out half         top5pct 824       244        0.2961 0.2659 0.3282       0.0274             0.0532
           dl_main_bce_noaug held-out half          spec95 824       253        0.3070 0.2765 0.3394       0.0274             0.0585
           dl_main_bootstrap held-out half         top5pct 824       270        0.3277 0.2965 0.3605       0.0300             0.0499
           dl_main_bootstrap held-out half          spec95 824       282        0.3422 0.3106 0.3753       0.0300             0.0550
               dl_main_focal held-out half         top5pct 824       249        0.3022 0.2718 0.3344       0.0288             0.0475
               dl_main_focal held-out half          spec95 824       267        0.3240 0.2930 0.3567       0.0288             0.0547
                 dl_main_gce held-out half         top5pct 824       304        0.3689 0.3367 0.4024       0.0254             0.0500
                 dl_main_gce held-out half          spec95 824       315        0.3823 0.3497 0.4159       0.0254             0.0540
        dl_main_patient_soft held-out half         top5pct 824       266        0.3228 0.2918 0.3555       0.0292             0.0496
        dl_main_patient_soft held-out half          spec95 824       284        0.3447 0.3130 0.3778       0.0292             0.0545
         dl_main_reliability held-out half         top5pct 824       322        0.3908 0.3580 0.4245       0.0287             0.0484
         dl_main_reliability held-out half          spec95 824       331        0.4017 0.3688 0.4356       0.0287             0.0537
    dl_main_reliability_sami held-out half         top5pct 824       344        0.4175 0.3843 0.4515       0.0388             0.0461
    dl_main_reliability_sami held-out half          spec95 824       352        0.4272 0.3938 0.4612       0.0388             0.0522
dl_main_reliability_shuffled held-out half         top5pct 824       285        0.3459 0.3142 0.3790       0.0292             0.0461
dl_main_reliability_shuffled held-out half          spec95 824       299        0.3629 0.3307 0.3963       0.0292             0.0509
               dl_resnet_bce held-out half         top5pct 824       214        0.2597 0.2309 0.2907       0.0182             0.0452
               dl_resnet_bce held-out half          spec95 824       231        0.2803 0.2507 0.3120       0.0182             0.0525
              ml_extra_trees held-out half         top5pct 824       319        0.3871 0.3545 0.4208       0.0344             0.0502
              ml_extra_trees held-out half          spec95 824       329        0.3993 0.3664 0.4331       0.0344             0.0572
            ml_lightgbm+demo held-out half         top5pct 824       335        0.4066 0.3735 0.4404       0.0400             0.0487
            ml_lightgbm+demo held-out half          spec95 824       350        0.4248 0.3914 0.4588       0.0400             0.0541
                 ml_lightgbm held-out half         top5pct 824       321        0.3896 0.3569 0.4233       0.0377             0.0529
                 ml_lightgbm held-out half          spec95 824       337        0.4090 0.3759 0.4429       0.0377             0.0610
       ml_lightgbm_only_freq held-out half         top5pct 824       217        0.2633 0.2344 0.2945       0.0247             0.0447
       ml_lightgbm_only_freq held-out half          spec95 824       226        0.2743 0.2449 0.3057       0.0247             0.0487
      ml_lightgbm_only_morph held-out half         top5pct 824       319        0.3871 0.3545 0.4208       0.0350             0.0575
      ml_lightgbm_only_morph held-out half          spec95 824       322        0.3908 0.3580 0.4245       0.0350             0.0590
       ml_lightgbm_only_time held-out half         top5pct 824       280        0.3398 0.3083 0.3728       0.0304             0.0454
       ml_lightgbm_only_time held-out half          spec95 824       289        0.3507 0.3189 0.3839       0.0304             0.0508
       ml_lightgbm_only_wave held-out half         top5pct 824       208        0.2524 0.2240 0.2832       0.0237             0.0470
       ml_lightgbm_only_wave held-out half          spec95 824       215        0.2609 0.2321 0.2920       0.0237             0.0513
               ml_linear_svm held-out half         top5pct 824       220        0.2670 0.2379 0.2982       0.0242             0.0431
               ml_linear_svm held-out half          spec95 824       236        0.2864 0.2566 0.3182       0.0242             0.0478
                   ml_logreg held-out half         top5pct 824       255        0.3095 0.2788 0.3419       0.0269             0.0441
                   ml_logreg held-out half          spec95 824       270        0.3277 0.2965 0.3605       0.0269             0.0473
            ml_random_forest held-out half         top5pct 824       338        0.4102 0.3771 0.4441       0.0370             0.0508
            ml_random_forest held-out half          spec95 824       353        0.4284 0.3950 0.4624       0.0370             0.0576
                  ml_xgboost held-out half         top5pct 824       323        0.3920 0.3592 0.4258       0.0333             0.0494
                  ml_xgboost held-out half          spec95 824       337        0.4090 0.3759 0.4429       0.0333             0.0548
```

## 4. Paired comparisons (Holm-adjusted)
```
                       a                            b          metric  difference      lo      hi      p  p_holm
     dl_main_reliability                  dl_main_bce          pr_auc     -0.0185 -0.0330 -0.0062 0.0020  0.0240
     dl_main_reliability                  dl_main_bce tpr_at_capacity      0.0000 -0.0387  0.0196 0.9790  1.0000
     dl_main_reliability dl_main_reliability_shuffled          pr_auc     -0.0057 -0.0191  0.0025 0.1858  1.0000
     dl_main_reliability dl_main_reliability_shuffled tpr_at_capacity      0.0286 -0.0114  0.0628 0.2318  1.0000
dl_main_reliability_sami          dl_main_reliability          pr_auc     -0.0007 -0.0071  0.0081 0.8631  1.0000
dl_main_reliability_sami          dl_main_reliability tpr_at_capacity     -0.0114 -0.0333  0.0120 0.5994  1.0000
    dl_main_patient_soft                  dl_main_bce          pr_auc     -0.0126 -0.0281  0.0002 0.0559  0.6154
    dl_main_patient_soft                  dl_main_bce tpr_at_capacity     -0.0229 -0.0585  0.0000 0.0799  0.7992
             dl_main_bce                  ml_lightgbm          pr_auc      0.0018 -0.0285  0.0342 0.9111  1.0000
             dl_main_bce                  ml_lightgbm tpr_at_capacity      0.0343 -0.0112  0.1011 0.1479  1.0000
        ml_lightgbm+demo                  ml_lightgbm          pr_auc      0.0142 -0.0041  0.0359 0.1279  1.0000
        ml_lightgbm+demo                  ml_lightgbm tpr_at_capacity      0.0057 -0.0296  0.0489 0.7832  1.0000
```

**Proposed method:** NOT supported: at least one comparison fails (95% interval above 0 and Holm-adjusted p < 0.05). Report this as a negative result, or revise the research question.

## 5. Source confounding
High AUC in the first question means the datasets are recognisable, so a SaMi-Trop gain after SaMi-assisted training may reflect the source, not the disease.
```
                           question                   inputs    n  cv_roc_auc
source: SaMi-Trop vs CODE positives    acquisition signature 2263      0.7977
source: SaMi-Trop vs CODE positives         60 Hz power only 2263      0.6271
source: SaMi-Trop vs CODE positives band-passed ECG features 2263      0.6384
              label within CODE-15%    acquisition signature 7183      0.7251
              label within CODE-15%         60 Hz power only 7183      0.6417
              label within CODE-15% band-passed ECG features 7183      0.7543
```

## 6. Subgroups of `dl_main_reliability_sami` (metrics need at least 20 positives)
```
 subgroup    n  positives  roc_auc  pr_auc  tpr_at_capacity  brier
   female 5352        125   0.7321  0.1119           0.3280 0.0217
     male 3551         50   0.6963  0.0401           0.1800 0.0146
  age <40 2481         12      NaN     NaN              NaN    NaN
age 40-59 2614         66   0.7181  0.2006           0.3788 0.0225
  age 60+ 3808         97   0.6660  0.0536           0.1649 0.0256
```

## 7. Robustness
All test positives plus sampled negatives, so compare rows here only with each other.
```
        model                 condition  roc_auc  pr_auc  tpr_at_capacity
dl_cnn_bce_s0                     clean   0.7336  0.0956           0.2800
dl_cnn_bce_s0 baseline wander 0.3 Hz x1   0.7437  0.1038           0.3086
dl_cnn_bce_s0      powerline 60 Hz x0.5   0.7336  0.0956           0.2800
dl_cnn_bce_s0          white noise x0.3   0.6887  0.0993           0.2914
dl_cnn_bce_s0        limb leads missing   0.7097  0.0796           0.2686
dl_cnn_bce_s0       chest leads missing   0.6609  0.0609           0.1600
dl_cnn_bce_s0                 I missing   0.7276  0.0847           0.2800
dl_cnn_bce_s0                II missing   0.7299  0.0905           0.2857
dl_cnn_bce_s0               III missing   0.7354  0.0938           0.2914
dl_cnn_bce_s0               AVR missing   0.7390  0.0935           0.2743
dl_cnn_bce_s0               AVL missing   0.7282  0.0932           0.2914
dl_cnn_bce_s0               AVF missing   0.7298  0.0920           0.2857
dl_cnn_bce_s0                V1 missing   0.7289  0.0946           0.2457
dl_cnn_bce_s0                V2 missing   0.7354  0.0840           0.2857
dl_cnn_bce_s0                V3 missing   0.7307  0.0832           0.2686
dl_cnn_bce_s0                V4 missing   0.7263  0.0865           0.3086
dl_cnn_bce_s0                V5 missing   0.7363  0.0905           0.2743
dl_cnn_bce_s0                V6 missing   0.7332  0.1004           0.3086
```

Integrated Gradients: {'model': 'dl_cnn_bce_s0', 'median_completeness_error': 0.013019569218158722, 'n': 64}. Attributions describe the model, not biological causes.
