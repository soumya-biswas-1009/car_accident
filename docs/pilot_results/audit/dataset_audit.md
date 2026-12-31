# Dataset audit

Generated from the processed files; parts used: [0, 1, 17]. CODE-15% labels are self-reported. The sampling rate (400 Hz) and lead order are taken from the dataset documentation; the files do not store them. SaMi-Trop publishes no patient id, so each exam is treated as one patient.

## Statistics
```
                                          0          1
source                               code15   samitrop
published_recordings                 345779       1631
published_patients                 233770.0        NaN
recordings_read                       45157       1631
recordings_usable                     44610       1610
patients                              41455       1610
positives                               914       1610
prevalence                         0.020489        1.0
duplicate_exam_ids                        0          0
patients_with_conflicting_labels         90          0
missing_age                               0          0
age_mean                          53.426609  59.461491
male_frac                          0.403295    0.32795
clipped_records                           5          0
nonfinite_records                         0          0
```

## Exclusions
```
 dataset               reason   n
  code15     duplicate_signal 104
  code15                empty  97
  code15            flat_lead 162
  code15 no_label_or_metadata 625
  code15            too_short 184
samitrop            flat_lead   2
samitrop            too_short  19
```

## Splits
```
  source       split  recordings  patients  positives
  code15        test        8903      8278        175
  code15       train       31193     28982        653
  code15         val        4514      4195         86
samitrop sami_assist         786       786        786
samitrop   sami_eval         824       824        824
```
