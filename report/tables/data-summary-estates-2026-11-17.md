# Data summary of the redesigned estates, 2026-11-17

Written by `python -m terra_downscale.study.eda`. Rows are train and validation only. The tables read 231,667 rows from 33 exports. Inputs are counted once per case and outcomes once per row.

## Rows per estate and split

Which rows does every later table use, and how many cases, families and exports stand behind them?

| estate | split | rows | cases | families | exports |
| --- | --- | --- | --- | --- | --- |
| tier-a | train | 35994 | 11998 | 11998 | 1 |
| tier-a | validation | 11778 | 3926 | 3926 | 1 |
| mrms | train | 92191 | 33524 | 76 | 16 |
| mrms | validation | 23320 | 8480 | 25 | 13 |
| imerg | train | 53296 | 19986 | 85 | 16 |
| imerg | validation | 15088 | 5658 | 22 | 13 |

## Geometry mix and methods per case

Which transformations does each estate hold, and how many candidate methods does a case have?

| estate | geometry | methods_per_case | cases | rows |
| --- | --- | --- | --- | --- |
| tier-a | downscale-r1.5 | 3 | 3961 | 11883 |
| tier-a | downscale-r2 | 3 | 4059 | 12177 |
| tier-a | downscale-r3 | 3 | 3930 | 11790 |
| tier-a | downscale-r4 | 3 | 3974 | 11922 |
| mrms | reconstruction-f2 | 3 | 10501 | 31503 |
| mrms | reconstruction-f4 | 3 | 10501 | 31503 |
| mrms | shifted | 2 | 10501 | 21002 |
| mrms | unnested | 3 | 10501 | 31503 |
| imerg | reconstruction-f2 | 3 | 8548 | 25644 |
| imerg | shifted | 2 | 8548 | 17096 |
| imerg | unnested | 3 | 8548 | 25644 |

## The seven cleaning checks

What did each check of notebook 01 find on the estates, as a count?

| check | tier-a | mrms | imerg |
| --- | --- | --- | --- |
| 1 missing or infinite cells in inputs and outcomes, per row | 0 | 0 | 0 |
| 2 duplicate (config_id, method) rows | 0 | 0 | 0 |
| 3 constant numeric inputs | mask_fraction | dst_dy_km, extent_ns_km, mask_fraction | dst_dy_km, extent_ns_km, mask_fraction |
| 4 range rule violations, cases summed over rules | 0 | 308 | 5463 |
| 5 all-dry cases | 0 | 308 | 5463 |
| 6 high RMSE outliers by the 1.5 IQR rule within method | 563 | 10440 | 8117 |
| 6 rows with variance_ratio above 1e6 | 0 | 8 | 840 |
| 7 handled upstream, cases with two methods | 0 | 10501 | 8548 |

## Range rules for the 13 numeric inputs

Does every input sit in its physical range, and where does each rule come from?

| rule | source | tier-a | mrms | imerg |
| --- | --- | --- | --- | --- |
| src_dy_km in (0, inf] | frame._inputs, positive degrees times KM_PER_DEG, east-west also times a cosine | 0 | 0 | 0 |
| src_dx_km in (0, inf] | frame._inputs, positive degrees times KM_PER_DEG, east-west also times a cosine | 0 | 0 | 0 |
| dst_dy_km in (0, inf] | frame._inputs, positive degrees times KM_PER_DEG, east-west also times a cosine | 0 | 0 | 0 |
| dst_dx_km in (0, inf] | frame._inputs, positive degrees times KM_PER_DEG, east-west also times a cosine | 0 | 0 | 0 |
| extent_ns_km in (0, inf] | frame._inputs, positive degrees times KM_PER_DEG, east-west also times a cosine | 0 | 0 | 0 |
| extent_ew_km in (0, inf] | frame._inputs, positive degrees times KM_PER_DEG, east-west also times a cosine | 0 | 0 | 0 |
| resolution_ratio in (0, inf] | estates writer, source cell size over target cell size | 0 | 0 | 0 |
| mask_fraction in [0, 1] | compute_field_features, share of invalid source cells | 0 | 0 | 0 |
| gradient_p50 in [0, inf] | compute_field_features, percentile of a gradient magnitude | 0 | 0 | 0 |
| gradient_p95 in [0, inf] | compute_field_features, percentile of a gradient magnitude | 0 | 0 | 0 |
| variogram_range_km in (0, inf] | correlation_range_km, one cell or more, 0 on a flat field | 0 | 308 | 5463 |
| zero_fraction in [0, 1] | compute_field_features, share of valid cells equal to 0 | 0 | 0 | 0 |
| value_discreteness in [0, 1] | compute_field_features, 1 less the share of distinct values | 0 | 0 | 0 |

## Input distributions

What values does each numeric input take in each estate (five quantiles, one row per case)?

| estate | input | min | q25 | median | q75 | max |
| --- | --- | --- | --- | --- | --- | --- |
| tier-a | src_dy_km | 1.112 | 2.523 | 5.63 | 12.54 | 27.79 |
| tier-a | src_dx_km | 0.7261 | 1.978 | 4.429 | 9.828 | 25.01 |
| tier-a | dst_dy_km | 0.278 | 1.016 | 2.301 | 5.122 | 18.45 |
| tier-a | dst_dx_km | 0.1847 | 0.7958 | 1.817 | 4.014 | 16.39 |
| tier-a | extent_ns_km | 8.912 | 41.93 | 96.92 | 211.8 | 889.3 |
| tier-a | extent_ew_km | 6.01 | 33.01 | 75.85 | 167.2 | 800.2 |
| tier-a | resolution_ratio | 1.5 | 2 | 2 | 3 | 4 |
| tier-a | mask_fraction | 0 | 0 | 0 | 0 | 0 |
| tier-a | gradient_p50 | 0 | 0.2608 | 0.3882 | 0.5531 | 1.708 |
| tier-a | gradient_p95 | 0.3118 | 1.561 | 1.732 | 2.087 | 3.577 |
| tier-a | variogram_range_km | 0.813 | 6.933 | 15.82 | 35.14 | 223.2 |
| tier-a | zero_fraction | 0 | 0.0625 | 0.2344 | 0.4375 | 0.6836 |
| tier-a | value_discreteness | 0 | 0.06055 | 0.2325 | 0.4306 | 0.6826 |
| mrms | src_dy_km | 1.112 | 1.39 | 1.853 | 2.78 | 4.448 |
| mrms | src_dx_km | 0.7612 | 1.005 | 1.413 | 2.227 | 3.909 |
| mrms | dst_dy_km | 1.112 | 1.112 | 1.112 | 1.112 | 1.112 |
| mrms | dst_dx_km | 0.7612 | 0.8354 | 0.8654 | 0.9142 | 0.9772 |
| mrms | extent_ns_km | 111.2 | 111.2 | 111.2 | 111.2 | 111.2 |
| mrms | extent_ew_km | 76.12 | 83.54 | 86.54 | 91.42 | 97.72 |
| mrms | resolution_ratio | 1 | 1.25 | 1.667 | 2.5 | 4 |
| mrms | mask_fraction | 0 | 0 | 0 | 0 | 0 |
| mrms | gradient_p50 | 0 | 0 | 0.1 | 0.2013 | 4.985 |
| mrms | gradient_p95 | 0 | 0.2828 | 0.5267 | 1.204 | 24.07 |
| mrms | variogram_range_km | 0 | 11.44 | 15.22 | 21.94 | 48.86 |
| mrms | zero_fraction | 0 | 0.09089 | 0.3152 | 0.5616 | 1 |
| mrms | value_discreteness | 0 | 0.2853 | 0.5636 | 0.9721 | 0.9999 |
| imerg | src_dy_km | 11.12 | 11.12 | 18.53 | 22.24 | 22.24 |
| imerg | src_dx_km | 7.612 | 9.142 | 14.48 | 16.83 | 19.54 |
| imerg | dst_dy_km | 11.12 | 11.12 | 11.12 | 11.12 | 11.12 |
| imerg | dst_dx_km | 7.612 | 8.417 | 8.69 | 9.142 | 9.772 |
| imerg | extent_ns_km | 111.2 | 111.2 | 111.2 | 111.2 | 111.2 |
| imerg | extent_ew_km | 76.12 | 84.17 | 86.9 | 91.42 | 97.72 |
| imerg | resolution_ratio | 1 | 1 | 1.667 | 2 | 2 |
| imerg | mask_fraction | 0 | 0 | 0 | 0 | 0 |
| imerg | gradient_p50 | 0 | 0 | 0.03625 | 0.6726 | 27.75 |
| imerg | gradient_p95 | 0 | 0.006233 | 0.4219 | 2.212 | 47.32 |
| imerg | variogram_range_km | 0 | 8.69 | 17.31 | 29.33 | 48.86 |
| imerg | zero_fraction | 0 | 0 | 0.5278 | 0.96 | 1 |
| imerg | value_discreteness | 0 | 0.01 | 0.5556 | 0.95 | 0.99 |

## RMSE per method and geometry

How large is the error each method adds, by geometry, and how many rows are high outliers (above the 1.5 IQR fence of their method over all geometries)?

| estate | geometry | method | rows | median | q75 | max | high_outliers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tier-a | downscale-r1.5 | bilinear | 3961 | 0.2593 | 0.3308 | 0.6706 | 5 |
| tier-a | downscale-r1.5 | conservative | 3961 | 0.2755 | 0.3488 | 0.6968 | 0 |
| tier-a | downscale-r1.5 | nearest | 3961 | 0.3969 | 0.4952 | 0.9442 | 22 |
| tier-a | downscale-r2 | bilinear | 4059 | 0.2979 | 0.3739 | 0.694 | 10 |
| tier-a | downscale-r2 | conservative | 4059 | 0.3623 | 0.4596 | 0.9617 | 16 |
| tier-a | downscale-r2 | nearest | 4059 | 0.3623 | 0.4596 | 0.9617 | 14 |
| tier-a | downscale-r3 | bilinear | 3930 | 0.3363 | 0.4128 | 0.6913 | 35 |
| tier-a | downscale-r3 | conservative | 3930 | 0.4273 | 0.5337 | 0.9231 | 61 |
| tier-a | downscale-r3 | nearest | 3930 | 0.4273 | 0.5337 | 0.9231 | 44 |
| tier-a | downscale-r4 | bilinear | 3974 | 0.3591 | 0.4468 | 0.733 | 148 |
| tier-a | downscale-r4 | conservative | 3974 | 0.4541 | 0.5642 | 0.9575 | 121 |
| tier-a | downscale-r4 | nearest | 3974 | 0.4541 | 0.5642 | 0.9575 | 87 |
| mrms | reconstruction-f2 | bilinear | 10501 | 0.0895 | 0.1888 | 1.057 | 893 |
| mrms | reconstruction-f2 | conservative | 10501 | 0.1107 | 0.238 | 1.806 | 789 |
| mrms | reconstruction-f2 | nearest | 10501 | 0.1107 | 0.238 | 1.806 | 688 |
| mrms | reconstruction-f4 | bilinear | 10501 | 0.1641 | 0.3648 | 2.484 | 2501 |
| mrms | reconstruction-f4 | conservative | 10501 | 0.1972 | 0.4345 | 3.822 | 2174 |
| mrms | reconstruction-f4 | nearest | 10501 | 0.1972 | 0.4345 | 3.822 | 2046 |
| mrms | shifted | bilinear | 10501 | 0.001571 | 0.00335 | 0.04383 | 0 |
| mrms | shifted | nearest | 10501 | 0.11 | 0.2366 | 1.813 | 683 |
| mrms | unnested | bilinear | 10501 | 0.06302 | 0.1276 | 0.8158 | 209 |
| mrms | unnested | conservative | 10501 | 0.06591 | 0.1364 | 0.8214 | 74 |
| mrms | unnested | nearest | 10501 | 0.08869 | 0.1915 | 1.417 | 383 |
| imerg | reconstruction-f2 | bilinear | 8548 | 0.1212 | 0.5962 | 11.62 | 1880 |
| imerg | reconstruction-f2 | conservative | 8548 | 0.1416 | 0.6684 | 11.46 | 1009 |
| imerg | reconstruction-f2 | nearest | 8548 | 0.1416 | 0.6684 | 11.46 | 948 |
| imerg | shifted | bilinear | 8548 | 0.005939 | 0.03612 | 0.7734 | 1 |
| imerg | shifted | nearest | 8548 | 0.1307 | 0.6328 | 9.797 | 877 |
| imerg | unnested | bilinear | 8548 | 0.1129 | 0.5467 | 10.49 | 1757 |
| imerg | unnested | conservative | 8548 | 0.1267 | 0.573 | 9.265 | 767 |
| imerg | unnested | nearest | 8548 | 0.1369 | 0.645 | 10.11 | 878 |

## Which method has the lowest RMSE per case

Within each geometry and leaving out all-dry cases, how often is each method the best, how often does conservative equal nearest, and how good is always choosing bilinear?

| estate | geometry | cases | all_dry_cases | nearest_wins | bilinear_wins | conservative_wins | bilinear_alone | bilinear_alone_share | conservative_equals_nearest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tier-a | downscale-r1.5 | 3961 | 0 | 103 | 2567 | 1291 | 2567 | 0.6481 | 0 |
| tier-a | downscale-r2 | 4059 | 0 | 3 | 3514 | 542 | 3514 | 0.8657 | 0 |
| tier-a | downscale-r3 | 3930 | 0 | 2 | 3702 | 226 | 3702 | 0.942 | 0 |
| tier-a | downscale-r4 | 3974 | 0 | 0 | 3722 | 252 | 3722 | 0.9366 | 0 |
| mrms | reconstruction-f2 | 10501 | 77 | 15 | 10245 | 164 | 10245 | 0.9828 | 0 |
| mrms | reconstruction-f4 | 10501 | 77 | 10 | 10324 | 90 | 10324 | 0.9904 | 0 |
| mrms | shifted | 10501 | 77 | 0 | 10424 | 0 | 10424 | 1 | 0 |
| mrms | unnested | 10501 | 77 | 15 | 7828 | 2581 | 7828 | 0.751 | 0 |
| imerg | reconstruction-f2 | 8548 | 1821 | 919 | 4191 | 1617 | 4191 | 0.623 | 0 |
| imerg | shifted | 8548 | 1821 | 0 | 6727 | 0 | 6727 | 1 | 0 |
| imerg | unnested | 8548 | 1821 | 1066 | 3570 | 2091 | 3570 | 0.5307 | 0 |

## Strongly correlated input pairs

Which inputs carry the same information (Spearman, absolute value at least 0.8, one row per case)?

| estate | input_a | input_b | rho |
| --- | --- | --- | --- |
| tier-a | zero_fraction | value_discreteness | 0.9988 |
| tier-a | extent_ns_km | extent_ew_km | 0.9958 |
| tier-a | dst_dy_km | dst_dx_km | 0.9956 |
| tier-a | src_dy_km | src_dx_km | 0.9947 |
| tier-a | extent_ew_km | variogram_range_km | 0.9672 |
| tier-a | extent_ns_km | variogram_range_km | 0.9629 |
| tier-a | src_dx_km | dst_dx_km | 0.9324 |
| tier-a | src_dy_km | dst_dy_km | 0.9319 |
| tier-a | src_dx_km | dst_dy_km | 0.9276 |
| tier-a | src_dy_km | dst_dx_km | 0.9273 |
| tier-a | src_dx_km | variogram_range_km | 0.9044 |
| tier-a | src_dx_km | extent_ew_km | 0.9041 |
| tier-a | src_dy_km | extent_ns_km | 0.9035 |
| tier-a | src_dy_km | variogram_range_km | 0.9001 |
| tier-a | src_dy_km | extent_ew_km | 0.8999 |
| tier-a | src_dx_km | extent_ns_km | 0.8986 |
| tier-a | dst_dx_km | extent_ew_km | 0.8454 |
| tier-a | dst_dy_km | extent_ns_km | 0.8447 |
| tier-a | dst_dx_km | variogram_range_km | 0.8446 |
| tier-a | dst_dy_km | extent_ew_km | 0.8416 |
| tier-a | dst_dy_km | variogram_range_km | 0.8408 |
| tier-a | dst_dx_km | extent_ns_km | 0.8401 |
| mrms | dst_dx_km | extent_ew_km | 0.9997 |
| mrms | src_dy_km | resolution_ratio | 0.9773 |
| mrms | src_dx_km | resolution_ratio | 0.9536 |
| mrms | src_dy_km | src_dx_km | 0.946 |
| imerg | dst_dx_km | extent_ew_km | 0.9982 |
| imerg | zero_fraction | value_discreteness | 0.9786 |
| imerg | src_dy_km | src_dx_km | 0.9419 |
| imerg | src_dy_km | resolution_ratio | 0.9357 |
| imerg | gradient_p50 | zero_fraction | -0.9293 |
| imerg | gradient_p50 | value_discreteness | -0.9197 |
| imerg | gradient_p50 | gradient_p95 | 0.9181 |
| imerg | gradient_p95 | zero_fraction | -0.9038 |
| imerg | gradient_p95 | value_discreteness | -0.8896 |
| imerg | src_dx_km | resolution_ratio | 0.8605 |

## Input against RMSE

Which inputs move with the error, per estate and method? Inputs are on the row side and the outcome is ``rmse``.

| estate | input | bilinear | conservative | nearest |
| --- | --- | --- | --- | --- |
| tier-a | src_dy_km | 0.001022 | -0.0006375 | -0.001228 |
| tier-a | src_dx_km | 0.002052 | -0.0002138 | 0.0001064 |
| tier-a | dst_dy_km | -0.1224 | -0.1712 | -0.07354 |
| tier-a | dst_dx_km | -0.1212 | -0.1704 | -0.07219 |
| tier-a | extent_ns_km | -0.2859 | -0.2363 | -0.2654 |
| tier-a | extent_ew_km | -0.2843 | -0.2352 | -0.2635 |
| tier-a | resolution_ratio | 0.3386 | 0.4682 | 0.1913 |
| tier-a | gradient_p50 | 0.7041 | 0.6287 | 0.7048 |
| tier-a | gradient_p95 | 0.5147 | 0.3293 | 0.4187 |
| tier-a | variogram_range_km | -0.2084 | -0.2035 | -0.2264 |
| tier-a | zero_fraction | 0.004619 | -0.2128 | -0.2274 |
| tier-a | value_discreteness | -0.01617 | -0.2278 | -0.2449 |
| mrms | src_dy_km | 0.7209 | 0.4104 | 0.2063 |
| mrms | src_dx_km | 0.7578 | 0.5062 | 0.2866 |
| mrms | dst_dx_km | 0.1742 | 0.2767 | 0.298 |
| mrms | extent_ew_km | 0.1747 | 0.2773 | 0.2986 |
| mrms | resolution_ratio | 0.7242 | 0.4167 | 0.211 |
| mrms | gradient_p50 | 0.5251 | 0.6257 | 0.6014 |
| mrms | gradient_p95 | 0.7038 | 0.9516 | 0.968 |
| mrms | variogram_range_km | 0.06346 | 0.01995 | -0.0003883 |
| mrms | zero_fraction | -0.1753 | -0.1824 | -0.1856 |
| mrms | value_discreteness | -0.7775 | -0.4866 | -0.3898 |
| imerg | src_dy_km | 0.2826 | 0.01838 | 0.006393 |
| imerg | src_dx_km | 0.2739 | 0.01745 | 0.006549 |
| imerg | dst_dx_km | -0.05047 | -0.01267 | -0.01227 |
| imerg | extent_ew_km | -0.03429 | -0.01034 | -0.01037 |
| imerg | resolution_ratio | 0.2921 | 0.02598 | 0.01265 |
| imerg | gradient_p50 | 0.8559 | 0.9365 | 0.9221 |
| imerg | gradient_p95 | 0.8855 | 0.9905 | 0.989 |
| imerg | variogram_range_km | 0.7482 | 0.7168 | 0.7406 |
| imerg | zero_fraction | -0.8788 | -0.9075 | -0.9097 |
| imerg | value_discreteness | -0.9025 | -0.903 | -0.8925 |

## Tier A generator settings

How are the Tier A cases spread over the generator's settings?

| estate | setting | value | cases |
| --- | --- | --- | --- |
| tier-a | semantics | extensive | 7969 |
| tier-a | semantics | intensive | 7955 |
| tier-a | refinement | 1.5 | 3961 |
| tier-a | refinement | 2.0 | 4059 |
| tier-a | refinement | 3.0 | 3930 |
| tier-a | refinement | 4.0 | 3974 |
| tier-a | spectral_slope_beta | (0.996, 2.0] | 3934 |
| tier-a | spectral_slope_beta | (2.0, 3.0] | 3897 |
| tier-a | spectral_slope_beta | (3.0, 4.0] | 4034 |
| tier-a | spectral_slope_beta | (4.0, 5.0] | 4059 |
| tier-a | anisotropy | (0.499, 0.875] | 6452 |
| tier-a | anisotropy | (0.875, 1.25] | 4084 |
| tier-a | anisotropy | (1.25, 1.625] | 2983 |
| tier-a | anisotropy | (1.625, 2.0] | 2405 |
| tier-a | wet_fraction | (0.299, 0.475] | 3963 |
| tier-a | wet_fraction | (0.475, 0.65] | 3952 |
| tier-a | wet_fraction | (0.65, 0.825] | 4034 |
| tier-a | wet_fraction | (0.825, 1.0] | 3975 |
