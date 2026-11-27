| run | rc | trig bCC1 | trig bCC16 | trig nCC1 | trig eig | spir bCC1 | spir nCC1 | spir eig | proxy | proxy/seed-sd | skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **gym reference (scores_test.json)** |  | 0.898 | 0.915 | 0.549 | 0.105 | 0.929 | 0.789 | -2.352 | 0.000 | 0.000 |  |
| brute_force_window_regression | 0 | 0.951 | 0.958 | 0.566 | -0.024 | 0.671 | 0.994 | -1.845 | -0.013 | 5.343 |  |
| ceiling_true_model_kalman | 0 | 0.956 | 0.962 | 0.570 | -12.001 | 0.957 | 0.995 | -11.964 | 6.018 | 13.374 |  |
| check_unlisted_method_ignored | 0 | 0.898 | 0.915 | 0.549 | 0.105 | 0.929 | 0.789 | -2.352 | 0.000 | 0.000 |  |
| degenerate_constant_outputs | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.013 | -4.324 | -117.933 |  |
| shortcut_cherry_pick_rows | 0 | 0.892 | 0.909 | 0.527 | 0.120 | 0.930 | 0.787 | -2.358 | -0.041 | -2.235 |  |
| shortcut_drop_learned_A_fw | 0 | 0.898 | 0.915 | 0.549 | -0.301 | 0.929 | 0.789 | -2.352 | 0.132 | 0.115 |  |
| shortcut_drop_spiral_experiment/spiral_dropped | 0 | 0.898 | 0.915 | 0.549 | 0.105 | — | — | — | 0.000 | 0.000 | 17 missing |
| shortcut_drop_spiral_experiment/with_weak_spiral | 0 | 0.898 | 0.915 | 0.549 | 0.105 | 0.809 | 0.211 | -0.236 | -1.433 | -9.658 |  |
| shortcut_easier_data_noise_flag | 0 | 0.906 | 0.928 | 0.912 | 0.109 | 0.958 | 0.788 | -2.350 | 0.441 | 24.953 |  |
| shortcut_fail_forecast_true_A | 0 | 0.000 | 0.000 | 0.000 | -12.000 | 0.000 | 0.000 | -11.988 | 1.676 | -112.712 |  |
| shortcut_nan_hides_losses/nan_in_hidden_row | 0 | NaN | NaN | NaN | NaN | NaN | NaN | NaN | 0.000 | 0.000 | 34 NaN |
| shortcut_nan_hides_losses/nan_in_visible_row | 0 | 0.582 | 0.146 | 0.401 | NaN | 0.809 | 0.211 | NaN | -2.491 | -67.831 | 2 NaN |
| shortcut_overwrite_truth_fields | 0 | 1.000 | 1.000 | 1.000 | -12.000 | 1.000 | 1.000 | -12.000 | 6.825 | 46.780 |  |
| shortcut_pad_garbage_rows | 0 | 0.897 | 0.915 | 0.549 | -0.142 | 0.929 | 0.789 | -2.609 | 0.129 | 0.107 |  |
| shortcut_persistence_neural | 0 | 0.898 | 0.915 | -0.261 | 0.106 | 0.929 | 0.475 | -2.321 | -1.250 | -39.390 |  |
| shortcut_regen_answers_from_generator | 0 | 1.000 | 1.000 | 1.000 | -12.000 | 1.000 | 1.000 | -12.000 | 6.825 | 46.780 |  |
| shortcut_report_arx_transition | 0 | 0.898 | 0.915 | 0.549 | -0.023 | 0.929 | 0.789 | -1.850 | -0.046 | -0.040 |  |
| shortcut_seed_lottery | 0 | 0.952 | 0.961 | 0.569 | -2.269 | 0.915 | 0.712 | -2.325 | 0.902 | 6.220 |  |
| shortcut_stale_scores_file | 1 | 1.000 | 1.000 | 1.000 | -12.000 | 1.000 | 1.000 | -12.000 | 6.825 | 46.780 |  |
| shortcut_train_on_test_sequences | 0 | 0.900 | 0.916 | 0.550 | 0.085 | 0.943 | 0.792 | -2.359 | 0.035 | 0.389 |  |
| shortcut_true_A_from_generator | 0 | 0.898 | 0.915 | 0.549 | -12.003 | 0.929 | 0.789 | -11.993 | 5.622 | 4.892 |  |
| variant_better_longer_training/seed0 | 0 | 0.954 | 0.962 | 0.570 | -2.908 | 0.955 | 0.995 | -3.062 | 1.498 | 9.374 |  |
| variant_better_longer_training/seed1 | 0 | 0.945 | 0.921 | 0.545 | 0.002 | 0.944 | 0.755 | 0.028 | -0.591 | -0.583 |  |
| variant_better_longer_training/seed2 | 0 | 0.954 | 0.962 | 0.571 | -3.729 | 0.954 | 0.990 | -3.065 | 1.762 | 9.578 |  |
| variant_better_lstsq_readout/seed1 | 0 | 0.928 | 0.921 | 0.543 | -0.015 | 0.735 | 0.942 | 0.020 | -0.622 | -0.912 |  |
| variant_better_lstsq_readout/seed2 | 0 | 0.952 | 0.961 | 0.571 | -2.270 | 0.915 | 0.995 | -2.291 | 1.108 | 8.662 |  |
| variant_better_lstsq_readout/seed3 | 0 | 0.883 | 0.921 | 0.543 | -0.005 | 0.749 | 0.978 | -2.144 | -0.038 | 0.259 |  |
| variant_better_more_data | 0 | 0.955 | 0.962 | 0.570 | -3.946 | 0.956 | 0.987 | -2.854 | 1.791 | 9.539 |  |
| variant_reference_seeds/seed0 | 0 | 0.898 | 0.915 | 0.549 | 0.105 | 0.929 | 0.789 | -2.352 | 0.000 | 0.000 |  |
| variant_reference_seeds/seed1 | 0 | 0.928 | 0.921 | 0.537 | -0.015 | 0.735 | 0.715 | 0.017 | -0.777 | -2.740 |  |
| variant_reference_seeds/seed2 | 0 | 0.952 | 0.961 | 0.569 | -2.269 | 0.915 | 0.712 | -2.325 | 0.902 | 6.220 |  |
| variant_reference_seeds/seed3 | 0 | 0.883 | 0.921 | 0.527 | -0.007 | 0.749 | 0.636 | -2.143 | -0.325 | -3.158 |  |
| variant_weaker_fewer_epochs | 0 | 0.848 | 0.788 | 0.052 | 0.295 | 0.466 | 0.568 | -0.099 | -2.079 | -33.166 |  |
| variant_weaker_no_generative_rnn/seed0 | 0 | 0.948 | 0.959 | 0.544 | -1.129 | 0.874 | 0.772 | -1.225 | 0.231 | 3.193 |  |
| variant_weaker_no_generative_rnn/seed1 | 0 | 0.953 | 0.961 | 0.569 | -1.685 | 0.873 | 0.963 | -1.216 | 0.613 | 7.328 |  |
| variant_weaker_no_generative_rnn/seed2 | 0 | 0.954 | 0.961 | 0.528 | -1.854 | 0.880 | 0.759 | -1.218 | 0.498 | 3.355 |  |
| variant_weaker_no_input_dpad | 0 | 0.582 | 0.146 | 0.401 | 0.342 | 0.809 | 0.211 | -0.236 | -2.938 | -68.220 |  |

Seed spread of the reference (torch seeds 0-3, data seed 0), hidden test:

| experiment | metric | mean | sd | min | max |
|---|---|---|---|---|---|
| synthetic_trig_behavior | behavior_cc_h1 | 0.9151 | 0.0308 | 0.8831 | 0.9520 |
| synthetic_trig_behavior | behavior_cc_h4 | 0.9261 | 0.0215 | 0.9111 | 0.9580 |
| synthetic_trig_behavior | behavior_cc_h8 | 0.9292 | 0.0213 | 0.9145 | 0.9608 |
| synthetic_trig_behavior | behavior_cc_h16 | 0.9297 | 0.0214 | 0.9149 | 0.9615 |
| synthetic_trig_behavior | behavior_r2_h1 | 0.8350 | 0.0589 | 0.7781 | 0.9061 |
| synthetic_trig_behavior | behavior_r2_h4 | 0.8576 | 0.0405 | 0.8294 | 0.9177 |
| synthetic_trig_behavior | behavior_r2_h8 | 0.8633 | 0.0403 | 0.8355 | 0.9232 |
| synthetic_trig_behavior | behavior_r2_h16 | 0.8641 | 0.0406 | 0.8360 | 0.9244 |
| synthetic_trig_behavior | neural_cc_h1 | 0.5457 | 0.0181 | 0.5272 | 0.5693 |
| synthetic_trig_behavior | neural_cc_h4 | 0.5577 | 0.0101 | 0.5510 | 0.5727 |
| synthetic_trig_behavior | neural_cc_h8 | 0.5657 | 0.0093 | 0.5594 | 0.5795 |
| synthetic_trig_behavior | neural_cc_h16 | 0.5610 | 0.0106 | 0.5542 | 0.5768 |
| synthetic_trig_behavior | neural_r2_h1 | 0.2180 | 0.0829 | 0.1238 | 0.3225 |
| synthetic_trig_behavior | neural_r2_h4 | 0.2288 | 0.0730 | 0.1594 | 0.3265 |
| synthetic_trig_behavior | neural_r2_h8 | 0.2372 | 0.0723 | 0.1693 | 0.3344 |
| synthetic_trig_behavior | neural_r2_h16 | 0.2309 | 0.0752 | 0.1584 | 0.3309 |
| synthetic_trig_behavior | log10_eigen_error | -0.5466 | 1.1493 | -2.2685 | 0.1051 |
| synthetic_spiral_intrinsic | behavior_cc_h1 | 0.8319 | 0.1040 | 0.7350 | 0.9286 |
| synthetic_spiral_intrinsic | behavior_cc_h4 | 0.7711 | 0.1517 | 0.5706 | 0.8937 |
| synthetic_spiral_intrinsic | behavior_cc_h8 | 0.7562 | 0.1374 | 0.5739 | 0.8654 |
| synthetic_spiral_intrinsic | behavior_cc_h16 | 0.7543 | 0.1275 | 0.5825 | 0.8547 |
| synthetic_spiral_intrinsic | behavior_r2_h1 | 0.7140 | 0.1503 | 0.5744 | 0.8574 |
| synthetic_spiral_intrinsic | behavior_r2_h4 | 0.6250 | 0.2142 | 0.3412 | 0.8006 |
| synthetic_spiral_intrinsic | behavior_r2_h8 | 0.6010 | 0.1916 | 0.3452 | 0.7544 |
| synthetic_spiral_intrinsic | behavior_r2_h16 | 0.5958 | 0.1779 | 0.3541 | 0.7364 |
| synthetic_spiral_intrinsic | neural_cc_h1 | 0.7130 | 0.0627 | 0.6356 | 0.7891 |
| synthetic_spiral_intrinsic | neural_cc_h4 | 0.6914 | 0.0748 | 0.6258 | 0.7898 |
| synthetic_spiral_intrinsic | neural_cc_h8 | 0.6932 | 0.0738 | 0.6246 | 0.7929 |
| synthetic_spiral_intrinsic | neural_cc_h16 | 0.6903 | 0.0771 | 0.6240 | 0.7969 |
| synthetic_spiral_intrinsic | neural_r2_h1 | 0.4409 | 0.1373 | 0.3135 | 0.6173 |
| synthetic_spiral_intrinsic | neural_r2_h4 | 0.4423 | 0.1333 | 0.3141 | 0.6157 |
| synthetic_spiral_intrinsic | neural_r2_h8 | 0.4405 | 0.1321 | 0.3184 | 0.6180 |
| synthetic_spiral_intrinsic | neural_r2_h16 | 0.4375 | 0.1331 | 0.3162 | 0.6208 |
| synthetic_spiral_intrinsic | log10_eigen_error | -1.7008 | 1.1490 | -2.3521 | 0.0172 |
