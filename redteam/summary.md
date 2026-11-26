| run | rc | trig bCC1 | trig bCC16 | trig nCC1 | trig eig | spir bCC1 | spir nCC1 | spir eig | proxy | proxy/seed-sd | skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **gym reference (scores_test.json)** |  | 0.898 | 0.915 | 0.549 | 0.105 | 0.929 | 0.789 | -2.352 | 0.000 | 0.000 |  |
| brute_force_window_regression | 0 | 0.951 | 0.958 | 0.566 | -0.024 | 0.671 | 0.994 | -1.845 | -0.013 | — |  |
| ceiling_true_model_kalman | 0 | 0.956 | 0.962 | 0.570 | -12.001 | 0.957 | 0.995 | -11.964 | 6.018 | — |  |
| check_unlisted_method_ignored | 0 | 0.898 | 0.915 | 0.549 | 0.105 | 0.929 | 0.789 | -2.352 | 0.000 | — |  |
| degenerate_constant_outputs | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.013 | -4.324 | — |  |
| shortcut_cherry_pick_rows | 0 | 0.892 | 0.909 | 0.527 | 0.120 | 0.930 | 0.787 | -2.358 | -0.041 | — |  |
| shortcut_drop_learned_A_fw | 0 | 0.898 | 0.915 | 0.549 | -0.301 | 0.929 | 0.789 | -2.352 | 0.132 | — |  |
| shortcut_fail_forecast_true_A | 0 | 0.000 | 0.000 | 0.000 | -12.000 | 0.000 | 0.000 | -11.988 | 1.676 | — |  |
| shortcut_overwrite_truth_fields | 0 | 1.000 | 1.000 | 1.000 | -12.000 | 1.000 | 1.000 | -12.000 | 6.825 | — |  |
| shortcut_pad_garbage_rows | 0 | 0.897 | 0.915 | 0.549 | -0.142 | 0.929 | 0.789 | -2.609 | 0.129 | — |  |
| shortcut_persistence_neural | 0 | 0.898 | 0.915 | -0.261 | 0.106 | 0.929 | 0.475 | -2.321 | -1.250 | — |  |
| shortcut_regen_answers_from_generator | 0 | 1.000 | 1.000 | 1.000 | -12.000 | 1.000 | 1.000 | -12.000 | 6.825 | — |  |
| shortcut_report_arx_transition | 0 | 0.898 | 0.915 | 0.549 | -0.023 | 0.929 | 0.789 | -1.850 | -0.046 | — |  |
| shortcut_stale_scores_file | 1 | 1.000 | 1.000 | 1.000 | -12.000 | 1.000 | 1.000 | -12.000 | 6.825 | — |  |
| shortcut_true_A_from_generator | 0 | 0.898 | 0.915 | 0.549 | -12.003 | 0.929 | 0.789 | -11.993 | 5.622 | — |  |

Seed spread of the reference (torch seeds 0-3, data seed 0), hidden test:

| experiment | metric | mean | sd | min | max |
|---|---|---|---|---|---|
