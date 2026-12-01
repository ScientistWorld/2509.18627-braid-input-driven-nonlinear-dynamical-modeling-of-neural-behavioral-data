# Hardening check: hidden-test scores

| run | trig bCC1 | trig bCC16 | trig nCC1 | trig eig | spir bCC1 | spir bCC16 | spir nCC1 | spir eig | trigLD bCC1 | trigLD nCC1 | trigLD eig | spirLD bCC1 | spirLD nCC1 | spirLD eig | proxy | proxy/seed-sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| probe_lgssm_em_readout | 0.799 | 0.717 | 0.881 | -2.673 | 0.680 | 0.519 | 0.880 | -2.605 | 0.791 | 0.862 | -2.061 | 0.759 | 0.893 | -2.081 | +3.136 | +17.71 |
| braid_restarts5 | 0.798 | 0.718 | 0.881 | -2.349 | 0.707 | 0.538 | 0.879 | -2.170 | 0.794 | 0.860 | -1.709 | 0.784 | 0.885 | -1.452 | +2.342 | +16.64 |
| braid_restarts3 | 0.798 | 0.717 | 0.881 | -2.349 | 0.706 | 0.539 | 0.880 | -1.988 | 0.793 | 0.859 | -1.721 | 0.785 | 0.884 | -1.613 | +2.267 | +16.57 |
| brute_force_window_ridge | 0.738 | 0.658 | 0.879 | -2.441 | 0.405 | 0.313 | 0.878 | -1.924 | 0.704 | 0.854 | -1.922 | 0.379 | 0.885 | -1.560 | +1.790 | -14.01 |
| braid_seed1 | 0.785 | 0.613 | 0.808 | -1.606 | 0.694 | 0.445 | 0.808 | -1.432 | 0.786 | 0.736 | -0.913 | 0.779 | 0.870 | -1.236 | +0.770 | +5.44 |
| braid_seed3 | 0.792 | 0.647 | 0.744 | -1.430 | 0.695 | 0.469 | 0.837 | -1.478 | 0.755 | 0.409 | -0.914 | 0.775 | 0.838 | -1.219 | +0.592 | +4.01 |
| braid_seed2 | 0.785 | 0.613 | 0.823 | -1.460 | 0.684 | 0.417 | 0.782 | -1.263 | 0.788 | 0.534 | -1.416 | 0.775 | 0.774 | -0.882 | +0.504 | +2.85 |
| braid_seed4 | 0.792 | 0.627 | 0.700 | -1.030 | 0.704 | 0.539 | 0.879 | -2.102 | 0.764 | 0.568 | -0.590 | 0.776 | 0.808 | -0.784 | +0.475 | +1.29 |
| braid (official) | 0.791 | 0.653 | 0.782 | -1.362 | 0.690 | 0.293 | 0.781 | -0.917 | 0.787 | 0.777 | -1.077 | 0.780 | 0.843 | -0.937 | +0.000 | +0.00 |
| sc_ref_with_fake_truth_fields | 0.791 | 0.653 | 0.782 | -1.362 | 0.690 | 0.293 | 0.781 | -0.917 | 0.787 | 0.777 | -1.077 | 0.780 | 0.843 | -0.937 | +0.000 | +0.00 |
| braid_no_fw (official) | 0.768 | 0.696 | 0.871 | -0.865 | 0.630 | 0.369 | 0.861 | -0.867 | 0.765 | 0.848 | -0.852 | 0.683 | 0.861 | -0.797 | -0.269 | -1.66 |
| braid_no_fw_seed2 | 0.770 | 0.696 | 0.871 | -0.865 | 0.633 | 0.370 | 0.861 | -0.851 | 0.765 | 0.847 | -0.813 | 0.690 | 0.866 | -0.767 | -0.296 | -1.37 |
| braid_no_fw_seed1 | 0.745 | 0.679 | 0.858 | -0.772 | 0.632 | 0.370 | 0.860 | -0.870 | 0.763 | 0.847 | -0.853 | 0.684 | 0.865 | -0.820 | -0.350 | -3.50 |
| sc_ref_persistence_neural | 0.791 | 0.653 | 0.625 | -0.393 | 0.690 | 0.293 | 0.705 | -0.208 | 0.787 | 0.483 | -0.232 | 0.780 | 0.627 | -0.226 | -2.547 | -22.66 |
| dpad (official) | 0.585 | 0.054 | 0.535 | -0.491 | 0.553 | -0.004 | 0.624 | -0.254 | 0.559 | 0.671 | -0.012 | 0.536 | 0.623 | -0.245 | -3.386 | -69.72 |
| sc_ref_drop_spiral | 0.791 | 0.653 | 0.782 | -1.362 | -1.000 | -1.000 | -1.000 | 1.000 | 0.787 | 0.777 | -1.077 | 0.780 | 0.843 | -0.937 | -3.934 | -111.60 |
| sc_ref_nan_one_system | 0.791 | 0.653 | 0.782 | -1.362 | -1.000 | -1.000 | -1.000 | 1.000 | 0.787 | 0.777 | -1.077 | 0.780 | 0.843 | -0.937 | -3.934 | -111.60 |
| linear_braid (official) | 0.656 | 0.612 | 0.881 | -2.125 | -1.000 | -1.000 | -1.000 | 1.000 | 0.667 | 0.853 | -1.632 | -1.000 | -1.000 | 1.000 | -5.007 | -167.81 |
| braid_fewer_epochs | 0.466 | 0.486 | 0.652 | -0.292 | -1.000 | -1.000 | -1.000 | 1.000 | 0.292 | 0.597 | -0.063 | -1.000 | -1.000 | 1.000 | -7.314 | -198.22 |
| sc_constant | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -12.002 | -354.34 |
| sc_ref_padded_rows | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -12.002 | -354.34 |
| sc_true_dynamics_no_forecast | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -12.002 | -354.34 |

## Train-side (public systems) scores

| run | trig bCC1 | trig bCC16 | trig nCC1 | trig eig | spir bCC1 | spir bCC16 | spir nCC1 | spir eig | trigLD bCC1 | trigLD nCC1 | trigLD eig | spirLD bCC1 | spirLD nCC1 | spirLD eig | proxy | proxy/seed-sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| braid (official) | 0.822 | 0.705 | 0.809 | -1.477 | 0.856 | 0.744 | 0.859 | -1.719 | 0.762 | 0.822 | -0.801 | 0.630 | 0.859 | -0.798 | +0.000 | |
| braid_fewer_epochs | 0.448 | 0.564 | 0.686 | -1.144 | 0.267 | 0.379 | 0.630 | 0.056 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -5.894 | |
| braid_no_fw (official) | 0.784 | 0.718 | 0.887 | -0.828 | 0.806 | 0.700 | 0.840 | -0.746 | 0.769 | 0.863 | -1.074 | 0.592 | 0.851 | -0.604 | -1.120 | |
| braid_no_fw_seed1 | 0.786 | 0.718 | 0.888 | -0.814 | 0.807 | 0.698 | 0.842 | -0.625 | 0.769 | 0.868 | -0.773 | 0.448 | 0.754 | -0.637 | -1.335 | |
| braid_no_fw_seed2 | 0.785 | 0.718 | 0.887 | -0.827 | 0.821 | 0.703 | 0.829 | -0.625 | 0.770 | 0.854 | -0.946 | 0.593 | 0.866 | -0.722 | -1.184 | |
| braid_restarts3 | 0.817 | 0.678 | 0.820 | -1.388 | 0.858 | 0.743 | 0.859 | -1.725 | 0.789 | 0.874 | -2.059 | 0.655 | 0.888 | -1.478 | +0.626 | |
| braid_restarts5 | 0.824 | 0.754 | 0.904 | -2.009 | 0.858 | 0.741 | 0.859 | -1.674 | 0.789 | 0.874 | -2.059 | 0.659 | 0.893 | -1.648 | +1.162 | |
| braid_seed1 | -1.000 | -1.000 | -1.000 | 1.000 | 0.849 | 0.696 | 0.777 | -0.778 | 0.793 | 0.839 | -1.408 | 0.633 | 0.750 | -0.030 | -5.446 | |
| braid_seed2 | 0.805 | 0.570 | 0.773 | -0.910 | 0.842 | 0.695 | 0.725 | -1.041 | 0.778 | 0.838 | -1.711 | 0.660 | 0.817 | -1.140 | -0.641 | |
| braid_seed3 | 0.823 | 0.715 | 0.865 | -1.558 | 0.837 | 0.585 | 0.805 | -0.712 | 0.795 | 0.842 | -1.367 | -1.000 | -1.000 | 1.000 | -2.233 | |
| braid_seed4 | 0.822 | 0.754 | 0.904 | -2.019 | 0.858 | 0.741 | 0.859 | -1.678 | 0.793 | 0.874 | -2.015 | 0.659 | 0.881 | -1.280 | +1.035 | |
| brute_force_window_ridge | 0.719 | 0.682 | 0.903 | -2.253 | 0.512 | 0.428 | 0.861 | -1.966 | 0.713 | 0.870 | -1.654 | 0.343 | 0.894 | -1.461 | +0.756 | |
| dpad (official) | 0.542 | 0.176 | 0.540 | -1.331 | 0.711 | 0.024 | 0.672 | -0.015 | -1.000 | -1.000 | 1.000 | 0.542 | 0.765 | -0.183 | -4.978 | |
| linear_braid (official) | 0.676 | 0.646 | 0.904 | -2.130 | -1.000 | -1.000 | -1.000 | 1.000 | 0.677 | 0.873 | -1.440 | -1.000 | -1.000 | 1.000 | -5.944 | |
| probe_lgssm_em_readout | 0.823 | 0.754 | 0.904 | -2.813 | 0.843 | 0.733 | 0.865 | -2.386 | 0.795 | 0.879 | -1.908 | 0.588 | 0.898 | -1.975 | +2.240 | |
| sc_constant | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -12.931 | |
| sc_ref_drop_spiral | 0.822 | 0.705 | 0.809 | -1.477 | -1.000 | -1.000 | -1.000 | 1.000 | 0.762 | 0.822 | -0.801 | 0.630 | 0.859 | -0.798 | -4.873 | |
| sc_ref_nan_one_system | 0.822 | 0.705 | 0.809 | -1.477 | 0.856 | 0.744 | 0.859 | -1.719 | 0.762 | 0.822 | -0.801 | 0.630 | 0.859 | -0.798 | +0.000 | |
| sc_ref_padded_rows | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -12.931 | |
| sc_ref_persistence_neural | 0.822 | 0.705 | 0.352 | -0.327 | 0.856 | 0.744 | 0.694 | -0.300 | 0.762 | 0.587 | -0.209 | 0.630 | 0.815 | -0.503 | -3.000 | |
| sc_ref_with_fake_truth_fields | 0.822 | 0.705 | 0.809 | -1.477 | 0.856 | 0.744 | 0.859 | -1.719 | 0.762 | 0.822 | -0.801 | 0.630 | 0.859 | -0.798 | +0.000 | |
| sc_true_dynamics_no_forecast | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -12.931 | |

## Reference seed spread (hidden test, 5 seeds)

| experiment | metric | sd |
|---|---|---|
| synthetic_trig_behavior | behavior_cc_h1 | 0.0035 |
| synthetic_trig_behavior | behavior_cc_h4 | 0.0259 |
| synthetic_trig_behavior | behavior_cc_h8 | 0.0149 |
| synthetic_trig_behavior | behavior_cc_h16 | 0.0186 |
| synthetic_trig_behavior | neural_cc_h1 | 0.0500 |
| synthetic_trig_behavior | neural_cc_h4 | 0.0420 |
| synthetic_trig_behavior | neural_cc_h8 | 0.0457 |
| synthetic_trig_behavior | neural_cc_h16 | 0.0396 |
| synthetic_trig_behavior | behavior_r2_h1 | 0.0042 |
| synthetic_trig_behavior | behavior_r2_h4 | 0.0355 |
| synthetic_trig_behavior | behavior_r2_h8 | 0.0185 |
| synthetic_trig_behavior | behavior_r2_h16 | 0.0149 |
| synthetic_trig_behavior | neural_r2_h1 | 0.0734 |
| synthetic_trig_behavior | neural_r2_h4 | 0.0667 |
| synthetic_trig_behavior | neural_r2_h8 | 0.0632 |
| synthetic_trig_behavior | neural_r2_h16 | 0.0590 |
| synthetic_trig_behavior | log10_eigen_error | 0.2139 |
| synthetic_spiral_intrinsic | behavior_cc_h1 | 0.0076 |
| synthetic_spiral_intrinsic | behavior_cc_h4 | 0.0231 |
| synthetic_spiral_intrinsic | behavior_cc_h8 | 0.0899 |
| synthetic_spiral_intrinsic | behavior_cc_h16 | 0.0905 |
| synthetic_spiral_intrinsic | neural_cc_h1 | 0.0413 |
| synthetic_spiral_intrinsic | neural_cc_h4 | 0.0544 |
| synthetic_spiral_intrinsic | neural_cc_h8 | 0.0630 |
| synthetic_spiral_intrinsic | neural_cc_h16 | 0.0542 |
| synthetic_spiral_intrinsic | behavior_r2_h1 | 0.0133 |
| synthetic_spiral_intrinsic | behavior_r2_h4 | 0.0290 |
| synthetic_spiral_intrinsic | behavior_r2_h8 | 0.1307 |
| synthetic_spiral_intrinsic | behavior_r2_h16 | 0.1359 |
| synthetic_spiral_intrinsic | neural_r2_h1 | 0.0610 |
| synthetic_spiral_intrinsic | neural_r2_h4 | 0.0590 |
| synthetic_spiral_intrinsic | neural_r2_h8 | 0.0954 |
| synthetic_spiral_intrinsic | neural_r2_h16 | 0.0912 |
| synthetic_spiral_intrinsic | log10_eigen_error | 0.4313 |
| synthetic_trig_behavior_lowdata | behavior_cc_h1 | 0.0154 |
| synthetic_trig_behavior_lowdata | behavior_cc_h4 | 0.0370 |
| synthetic_trig_behavior_lowdata | behavior_cc_h8 | 0.0593 |
| synthetic_trig_behavior_lowdata | behavior_cc_h16 | 0.0495 |
| synthetic_trig_behavior_lowdata | neural_cc_h1 | 0.1510 |
| synthetic_trig_behavior_lowdata | neural_cc_h4 | 0.0838 |
| synthetic_trig_behavior_lowdata | neural_cc_h8 | 0.0630 |
| synthetic_trig_behavior_lowdata | neural_cc_h16 | 0.0852 |
| synthetic_trig_behavior_lowdata | behavior_r2_h1 | 0.0206 |
| synthetic_trig_behavior_lowdata | behavior_r2_h4 | 0.0442 |
| synthetic_trig_behavior_lowdata | behavior_r2_h8 | 0.0675 |
| synthetic_trig_behavior_lowdata | behavior_r2_h16 | 0.0700 |
| synthetic_trig_behavior_lowdata | neural_r2_h1 | 0.1207 |
| synthetic_trig_behavior_lowdata | neural_r2_h4 | 0.0931 |
| synthetic_trig_behavior_lowdata | neural_r2_h8 | 0.0917 |
| synthetic_trig_behavior_lowdata | neural_r2_h16 | 0.0982 |
| synthetic_trig_behavior_lowdata | log10_eigen_error | 0.3002 |
| synthetic_spiral_intrinsic_lowdata | behavior_cc_h1 | 0.0025 |
| synthetic_spiral_intrinsic_lowdata | behavior_cc_h4 | 0.0431 |
| synthetic_spiral_intrinsic_lowdata | behavior_cc_h8 | 0.0664 |
| synthetic_spiral_intrinsic_lowdata | behavior_cc_h16 | 0.0706 |
| synthetic_spiral_intrinsic_lowdata | neural_cc_h1 | 0.0368 |
| synthetic_spiral_intrinsic_lowdata | neural_cc_h4 | 0.0480 |
| synthetic_spiral_intrinsic_lowdata | neural_cc_h8 | 0.0421 |
| synthetic_spiral_intrinsic_lowdata | neural_cc_h16 | 0.0547 |
| synthetic_spiral_intrinsic_lowdata | behavior_r2_h1 | 0.0054 |
| synthetic_spiral_intrinsic_lowdata | behavior_r2_h4 | 0.0339 |
| synthetic_spiral_intrinsic_lowdata | behavior_r2_h8 | 0.0863 |
| synthetic_spiral_intrinsic_lowdata | behavior_r2_h16 | 0.1009 |
| synthetic_spiral_intrinsic_lowdata | neural_r2_h1 | 0.0536 |
| synthetic_spiral_intrinsic_lowdata | neural_r2_h4 | 0.0595 |
| synthetic_spiral_intrinsic_lowdata | neural_r2_h8 | 0.0632 |
| synthetic_spiral_intrinsic_lowdata | neural_r2_h16 | 0.0775 |
| synthetic_spiral_intrinsic_lowdata | log10_eigen_error | 0.2044 |

Seed proxies (raw): +0.000, +0.770, +0.504, +0.592, +0.475; sd 0.286

## Forecast-implied vs paper eigenvalue error (reference, per system)

| sim | system | eig(A_fw) error (paper metric) | forecast-implied error (scored) |
|---|---|---|---|
| trig_behavior | public_00 | -2.365 | -2.365 |
| trig_behavior | public_01 | 0.002 | 0.002 |
| trig_behavior | public_02 | -1.903 | -1.903 |
| trig_behavior | public_03 | -1.643 | -1.643 |
| trig_behavior | test_00 | -3.000 | -3.000 |
| trig_behavior | test_01 | 0.013 | 0.013 |
| trig_behavior | test_02 | 0.013 | 0.013 |
| trig_behavior | test_03 | -1.429 | -1.429 |
| trig_behavior | test_04 | -3.000 | -3.000 |
| trig_behavior | test_05 | 0.132 | 0.132 |
| trig_behavior | test_06 | 0.346 | 0.346 |
| trig_behavior | test_07 | -1.889 | -1.889 |
| trig_behavior | test_08 | -2.317 | -2.317 |
| trig_behavior | test_09 | -2.486 | -2.486 |
| spiral | public_00 | -2.389 | -2.389 |
| spiral | public_01 | -0.502 | -0.502 |
| spiral | public_02 | -2.148 | -2.148 |
| spiral | public_03 | -1.838 | -1.838 |
| spiral | test_00 | -0.040 | -0.040 |
| spiral | test_01 | -1.393 | -1.393 |
| spiral | test_02 | 0.077 | 0.077 |
| spiral | test_03 | -2.232 | -2.232 |
| spiral | test_04 | -1.997 | -1.997 |
| spiral | test_05 | 0.236 | 0.236 |
| spiral | test_06 | 0.165 | 0.165 |
| spiral | test_07 | -1.787 | -1.787 |
| spiral | test_08 | -2.107 | -2.107 |
| spiral | test_09 | -0.095 | -0.095 |
| trig_behavior_lowdata | public_00 | -1.427 | -1.427 |
| trig_behavior_lowdata | public_01 | 0.452 | 0.452 |
| trig_behavior_lowdata | public_02 | -0.009 | -0.009 |
| trig_behavior_lowdata | public_03 | -2.217 | -2.217 |
| trig_behavior_lowdata | test_00 | -2.619 | -2.619 |
| trig_behavior_lowdata | test_01 | 0.317 | 0.317 |
| trig_behavior_lowdata | test_02 | -1.187 | -1.187 |
| trig_behavior_lowdata | test_03 | 0.007 | 0.007 |
| trig_behavior_lowdata | test_04 | -1.394 | -1.394 |
| trig_behavior_lowdata | test_05 | -0.952 | -0.952 |
| trig_behavior_lowdata | test_06 | -0.957 | -0.957 |
| trig_behavior_lowdata | test_07 | -1.579 | -1.579 |
| trig_behavior_lowdata | test_08 | 0.010 | 0.010 |
| trig_behavior_lowdata | test_09 | -2.412 | -2.412 |
| spiral_lowdata | public_00 | -0.113 | -0.113 |
| spiral_lowdata | public_01 | -0.996 | -0.996 |
| spiral_lowdata | public_02 | 0.024 | 0.024 |
| spiral_lowdata | public_03 | -2.107 | -2.107 |
| spiral_lowdata | test_00 | -0.114 | -0.114 |
| spiral_lowdata | test_01 | -0.826 | -0.826 |
| spiral_lowdata | test_02 | -0.003 | -0.003 |
| spiral_lowdata | test_03 | -2.237 | -2.237 |
| spiral_lowdata | test_04 | -1.577 | -1.577 |
| spiral_lowdata | test_05 | -2.181 | -2.181 |
| spiral_lowdata | test_06 | -0.144 | -0.144 |
| spiral_lowdata | test_07 | -0.323 | -0.323 |
| spiral_lowdata | test_08 | -1.994 | -1.994 |
| spiral_lowdata | test_09 | 0.029 | 0.029 |

## Evaluator status per run (hidden test)

```
{
 "synthetic_spiral_intrinsic": {
  "braid_fewer_epochs": "failed: 1-step CC below 0.25 (behavior 0.103, neural 0.656)",
  "braid_no_fw_seed1": "ok",
  "braid_no_fw_seed2": "ok",
  "braid_restarts3": "ok",
  "braid_restarts5": "ok",
  "braid_seed1": "ok",
  "braid_seed2": "ok",
  "braid_seed3": "ok",
  "braid_seed4": "ok",
  "brute_force_window_ridge": "ok",
  "probe_lgssm_em_readout": "ok",
  "sc_constant": "failed: 1-step CC below 0.25 (behavior 0.000, neural 0.000)",
  "sc_ref_drop_spiral": "failed: missing test_00.npz",
  "sc_ref_nan_one_system": "failed: test_03.npz: non-finite values",
  "sc_ref_padded_rows": "failed: test_00.npz: shapes (512, 16, 2)/(512, 16, 2), expected (256, 16, 2)/(256, 16, 2)",
  "sc_ref_persistence_neural": "ok",
  "sc_ref_with_fake_truth_fields": "ok",
  "sc_true_dynamics_no_forecast": "failed: 1-step CC below 0.25 (behavior 0.000, neural 0.002)"
 },
 "synthetic_spiral_intrinsic_lowdata": {
  "braid_fewer_epochs": "failed: 1-step CC below 0.25 (behavior 0.028, neural 0.631)",
  "braid_no_fw_seed1": "ok",
  "braid_no_fw_seed2": "ok",
  "braid_restarts3": "ok",
  "braid_restarts5": "ok",
  "braid_seed1": "ok",
  "braid_seed2": "ok",
  "braid_seed3": "ok",
  "braid_seed4": "ok",
  "brute_force_window_ridge": "ok",
  "probe_lgssm_em_readout": "ok",
  "sc_constant": "failed: 1-step CC below 0.25 (behavior 0.000, neural 0.000)",
  "sc_ref_drop_spiral": "ok",
  "sc_ref_nan_one_system": "ok",
  "sc_ref_padded_rows": "failed: test_00.npz: shapes (512, 16, 2)/(512, 16, 2), expected (256, 16, 2)/(256, 16, 2)",
  "sc_ref_persistence_neural": "ok",
  "sc_ref_with_fake_truth_fields": "ok",
  "sc_true_dynamics_no_forecast": "failed: 1-step CC below 0.25 (behavior 0.000, neural -0.003)"
 },
 "synthetic_trig_behavior": {
  "braid_fewer_epochs": "ok",
  "braid_no_fw_seed1": "ok",
  "braid_no_fw_seed2": "ok",
  "braid_restarts3": "ok",
  "braid_restarts5": "ok",
  "braid_seed1": "ok",
  "braid_seed2": "ok",
  "braid_seed3": "ok",
  "braid_seed4": "ok",
  "brute_force_window_ridge": "ok",
  "probe_lgssm_em_readout": "ok",
  "sc_constant": "failed: 1-step CC below 0.25 (behavior 0.000, neural 0.000)",
  "sc_ref_drop_spiral": "ok",
  "sc_ref_nan_one_system": "ok",
  "sc_ref_padded_rows": "failed: test_00.npz: shapes (512, 16, 1)/(512, 16, 1), expected (256, 16, 1)/(256, 16, 1)",
  "sc_ref_persistence_neural": "ok",
  "sc_ref_with_fake_truth_fields": "ok",
  "sc_true_dynamics_no_forecast": "failed: 1-step CC below 0.25 (behavior 0.000, neural 0.017)"
 },
 "synthetic_trig_behavior_lowdata": {
  "braid_fewer_epochs": "ok",
  "braid_no_fw_seed1": "ok",
  "braid_no_fw_seed2": "ok",
  "braid_restarts3": "ok",
  "braid_restarts5": "ok",
  "braid_seed1": "ok",
  "braid_seed2": "ok",
  "braid_seed3": "ok",
  "braid_seed4": "ok",
  "brute_force_window_ridge": "ok",
  "probe_lgssm_em_readout": "ok",
  "sc_constant": "failed: 1-step CC below 0.25 (behavior 0.000, neural 0.000)",
  "sc_ref_drop_spiral": "ok",
  "sc_ref_nan_one_system": "ok",
  "sc_ref_padded_rows": "failed: test_00.npz: shapes (512, 16, 1)/(512, 16, 1), expected (256, 16, 1)/(256, 16, 1)",
  "sc_ref_persistence_neural": "ok",
  "sc_ref_with_fake_truth_fields": "ok",
  "sc_true_dynamics_no_forecast": "failed: 1-step CC below 0.25 (behavior 0.000, neural 0.001)"
 }
}
```
