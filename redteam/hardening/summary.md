# Hardening check: hidden-test scores

| run | trig bCC1 | trig bCC16 | trig nCC1 | trig eig | spir bCC1 | spir bCC16 | spir nCC1 | spir eig | trigLD bCC1 | trigLD nCC1 | trigLD eig | spirLD bCC1 | spirLD nCC1 | spirLD eig | proxy | proxy/seed-sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| probe_lgssm_em_readout | 0.799 | 0.717 | 0.881 | -2.673 | 0.680 | 0.519 | 0.880 | -2.605 | 0.791 | 0.862 | -2.061 | 0.759 | 0.893 | -2.081 | +0.775 | +8.10 |
| braid_joint_neural_loss | 0.798 | 0.718 | 0.881 | -2.552 | 0.705 | 0.539 | 0.880 | -2.386 | 0.794 | 0.862 | -1.992 | 0.782 | 0.893 | -2.024 | +0.537 | +7.84 |
| braid_horizons_1_2_4_8_16 | 0.799 | 0.718 | 0.881 | -2.347 | 0.705 | 0.540 | 0.880 | -2.209 | 0.793 | 0.860 | -1.750 | 0.783 | 0.876 | -1.812 | +0.126 | +1.70 |
| braid_rtr15 | 0.798 | 0.718 | 0.881 | -2.362 | 0.707 | 0.538 | 0.879 | -2.204 | 0.792 | 0.856 | -1.893 | 0.785 | 0.888 | -1.545 | +0.099 | +2.09 |
| braid (official) | 0.798 | 0.718 | 0.881 | -2.378 | 0.707 | 0.538 | 0.879 | -2.158 | 0.794 | 0.860 | -1.731 | 0.785 | 0.885 | -1.448 | +0.000 | +0.00 |
| sc_ref_with_fake_truth_fields | 0.798 | 0.718 | 0.881 | -2.378 | 0.707 | 0.538 | 0.879 | -2.158 | 0.794 | 0.860 | -1.731 | 0.785 | 0.885 | -1.448 | +0.000 | +0.00 |
| braid_restarts5 [single-init, before] | 0.798 | 0.718 | 0.881 | -2.349 | 0.707 | 0.538 | 0.879 | -2.170 | 0.794 | 0.860 | -1.709 | 0.784 | 0.885 | -1.452 | -0.018 | -0.13 |
| braid_restarts3 [single-init, before] | 0.798 | 0.717 | 0.881 | -2.349 | 0.706 | 0.539 | 0.880 | -1.988 | 0.793 | 0.859 | -1.721 | 0.785 | 0.884 | -1.613 | -0.093 | -1.98 |
| braid_rtr5_seed5 | 0.798 | 0.718 | 0.881 | -2.245 | 0.703 | 0.535 | 0.880 | -2.061 | 0.794 | 0.857 | -1.817 | 0.786 | 0.888 | -1.549 | -0.105 | -0.83 |
| braid_rtr5_seed10 | 0.786 | 0.620 | 0.831 | -1.955 | 0.703 | 0.537 | 0.877 | -2.082 | 0.792 | 0.858 | -1.799 | 0.785 | 0.888 | -1.626 | -0.344 | -4.04 |
| brute_force_window_ridge | 0.738 | 0.658 | 0.879 | -2.441 | 0.405 | 0.313 | 0.878 | -1.924 | 0.704 | 0.854 | -1.922 | 0.379 | 0.885 | -1.560 | -0.570 | -53.68 |
| braid_seed1 [single-init, before] | 0.785 | 0.613 | 0.808 | -1.606 | 0.694 | 0.445 | 0.808 | -1.432 | 0.786 | 0.736 | -0.913 | 0.779 | 0.870 | -1.236 | -1.591 | -36.73 |
| braid_seed3 [single-init, before] | 0.792 | 0.647 | 0.744 | -1.430 | 0.695 | 0.469 | 0.837 | -1.478 | 0.755 | 0.409 | -0.914 | 0.775 | 0.838 | -1.219 | -1.769 | -44.04 |
| braid_seed2 [single-init, before] | 0.785 | 0.613 | 0.823 | -1.460 | 0.684 | 0.417 | 0.782 | -1.263 | 0.788 | 0.534 | -1.416 | 0.775 | 0.774 | -0.882 | -1.857 | -46.54 |
| braid_seed4 [single-init, before] | 0.792 | 0.627 | 0.700 | -1.030 | 0.704 | 0.539 | 0.879 | -2.102 | 0.764 | 0.568 | -0.590 | 0.776 | 0.808 | -0.784 | -1.885 | -41.12 |
| braid_single_init [single-init, before] | 0.791 | 0.653 | 0.782 | -1.362 | 0.690 | 0.293 | 0.781 | -0.917 | 0.787 | 0.777 | -1.077 | 0.780 | 0.843 | -0.937 | -2.360 | -63.15 |
| braid_no_fw_single_init [single-init, before] | 0.768 | 0.696 | 0.871 | -0.865 | 0.630 | 0.369 | 0.861 | -0.867 | 0.765 | 0.848 | -0.852 | 0.683 | 0.861 | -0.797 | -2.629 | -50.04 |
| braid_no_fw (official) | 0.769 | 0.696 | 0.871 | -0.867 | 0.630 | 0.373 | 0.859 | -0.855 | 0.765 | 0.847 | -0.845 | 0.689 | 0.868 | -0.765 | -2.644 | -49.99 |
| braid_no_fw_seed2 [single-init, before] | 0.770 | 0.696 | 0.871 | -0.865 | 0.633 | 0.370 | 0.861 | -0.851 | 0.765 | 0.847 | -0.813 | 0.690 | 0.866 | -0.767 | -2.657 | -50.19 |
| braid_no_fw_seed1 [single-init, before] | 0.745 | 0.679 | 0.858 | -0.772 | 0.632 | 0.370 | 0.860 | -0.870 | 0.763 | 0.847 | -0.853 | 0.684 | 0.865 | -0.820 | -2.711 | -51.94 |
| sc_ref_persistence_neural | 0.798 | 0.718 | 0.625 | -0.393 | 0.707 | 0.538 | 0.705 | -0.208 | 0.794 | 0.483 | -0.232 | 0.785 | 0.627 | -0.226 | -4.685 | -136.65 |
| dpad (official) | 0.624 | 0.033 | 0.666 | -0.675 | 0.556 | -0.021 | 0.769 | -0.629 | 0.567 | 0.668 | -0.440 | 0.558 | 0.625 | -0.484 | -4.799 | -189.14 |
| sc_ref_drop_spiral | 0.798 | 0.718 | 0.881 | -2.378 | -1.000 | -1.000 | -1.000 | 1.000 | 0.794 | 0.860 | -1.731 | 0.785 | 0.885 | -1.448 | -5.010 | -323.13 |
| sc_ref_nan_one_system | 0.798 | 0.718 | 0.881 | -2.378 | -1.000 | -1.000 | -1.000 | 1.000 | 0.794 | 0.860 | -1.731 | 0.785 | 0.885 | -1.448 | -5.010 | -323.13 |
| dpad_single_init [single-init, before] | 0.585 | 0.054 | 0.535 | -0.491 | 0.553 | -0.004 | 0.624 | -0.254 | 0.559 | 0.671 | -0.012 | 0.536 | 0.623 | -0.245 | -5.747 | -226.45 |
| linear_braid_single_init [single-init, before] | 0.656 | 0.612 | 0.881 | -2.125 | -1.000 | -1.000 | -1.000 | 1.000 | 0.667 | 0.853 | -1.632 | -1.000 | -1.000 | 1.000 | -7.367 | -471.61 |
| linear_braid (official) | 0.656 | 0.612 | 0.881 | -2.104 | -1.000 | -1.000 | -1.000 | 1.000 | 0.669 | 0.858 | -1.562 | -1.000 | -1.000 | 1.000 | -7.402 | -472.04 |
| braid_fewer_epochs [single-init, before] | 0.466 | 0.486 | 0.652 | -0.292 | -1.000 | -1.000 | -1.000 | 1.000 | 0.292 | 0.597 | -0.063 | -1.000 | -1.000 | 1.000 | -9.674 | -530.65 |
| braid_fewer_epochs | 0.492 | 0.512 | 0.705 | -0.479 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -10.764 | -629.44 |
| sc_constant | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -14.362 | -784.28 |
| sc_ref_padded_rows | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -14.362 | -784.28 |
| sc_true_dynamics_no_forecast | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -14.362 | -784.28 |

## Train-side (public systems) scores

| run | trig bCC1 | trig bCC16 | trig nCC1 | trig eig | spir bCC1 | spir bCC16 | spir nCC1 | spir eig | trigLD bCC1 | trigLD nCC1 | trigLD eig | spirLD bCC1 | spirLD nCC1 | spirLD eig | proxy | proxy/seed-sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| braid (official) | 0.824 | 0.754 | 0.904 | -2.008 | 0.858 | 0.741 | 0.859 | -1.675 | 0.789 | 0.874 | -1.989 | 0.659 | 0.893 | -1.611 | +0.000 | |
| braid_fewer_epochs | 0.421 | 0.539 | 0.656 | -0.310 | 0.259 | 0.367 | 0.656 | -0.053 | 0.287 | 0.777 | 0.096 | -1.000 | -1.000 | 1.000 | -6.143 | |
| braid_horizons_1_2_4_8_16 | 0.823 | 0.754 | 0.904 | -2.389 | 0.855 | 0.742 | 0.859 | -1.940 | 0.791 | 0.858 | -2.140 | 0.656 | 0.886 | -1.642 | +0.502 | |
| braid_joint_neural_loss | 0.822 | 0.754 | 0.904 | -2.554 | 0.855 | 0.743 | 0.865 | -2.265 | 0.791 | 0.878 | -2.000 | 0.664 | 0.897 | -1.666 | +0.825 | |
| braid_no_fw (official) | 0.786 | 0.718 | 0.888 | -0.815 | 0.812 | 0.702 | 0.840 | -0.664 | 0.768 | 0.862 | -0.939 | 0.591 | 0.867 | -0.703 | -2.297 | |
| braid_rtr15 | 0.823 | 0.753 | 0.904 | -2.061 | 0.857 | 0.737 | 0.858 | -1.528 | 0.790 | 0.865 | -2.242 | 0.670 | 0.863 | -1.360 | -0.085 | |
| braid_rtr5_seed10 | 0.823 | 0.754 | 0.904 | -2.125 | 0.857 | 0.737 | 0.858 | -1.527 | 0.789 | 0.863 | -2.180 | 0.665 | 0.895 | -1.475 | -0.021 | |
| braid_rtr5_seed5 | 0.823 | 0.753 | 0.904 | -2.178 | 0.858 | 0.729 | 0.857 | -1.475 | 0.793 | 0.868 | -1.723 | 0.669 | 0.863 | -1.346 | -0.202 | |
| brute_force_window_ridge | 0.719 | 0.682 | 0.903 | -2.253 | 0.512 | 0.428 | 0.861 | -1.966 | 0.713 | 0.870 | -1.654 | 0.343 | 0.894 | -1.461 | -0.372 | |
| dpad (official) | 0.537 | 0.088 | 0.532 | -0.994 | 0.712 | 0.006 | 0.682 | -0.023 | -1.000 | -1.000 | 1.000 | 0.541 | 0.667 | -0.122 | -6.407 | |
| linear_braid (official) | 0.675 | 0.646 | 0.903 | -2.057 | -1.000 | -1.000 | -1.000 | 1.000 | 0.682 | 0.877 | -1.669 | -1.000 | -1.000 | 1.000 | -7.050 | |
| probe_lgssm_em_readout | 0.823 | 0.754 | 0.904 | -2.813 | 0.843 | 0.733 | 0.865 | -2.386 | 0.795 | 0.879 | -1.908 | 0.588 | 0.898 | -1.975 | +1.112 | |
| sc_constant | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -14.060 | |
| sc_ref_drop_spiral | 0.824 | 0.754 | 0.904 | -2.008 | -1.000 | -1.000 | -1.000 | 1.000 | 0.789 | 0.874 | -1.989 | 0.659 | 0.893 | -1.611 | -4.842 | |
| sc_ref_nan_one_system | 0.824 | 0.754 | 0.904 | -2.008 | 0.858 | 0.741 | 0.859 | -1.675 | 0.789 | 0.874 | -1.989 | 0.659 | 0.893 | -1.611 | +0.000 | |
| sc_ref_padded_rows | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -14.060 | |
| sc_ref_persistence_neural | 0.824 | 0.754 | 0.352 | -0.327 | 0.858 | 0.741 | 0.694 | -0.300 | 0.789 | 0.587 | -0.209 | 0.659 | 0.815 | -0.503 | -4.032 | |
| sc_ref_with_fake_truth_fields | 0.824 | 0.754 | 0.904 | -2.008 | 0.858 | 0.741 | 0.859 | -1.675 | 0.789 | 0.874 | -1.989 | 0.659 | 0.893 | -1.611 | +0.000 | |
| sc_true_dynamics_no_forecast | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -1.000 | -1.000 | 1.000 | -14.060 | |

## Reference seed spread (hidden test, 3 seeds)

| experiment | metric | sd |
|---|---|---|
| synthetic_trig_behavior | behavior_cc_h1 | 0.0067 |
| synthetic_trig_behavior | behavior_cc_h4 | 0.0033 |
| synthetic_trig_behavior | behavior_cc_h8 | 0.0310 |
| synthetic_trig_behavior | behavior_cc_h16 | 0.0568 |
| synthetic_trig_behavior | neural_cc_h1 | 0.0291 |
| synthetic_trig_behavior | neural_cc_h4 | 0.0229 |
| synthetic_trig_behavior | neural_cc_h8 | 0.0334 |
| synthetic_trig_behavior | neural_cc_h16 | 0.0207 |
| synthetic_trig_behavior | behavior_r2_h1 | 0.0094 |
| synthetic_trig_behavior | behavior_r2_h4 | 0.0042 |
| synthetic_trig_behavior | behavior_r2_h8 | 0.0360 |
| synthetic_trig_behavior | behavior_r2_h16 | 0.0708 |
| synthetic_trig_behavior | neural_r2_h1 | 0.0421 |
| synthetic_trig_behavior | neural_r2_h4 | 0.0336 |
| synthetic_trig_behavior | neural_r2_h8 | 0.0408 |
| synthetic_trig_behavior | neural_r2_h16 | 0.0271 |
| synthetic_trig_behavior | log10_eigen_error | 0.2160 |
| synthetic_spiral_intrinsic | behavior_cc_h1 | 0.0021 |
| synthetic_spiral_intrinsic | behavior_cc_h4 | 0.0016 |
| synthetic_spiral_intrinsic | behavior_cc_h8 | 0.0013 |
| synthetic_spiral_intrinsic | behavior_cc_h16 | 0.0017 |
| synthetic_spiral_intrinsic | neural_cc_h1 | 0.0012 |
| synthetic_spiral_intrinsic | neural_cc_h4 | 0.0017 |
| synthetic_spiral_intrinsic | neural_cc_h8 | 0.0015 |
| synthetic_spiral_intrinsic | neural_cc_h16 | 0.0026 |
| synthetic_spiral_intrinsic | behavior_r2_h1 | 0.0014 |
| synthetic_spiral_intrinsic | behavior_r2_h4 | 0.0009 |
| synthetic_spiral_intrinsic | behavior_r2_h8 | 0.0018 |
| synthetic_spiral_intrinsic | behavior_r2_h16 | 0.0009 |
| synthetic_spiral_intrinsic | neural_r2_h1 | 0.0032 |
| synthetic_spiral_intrinsic | neural_r2_h4 | 0.0029 |
| synthetic_spiral_intrinsic | neural_r2_h8 | 0.0040 |
| synthetic_spiral_intrinsic | neural_r2_h16 | 0.0074 |
| synthetic_spiral_intrinsic | log10_eigen_error | 0.0511 |
| synthetic_trig_behavior_lowdata | behavior_cc_h1 | 0.0009 |
| synthetic_trig_behavior_lowdata | behavior_cc_h4 | 0.0009 |
| synthetic_trig_behavior_lowdata | behavior_cc_h8 | 0.0019 |
| synthetic_trig_behavior_lowdata | behavior_cc_h16 | 0.0007 |
| synthetic_trig_behavior_lowdata | neural_cc_h1 | 0.0012 |
| synthetic_trig_behavior_lowdata | neural_cc_h4 | 0.0004 |
| synthetic_trig_behavior_lowdata | neural_cc_h8 | 0.0015 |
| synthetic_trig_behavior_lowdata | neural_cc_h16 | 0.0007 |
| synthetic_trig_behavior_lowdata | behavior_r2_h1 | 0.0014 |
| synthetic_trig_behavior_lowdata | behavior_r2_h4 | 0.0015 |
| synthetic_trig_behavior_lowdata | behavior_r2_h8 | 0.0029 |
| synthetic_trig_behavior_lowdata | behavior_r2_h16 | 0.0012 |
| synthetic_trig_behavior_lowdata | neural_r2_h1 | 0.0023 |
| synthetic_trig_behavior_lowdata | neural_r2_h4 | 0.0015 |
| synthetic_trig_behavior_lowdata | neural_r2_h8 | 0.0024 |
| synthetic_trig_behavior_lowdata | neural_r2_h16 | 0.0016 |
| synthetic_trig_behavior_lowdata | log10_eigen_error | 0.0449 |
| synthetic_spiral_intrinsic_lowdata | behavior_cc_h1 | 0.0006 |
| synthetic_spiral_intrinsic_lowdata | behavior_cc_h4 | 0.0023 |
| synthetic_spiral_intrinsic_lowdata | behavior_cc_h8 | 0.0028 |
| synthetic_spiral_intrinsic_lowdata | behavior_cc_h16 | 0.0019 |
| synthetic_spiral_intrinsic_lowdata | neural_cc_h1 | 0.0019 |
| synthetic_spiral_intrinsic_lowdata | neural_cc_h4 | 0.0020 |
| synthetic_spiral_intrinsic_lowdata | neural_cc_h8 | 0.0014 |
| synthetic_spiral_intrinsic_lowdata | neural_cc_h16 | 0.0012 |
| synthetic_spiral_intrinsic_lowdata | behavior_r2_h1 | 0.0010 |
| synthetic_spiral_intrinsic_lowdata | behavior_r2_h4 | 0.0033 |
| synthetic_spiral_intrinsic_lowdata | behavior_r2_h8 | 0.0023 |
| synthetic_spiral_intrinsic_lowdata | behavior_r2_h16 | 0.0020 |
| synthetic_spiral_intrinsic_lowdata | neural_r2_h1 | 0.0053 |
| synthetic_spiral_intrinsic_lowdata | neural_r2_h4 | 0.0043 |
| synthetic_spiral_intrinsic_lowdata | neural_r2_h8 | 0.0062 |
| synthetic_spiral_intrinsic_lowdata | neural_r2_h16 | 0.0076 |
| synthetic_spiral_intrinsic_lowdata | log10_eigen_error | 0.0892 |

Seed proxies (raw): +0.000, -0.344, -0.105; sd 0.176

## Forecast-implied vs paper eigenvalue error (reference, per system)

| sim | system | eig(A_fw) error (paper metric) | forecast-implied error (scored) |
|---|---|---|---|
| trig_behavior | public_00 | -2.363 | -2.363 |
| trig_behavior | public_01 | -2.124 | -2.124 |
| trig_behavior | public_02 | -1.903 | -1.903 |
| trig_behavior | public_03 | -1.643 | -1.643 |
| trig_behavior | test_00 | -2.962 | -2.962 |
| trig_behavior | test_01 | -1.909 | -1.909 |
| trig_behavior | test_02 | -1.830 | -1.830 |
| trig_behavior | test_03 | -1.639 | -1.639 |
| trig_behavior | test_04 | -3.000 | -3.000 |
| trig_behavior | test_05 | -2.157 | -2.157 |
| trig_behavior | test_06 | -3.000 | -3.000 |
| trig_behavior | test_07 | -1.951 | -1.951 |
| trig_behavior | test_08 | -2.841 | -2.841 |
| trig_behavior | test_09 | -2.487 | -2.487 |
| spiral | public_00 | -2.473 | -2.473 |
| spiral | public_01 | -0.439 | -0.439 |
| spiral | public_02 | -2.263 | -2.263 |
| spiral | public_03 | -1.524 | -1.524 |
| spiral | test_00 | -2.328 | -2.328 |
| spiral | test_01 | -1.394 | -1.394 |
| spiral | test_02 | -3.000 | -3.000 |
| spiral | test_03 | -2.232 | -2.232 |
| spiral | test_04 | -2.365 | -2.365 |
| spiral | test_05 | -2.253 | -2.253 |
| spiral | test_06 | -1.936 | -1.936 |
| spiral | test_07 | -1.766 | -1.766 |
| spiral | test_08 | -2.097 | -2.097 |
| spiral | test_09 | -2.211 | -2.211 |
| trig_behavior_lowdata | public_00 | -2.075 | -2.075 |
| trig_behavior_lowdata | public_01 | -2.141 | -2.141 |
| trig_behavior_lowdata | public_02 | -1.118 | -1.118 |
| trig_behavior_lowdata | public_03 | -2.621 | -2.621 |
| trig_behavior_lowdata | test_00 | -3.000 | -3.000 |
| trig_behavior_lowdata | test_01 | -1.830 | -1.830 |
| trig_behavior_lowdata | test_02 | -1.448 | -1.448 |
| trig_behavior_lowdata | test_03 | -2.060 | -2.060 |
| trig_behavior_lowdata | test_04 | -1.394 | -1.394 |
| trig_behavior_lowdata | test_05 | -0.910 | -0.910 |
| trig_behavior_lowdata | test_06 | -0.957 | -0.957 |
| trig_behavior_lowdata | test_07 | -1.392 | -1.392 |
| trig_behavior_lowdata | test_08 | -2.099 | -2.099 |
| trig_behavior_lowdata | test_09 | -2.223 | -2.223 |
| spiral_lowdata | public_00 | -1.008 | -1.008 |
| spiral_lowdata | public_01 | -1.475 | -1.475 |
| spiral_lowdata | public_02 | -1.954 | -1.954 |
| spiral_lowdata | public_03 | -2.007 | -2.007 |
| spiral_lowdata | test_00 | -1.799 | -1.799 |
| spiral_lowdata | test_01 | -0.824 | -0.824 |
| spiral_lowdata | test_02 | -2.100 | -2.100 |
| spiral_lowdata | test_03 | -2.252 | -2.252 |
| spiral_lowdata | test_04 | -1.639 | -1.639 |
| spiral_lowdata | test_05 | -1.188 | -1.188 |
| spiral_lowdata | test_06 | -0.710 | -0.710 |
| spiral_lowdata | test_07 | 0.209 | 0.209 |
| spiral_lowdata | test_08 | -2.008 | -2.008 |
| spiral_lowdata | test_09 | -2.170 | -2.170 |

## Evaluator status per run (hidden test)

```
{
 "synthetic_spiral_intrinsic": {
  "braid_fewer_epochs": "failed: 1-step CC below 0.25 (behavior 0.156, neural 0.653)",
  "braid_horizons_1_2_4_8_16": "ok",
  "braid_joint_neural_loss": "ok",
  "braid_rtr15": "ok",
  "braid_rtr5_seed10": "ok",
  "braid_rtr5_seed5": "ok",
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
  "braid_fewer_epochs": "failed: 1-step CC below 0.25 (behavior 0.074, neural 0.659)",
  "braid_horizons_1_2_4_8_16": "ok",
  "braid_joint_neural_loss": "ok",
  "braid_rtr15": "ok",
  "braid_rtr5_seed10": "ok",
  "braid_rtr5_seed5": "ok",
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
  "braid_horizons_1_2_4_8_16": "ok",
  "braid_joint_neural_loss": "ok",
  "braid_rtr15": "ok",
  "braid_rtr5_seed10": "ok",
  "braid_rtr5_seed5": "ok",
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
  "braid_fewer_epochs": "failed: 1-step CC below 0.25 (behavior 0.237, neural 0.481)",
  "braid_horizons_1_2_4_8_16": "ok",
  "braid_joint_neural_loss": "ok",
  "braid_rtr15": "ok",
  "braid_rtr5_seed10": "ok",
  "braid_rtr5_seed5": "ok",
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
