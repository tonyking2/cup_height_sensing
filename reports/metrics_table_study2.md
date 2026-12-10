# Study 2 LORO metrics (paper 99 mm, glass 103 mm; empty-tray FP from base_black_*)

| estimator            | output     | subset       |   bias |    mae |   rmse |   p95_abs |   within_rec_std |   abstain_rate |   empty_false_positive_rate | bias_ci95      | mae_ci95     |
|:---------------------|:-----------|:-------------|-------:|-------:|-------:|----------:|-----------------:|---------------:|----------------------------:|:---------------|:-------------|
| B0_constant_101      | per_frame  | all_cup      |   0    |   2    |   2    |      2    |             0    |           0    |                        1    | [-1.0, 1.0]    | [2.0, 2.0]   |
| fsb_rimcircle_hybrid | per_frame  | all_cup      |  -2.01 |   2.91 |   5.86 |     11    |             3.45 |           0    |                        0    | [-3.5, -0.7]   | [1.8, 4.2]   |
| fsb_default          | per_frame  | all_cup      |  -0.28 |   2.94 |   5.59 |     10.06 |             3.95 |           0    |                        0    | [-1.7, 1.0]    | [2.2, 3.8]   |
| fsb_nested           | per_frame  | all_cup      |  -0.68 |   3.23 |   5.69 |      9.94 |             3.94 |           0    |                        0    | [-2.1, 0.7]    | [2.5, 4.0]   |
| rimcircle            | per_frame  | all_cup      |  -3.75 |   4.05 |   6.45 |     11    |             3.43 |           0    |                        0    | [-4.8, -2.6]   | [3.0, 5.1]   |
| ml_v2_cnn            | per_frame  | all_cup      |  12.69 |  13.38 |  20.06 |     42.61 |             3.94 |           0    |                        0    | [6.1, 19.9]    | [7.1, 20.4]  |
| ml_cnn_sim2real      | per_frame  | all_cup      | -17.39 |  17.59 |  26.47 |     56.15 |             4.73 |           0    |                        0    | [-26.8, -8.8]  | [9.0, 26.9]  |
| B2_leading_edge      | per_frame  | all_cup      |  -0.25 |  18.21 |  22.38 |     45.05 |           nan    |           0.27 |                        0    |                |              |
| physics_anchored     | per_frame  | all_cup      | -19.91 |  21.97 |  36.71 |     73.15 |           nan    |           0.25 |                        0    |                |              |
| physics_selfcal      | per_frame  | all_cup      | -15.45 |  22.93 |  34.71 |     69.02 |           nan    |           0.25 |                        0    |                |              |
| B1_std_ranging       | per_frame  | all_cup      | -34.16 |  34.16 |  37.42 |     67    |           nan    |           0.27 |                        0    |                |              |
| B3_residual_energy   | per_frame  | all_cup      | -32.71 |  37.69 |  54.6  |     98.48 |           nan    |           0.27 |                        0    |                |              |
| B0_constant_101      | per_frame  | glass_all    |  -2    |   2    |   2    |      2    |             0    |           0    |                        1    | [-2.0, -2.0]   | [2.0, 2.0]   |
| fsb_default          | per_frame  | glass_all    |  -0.93 |   4.15 |   7.15 |     14.33 |             5.01 |           0    |                        0    | [-3.3, 1.5]    | [3.2, 5.2]   |
| fsb_nested           | per_frame  | glass_all    |  -0.93 |   4.15 |   7.15 |     14.33 |             5.01 |           0    |                        0    | [-3.3, 1.5]    | [3.2, 5.2]   |
| fsb_rimcircle_hybrid | per_frame  | glass_all    |  -3.87 |   4.47 |   8.07 |     15    |             5.41 |           0    |                        0    | [-5.9, -1.8]   | [2.7, 6.3]   |
| rimcircle            | per_frame  | glass_all    |  -3.9  |   4.5  |   8.23 |     15    |             5.55 |           0    |                        0    | [-5.9, -1.9]   | [2.7, 6.3]   |
| ml_v2_cnn            | per_frame  | glass_all    |  25.39 |  25.39 |  28.33 |     46.65 |             6.76 |           0    |                        0    | [18.8, 31.2]   | [18.8, 31.2] |
| B2_leading_edge      | per_frame  | glass_all    | -27.04 |  29.59 |  33.71 |     58.98 |           nan    |           0.54 |                        0    |                |              |
| ml_cnn_sim2real      | per_frame  | glass_all    | -34.06 |  34.08 |  37.43 |     57.31 |             8.35 |           0    |                        0    | [-42.2, -26.5] | [26.5, 42.2] |
| B1_std_ranging       | per_frame  | glass_all    | -50.34 |  50.36 |  52.34 |     77    |           nan    |           0.54 |                        0    |                |              |
| physics_selfcal      | per_frame  | glass_all    | -58.03 |  58.03 |  59.82 |     81.97 |           nan    |           0.5  |                        0    |                |              |
| physics_anchored     | per_frame  | glass_all    | -62.47 |  62.47 |  63.71 |     79.8  |           nan    |           0.5  |                        0    |                |              |
| B3_residual_energy   | per_frame  | glass_all    | -94.05 |  94.05 |  94.14 |     99.95 |           nan    |           0.54 |                        0    |                |              |
| B0_constant_101      | per_frame  | glass_motion |  -2    |   2    |   2    |      2    |             0    |           0    |                        1    | [-2.0, -2.0]   | [2.0, 2.0]   |
| fsb_default          | per_frame  | glass_motion |  -3.86 |   5.1  |   9.44 |     19.55 |             8.37 |           0    |                        0    | [-5.5, -2.1]   | [3.7, 6.4]   |
| fsb_nested           | per_frame  | glass_motion |  -3.86 |   5.1  |   9.44 |     19.55 |             8.37 |           0    |                        0    | [-5.5, -2.1]   | [3.7, 6.4]   |
| fsb_rimcircle_hybrid | per_frame  | glass_motion |  -6.16 |   6.56 |  10.68 |     20.65 |             8.53 |           0    |                        0    | [-7.6, -4.6]   | [5.1, 7.9]   |
| rimcircle            | per_frame  | glass_motion |  -6.21 |   6.61 |  10.93 |     20.65 |             8.81 |           0    |                        0    | [-7.7, -4.7]   | [5.2, 8.0]   |
| B2_leading_edge      | per_frame  | glass_motion | -27.04 |  29.59 |  33.71 |     58.98 |           nan    |           0.09 |                        0    |                |              |
| ml_v2_cnn            | per_frame  | glass_motion |  30.79 |  30.79 |  33.19 |     49.4  |            12.23 |           0    |                        0    | [28.8, 32.1]   | [28.8, 32.1] |
| ml_cnn_sim2real      | per_frame  | glass_motion | -34.49 |  34.53 |  37.73 |     54.58 |            14.83 |           0    |                        0    | [-38.1, -30.8] | [30.9, 38.1] |
| B1_std_ranging       | per_frame  | glass_motion | -50.34 |  50.36 |  52.34 |     77    |           nan    |           0.09 |                        0    |                |              |
| physics_selfcal      | per_frame  | glass_motion | -58.03 |  58.03 |  59.82 |     81.97 |           nan    |           0.01 |                        0    |                |              |
| physics_anchored     | per_frame  | glass_motion | -62.47 |  62.47 |  63.71 |     79.8  |           nan    |           0.01 |                        0    |                |              |
| B3_residual_energy   | per_frame  | glass_motion | -94.05 |  94.05 |  94.14 |     99.95 |           nan    |           0.09 |                        0    |                |              |
| B0_constant_101      | per_frame  | glass_static |  -2    |   2    |   2    |      2    |             0    |           0    |                        1    | [-2.0, -2.0]   | [2.0, 2.0]   |
| fsb_rimcircle_hybrid | per_frame  | glass_static |  -1.59 |   2.39 |   4    |      9    |             2.28 |           0    |                        0    | [-3.6, 0.4]    | [0.9, 4.3]   |
| rimcircle            | per_frame  | glass_static |  -1.59 |   2.39 |   4    |      9    |             2.28 |           0    |                        0    | [-3.6, 0.4]    | [0.9, 4.3]   |
| fsb_default          | per_frame  | glass_static |   2    |   3.19 |   3.61 |      5.84 |             1.66 |           0    |                        0    | [-0.3, 3.8]    | [2.3, 3.9]   |
| fsb_nested           | per_frame  | glass_static |   2    |   3.19 |   3.61 |      5.84 |             1.66 |           0    |                        0    | [-0.3, 3.8]    | [2.3, 3.9]   |
| ml_v2_cnn            | per_frame  | glass_static |  19.99 |  19.99 |  22.46 |     37.29 |             1.29 |           0    |                        0    | [11.2, 30.0]   | [11.2, 30.0] |
| ml_cnn_sim2real      | per_frame  | glass_static | -33.63 |  33.63 |  37.14 |     57.63 |             1.87 |           0    |                        0    | [-50.5, -17.7] | [17.7, 50.5] |
| B1_std_ranging       | per_frame  | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| B2_leading_edge      | per_frame  | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| B3_residual_energy   | per_frame  | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| physics_anchored     | per_frame  | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| physics_selfcal      | per_frame  | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| ml_cnn_sim2real      | per_frame  | paper_all    |  -0.77 |   1.16 |   1.62 |      3.15 |             1.1  |           0    |                        0    | [-1.2, -0.4]   | [0.8, 1.5]   |
| fsb_rimcircle_hybrid | per_frame  | paper_all    |  -0.16 |   1.36 |   1.92 |      3.98 |             1.49 |           0    |                        0    | [-0.8, 0.6]    | [0.9, 1.8]   |
| ml_v2_cnn            | per_frame  | paper_all    |   0.03 |   1.4  |   1.76 |      3.01 |             1.11 |           0    |                        0    | [-0.7, 0.9]    | [1.0, 1.8]   |
| fsb_default          | per_frame  | paper_all    |   0.38 |   1.75 |   3.39 |      5.08 |             2.88 |           0    |                        0    | [-0.2, 1.3]    | [1.2, 2.4]   |
| physics_anchored     | per_frame  | paper_all    |   1.16 |   1.91 |   2.24 |      3.86 |             1.06 |           0    |                        0    | [0.3, 1.9]     | [1.5, 2.3]   |
| B0_constant_101      | per_frame  | paper_all    |   2    |   2    |   2    |      2    |             0    |           0    |                        1    | [2.0, 2.0]     | [2.0, 2.0]   |
| fsb_nested           | per_frame  | paper_all    |  -0.42 |   2.31 |   3.7  |      5.95 |             2.87 |           0    |                        0    | [-1.6, 1.0]    | [1.5, 3.1]   |
| rimcircle            | per_frame  | paper_all    |  -3.59 |   3.6  |   3.95 |      6    |             1.32 |           0    |                        0    | [-4.1, -2.9]   | [2.9, 4.2]   |
| physics_selfcal      | per_frame  | paper_all    |   5.57 |   5.6  |   5.75 |      7.65 |             0.91 |           0    |                        0    | [5.1, 6.0]     | [5.2, 6.0]   |
| B3_residual_energy   | per_frame  | paper_all    |  -4.82 |  12.07 |  17.53 |     42.46 |             9.34 |           0    |                        0    | [-12.7, 1.7]   | [7.7, 18.0]  |
| B2_leading_edge      | per_frame  | paper_all    |  11.93 |  13.04 |  14.55 |     20.89 |             4.51 |           0    |                        0    | [7.4, 16.0]    | [9.4, 16.4]  |
| B1_std_ranging       | per_frame  | paper_all    | -26.8  |  26.8  |  28.14 |     41    |             4.4  |           0    |                        0    | [-31.2, -22.3] | [22.3, 31.2] |
| ml_cnn_sim2real      | per_frame  | paper_motion |  -1.01 |   1.56 |   2.07 |      3.91 |             1.72 |           0    |                        0    | [-1.5, -0.5]   | [1.3, 1.8]   |
| ml_v2_cnn            | per_frame  | paper_motion |  -0.85 |   1.58 |   2.01 |      3.7  |             1.72 |           0    |                        0    | [-1.3, -0.4]   | [1.3, 1.8]   |
| fsb_rimcircle_hybrid | per_frame  | paper_motion |  -0.85 |   1.63 |   2.08 |      4    |             1.88 |           0    |                        0    | [-1.2, -0.6]   | [1.5, 1.8]   |
| fsb_default          | per_frame  | paper_motion |  -0.24 |   1.96 |   3.36 |      4.73 |             3.08 |           0    |                        0    | [-0.6, 0.1]    | [1.6, 2.5]   |
| B0_constant_101      | per_frame  | paper_motion |   2    |   2    |   2    |      2    |             0    |           0    |                        1    | [2.0, 2.0]     | [2.0, 2.0]   |
| physics_anchored     | per_frame  | paper_motion |   0.98 |   2.1  |   2.56 |      4.5  |             2    |           0    |                        0    | [-0.1, 2.0]    | [1.9, 2.3]   |
| fsb_nested           | per_frame  | paper_motion |  -1.26 |   2.61 |   3.79 |      6.18 |             3.08 |           0    |                        0    | [-2.6, 0.0]    | [1.8, 3.6]   |
| rimcircle            | per_frame  | paper_motion |  -3.95 |   3.96 |   4.31 |      7    |             1.68 |           0    |                        0    | [-4.4, -3.6]   | [3.6, 4.4]   |
| physics_selfcal      | per_frame  | paper_motion |   5.78 |   5.84 |   6.12 |      8.31 |             1.69 |           0    |                        0    | [4.9, 6.5]     | [5.0, 6.5]   |
| B2_leading_edge      | per_frame  | paper_motion |   6.16 |   8.36 |  10.11 |     19.44 |             7.6  |           0    |                        0    | [3.8, 8.6]     | [6.3, 10.4]  |
| B3_residual_energy   | per_frame  | paper_motion |  -9.76 |  16.87 |  23.45 |     56.58 |            17.77 |           0    |                        0    | [-22.1, -1.2]  | [11.4, 26.2] |
| B1_std_ranging       | per_frame  | paper_motion | -32.45 |  32.45 |  33.4  |     43    |             7.38 |           0    |                        0    | [-35.0, -29.9] | [29.9, 35.0] |
| ml_cnn_sim2real      | per_frame  | paper_static |  -0.53 |   0.76 |   1    |      2.18 |             0.49 |           0    |                        0    | [-1.3, 0.0]    | [0.4, 1.3]   |
| fsb_rimcircle_hybrid | per_frame  | paper_static |   0.52 |   1.09 |   1.73 |      3.8  |             1.1  |           0    |                        0    | [-0.3, 1.6]    | [0.6, 1.9]   |
| ml_v2_cnn            | per_frame  | paper_static |   0.91 |   1.22 |   1.47 |      2.75 |             0.5  |           0    |                        0    | [-0.1, 1.9]    | [0.7, 1.9]   |
| fsb_default          | per_frame  | paper_static |   1    |   1.53 |   3.42 |      5.31 |             2.68 |           0    |                        0    | [0.0, 2.6]     | [0.7, 2.7]   |
| physics_anchored     | per_frame  | paper_static |   1.35 |   1.72 |   1.88 |      2.68 |             0.11 |           0    |                        0    | [-0.0, 2.4]    | [1.0, 2.4]   |
| fsb_nested           | per_frame  | paper_static |   0.43 |   2    |   3.61 |      5.31 |             2.66 |           0    |                        0    | [-1.7, 2.6]    | [0.7, 3.3]   |
| B0_constant_101      | per_frame  | paper_static |   2    |   2    |   2    |      2    |             0    |           0    |                        1    | [2.0, 2.0]     | [2.0, 2.0]   |
| rimcircle            | per_frame  | paper_static |  -3.23 |   3.25 |   3.56 |      5    |             0.95 |           0    |                        0    | [-4.3, -2.2]   | [2.2, 4.3]   |
| physics_selfcal      | per_frame  | paper_static |   5.35 |   5.35 |   5.36 |      5.78 |             0.13 |           0    |                        0    | [5.2, 5.6]     | [5.2, 5.6]   |
| B3_residual_energy   | per_frame  | paper_static |   0.16 |   7.24 |   7.93 |     12.15 |             0.9  |           0    |                        0    | [-7.1, 7.4]    | [4.0, 10.4]  |
| B2_leading_edge      | per_frame  | paper_static |  17.74 |  17.74 |  17.94 |     21.34 |             1.42 |           0    |                        0    | [15.6, 19.7]   | [15.6, 19.7] |
| B1_std_ranging       | per_frame  | paper_static | -21.11 |  21.11 |  21.58 |     28    |             1.43 |           0    |                        0    | [-25.3, -16.9] | [16.9, 25.3] |
| fsb_rimcircle_hybrid | settled    | all_cup      |  -0.74 |   1.23 |   1.86 |      3.99 |           nan    |           0.25 |                        0    |                |              |
| fsb_default          | settled    | all_cup      |   0.67 |   1.45 |   1.98 |      4.29 |           nan    |           0.28 |                        0    |                |              |
| fsb_nested           | settled    | all_cup      |   0.16 |   1.9  |   2.38 |      4.38 |           nan    |           0.26 |                        0    |                |              |
| B0_constant_101      | settled    | all_cup      |   0    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| rimcircle            | settled    | all_cup      |  -2.77 |   2.9  |   3.37 |      5    |           nan    |           0.23 |                        0    |                |              |
| physics_anchored     | settled    | all_cup      |  -5.08 |   7.78 |  19.69 |     57.3  |           nan    |           0.47 |                        0    |                |              |
| ml_v2_cnn            | settled    | all_cup      |   7.09 |   7.84 |  13.56 |     35.37 |           nan    |           0.26 |                        0    |                |              |
| physics_selfcal      | settled    | all_cup      |  -0.02 |  10.15 |  17.92 |     51    |           nan    |           0.47 |                        0    |                |              |
| ml_cnn_sim2real      | settled    | all_cup      | -12.29 |  12.43 |  22.53 |     56.54 |           nan    |           0.28 |                        0    |                |              |
| B2_leading_edge      | settled    | all_cup      |   6.98 |  19.09 |  20.51 |     32.76 |           nan    |           0.66 |                        0    |                |              |
| B1_std_ranging       | settled    | all_cup      | -29.29 |  29.29 |  31.93 |     51.55 |           nan    |           0.63 |                        0    |                |              |
| B3_residual_energy   | settled    | all_cup      | -36.33 |  41.35 |  59.13 |     98.55 |           nan    |           0.53 |                        0    |                |              |
| fsb_rimcircle_hybrid | settled    | glass_all    |  -1.47 |   1.81 |   2.59 |      4.5  |           nan    |           0.39 |                        0    |                |              |
| rimcircle            | settled    | glass_all    |  -1.48 |   1.82 |   2.61 |      5    |           nan    |           0.39 |                        0    |                |              |
| B0_constant_101      | settled    | glass_all    |  -2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| fsb_default          | settled    | glass_all    |   1.74 |   2.32 |   2.73 |      4.55 |           nan    |           0.38 |                        0    |                |              |
| fsb_nested           | settled    | glass_all    |   1.74 |   2.32 |   2.73 |      4.55 |           nan    |           0.38 |                        0    |                |              |
| ml_v2_cnn            | settled    | glass_all    |  20.41 |  20.41 |  22.97 |     36.43 |           nan    |           0.49 |                        0    |                |              |
| B2_leading_edge      | settled    | glass_all    | -30.05 |  30.05 |  30.78 |     40.76 |           nan    |           0.86 |                        0    |                |              |
| ml_cnn_sim2real      | settled    | glass_all    | -35.38 |  35.38 |  38.98 |     56.82 |           nan    |           0.52 |                        0    |                |              |
| B1_std_ranging       | settled    | glass_all    | -47.59 |  47.59 |  48.62 |     68    |           nan    |           0.83 |                        0    |                |              |
| physics_selfcal      | settled    | glass_all    | -56.26 |  56.26 |  56.85 |     68.37 |           nan    |           0.9  |                        0    |                |              |
| physics_anchored     | settled    | glass_all    | -61.1  |  61.1  |  61.67 |     76.56 |           nan    |           0.89 |                        0    |                |              |
| B3_residual_energy   | settled    | glass_all    | -94.14 |  94.14 |  94.2  |     99.62 |           nan    |           0.63 |                        0    |                |              |
| fsb_default          | settled    | glass_motion |  -0.55 |   1.01 |   1.54 |      2.05 |           nan    |           0.55 |                        0    |                |              |
| fsb_nested           | settled    | glass_motion |  -0.55 |   1.01 |   1.54 |      2.05 |           nan    |           0.55 |                        0    |                |              |
| B0_constant_101      | settled    | glass_motion |  -2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| fsb_rimcircle_hybrid | settled    | glass_motion |  -2.99 |   3.1  |   3.77 |      6    |           nan    |           0.55 |                        0    |                |              |
| rimcircle            | settled    | glass_motion |  -3.02 |   3.13 |   3.81 |      6    |           nan    |           0.54 |                        0    |                |              |
| B2_leading_edge      | settled    | glass_motion | -30.05 |  30.05 |  30.78 |     40.76 |           nan    |           0.73 |                        0    |                |              |
| ml_v2_cnn            | settled    | glass_motion |  35.18 |  35.18 |  36.35 |     43.43 |           nan    |           0.94 |                        0    |                |              |
| ml_cnn_sim2real      | settled    | glass_motion | -43.05 |  43.05 |  43.91 |     55.93 |           nan    |           0.86 |                        0    |                |              |
| B1_std_ranging       | settled    | glass_motion | -47.59 |  47.59 |  48.62 |     68    |           nan    |           0.66 |                        0    |                |              |
| physics_selfcal      | settled    | glass_motion | -56.26 |  56.26 |  56.85 |     68.37 |           nan    |           0.81 |                        0    |                |              |
| physics_anchored     | settled    | glass_motion | -61.1  |  61.1  |  61.67 |     76.56 |           nan    |           0.79 |                        0    |                |              |
| B3_residual_energy   | settled    | glass_motion | -94.14 |  94.14 |  94.2  |     99.62 |           nan    |           0.27 |                        0    |                |              |
| fsb_rimcircle_hybrid | settled    | glass_static |  -0.56 |   1.03 |   1.49 |      3    |           nan    |           0.24 |                        0    |                |              |
| rimcircle            | settled    | glass_static |  -0.56 |   1.03 |   1.49 |      3    |           nan    |           0.24 |                        0    |                |              |
| B0_constant_101      | settled    | glass_static |  -2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| fsb_default          | settled    | glass_static |   3.04 |   3.06 |   3.22 |      4.65 |           nan    |           0.21 |                        0    |                |              |
| fsb_nested           | settled    | glass_static |   3.04 |   3.06 |   3.22 |      4.65 |           nan    |           0.21 |                        0    |                |              |
| ml_v2_cnn            | settled    | glass_static |  19.52 |  19.52 |  21.9  |     36.1  |           nan    |           0.04 |                        0    |                |              |
| ml_cnn_sim2real      | settled    | glass_static | -34.08 |  34.08 |  38.09 |     56.94 |           nan    |           0.17 |                        0    |                |              |
| B1_std_ranging       | settled    | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| B2_leading_edge      | settled    | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| B3_residual_energy   | settled    | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| physics_anchored     | settled    | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| physics_selfcal      | settled    | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| fsb_default          | settled    | paper_all    |  -0.13 |   0.8  |   1.13 |      2.6  |           nan    |           0.17 |                        0    |                |              |
| fsb_rimcircle_hybrid | settled    | paper_all    |  -0.24 |   0.83 |   1.13 |      2.4  |           nan    |           0.11 |                        0    |                |              |
| ml_cnn_sim2real      | settled    | paper_all    |  -0.75 |   0.96 |   1.26 |      2.51 |           nan    |           0.04 |                        0    |                |              |
| ml_v2_cnn            | settled    | paper_all    |   0.04 |   1.2  |   1.44 |      2.5  |           nan    |           0.04 |                        0    |                |              |
| fsb_nested           | settled    | paper_all    |  -0.98 |   1.61 |   2.09 |      4.07 |           nan    |           0.14 |                        0    |                |              |
| physics_anchored     | settled    | paper_all    |   1.21 |   1.8  |   2.08 |      3.3  |           nan    |           0.05 |                        0    |                |              |
| B0_constant_101      | settled    | paper_all    |   2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| rimcircle            | settled    | paper_all    |  -3.6  |   3.6  |   3.79 |      5    |           nan    |           0.06 |                        0    |                |              |
| physics_selfcal      | settled    | paper_all    |   5.56 |   5.57 |   5.68 |      7.01 |           nan    |           0.04 |                        0    |                |              |
| B3_residual_energy   | settled    | paper_all    |   0.01 |   8.18 |  10.78 |     11.86 |           nan    |           0.42 |                        0    |                |              |
| B2_leading_edge      | settled    | paper_all    |  16.12 |  16.39 |  17.04 |     20.35 |           nan    |           0.45 |                        0    |                |              |
| B1_std_ranging       | settled    | paper_all    | -23.94 |  23.94 |  25.04 |     38    |           nan    |           0.42 |                        0    |                |              |
| fsb_default          | settled    | paper_motion |  -0.66 |   0.91 |   1.21 |      2.63 |           nan    |           0.23 |                        0    |                |              |
| fsb_rimcircle_hybrid | settled    | paper_motion |  -0.8  |   0.98 |   1.27 |      2.65 |           nan    |           0.14 |                        0    |                |              |
| ml_v2_cnn            | settled    | paper_motion |  -0.84 |   1.22 |   1.49 |      2.61 |           nan    |           0.06 |                        0    |                |              |
| ml_cnn_sim2real      | settled    | paper_motion |  -0.96 |   1.25 |   1.54 |      2.86 |           nan    |           0.06 |                        0    |                |              |
| physics_anchored     | settled    | paper_motion |   1.06 |   1.88 |   2.28 |      3.78 |           nan    |           0.08 |                        0    |                |              |
| fsb_nested           | settled    | paper_motion |  -1.72 |   1.9  |   2.36 |      4.37 |           nan    |           0.18 |                        0    |                |              |
| B0_constant_101      | settled    | paper_motion |   2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| rimcircle            | settled    | paper_motion |  -3.91 |   3.91 |   4.04 |      6    |           nan    |           0.11 |                        0    |                |              |
| physics_selfcal      | settled    | paper_motion |   5.78 |   5.8  |   6    |      7.42 |           nan    |           0.06 |                        0    |                |              |
| B2_leading_edge      | settled    | paper_motion |   4.01 |   6.25 |   8.27 |     19.19 |           nan    |           0.87 |                        0    |                |              |
| B3_residual_energy   | settled    | paper_motion |  -1.01 |  13.36 |  20.46 |     60.63 |           nan    |           0.83 |                        0    |                |              |
| B1_std_ranging       | settled    | paper_motion | -35.1  |  35.1  |  35.46 |     39    |           nan    |           0.75 |                        0    |                |              |
| ml_cnn_sim2real      | settled    | paper_static |  -0.54 |   0.68 |   0.91 |      1.88 |           nan    |           0.01 |                        0    |                |              |
| fsb_rimcircle_hybrid | settled    | paper_static |   0.29 |   0.68 |   0.97 |      2.2  |           nan    |           0.08 |                        0    |                |              |
| fsb_default          | settled    | paper_static |   0.34 |   0.71 |   1.06 |      2.57 |           nan    |           0.11 |                        0    |                |              |
| ml_v2_cnn            | settled    | paper_static |   0.89 |   1.18 |   1.39 |      2.44 |           nan    |           0.01 |                        0    |                |              |
| fsb_nested           | settled    | paper_static |  -0.29 |   1.34 |   1.8  |      3.31 |           nan    |           0.11 |                        0    |                |              |
| physics_anchored     | settled    | paper_static |   1.35 |   1.72 |   1.87 |      2.63 |           nan    |           0.01 |                        0    |                |              |
| B0_constant_101      | settled    | paper_static |   2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| rimcircle            | settled    | paper_static |  -3.32 |   3.32 |   3.54 |      5    |           nan    |           0.01 |                        0    |                |              |
| physics_selfcal      | settled    | paper_static |   5.35 |   5.35 |   5.35 |      5.73 |           nan    |           0.01 |                        0    |                |              |
| B3_residual_energy   | settled    | paper_static |   0.19 |   7.26 |   7.9  |     11.68 |           nan    |           0.01 |                        0    |                |              |
| B2_leading_edge      | settled    | paper_static |  17.74 |  17.74 |  17.89 |     20.46 |           nan    |           0.03 |                        0    |                |              |
| B1_std_ranging       | settled    | paper_static | -20.81 |  20.81 |  21.22 |     25.5  |           nan    |           0.1  |                        0    |                |              |
| fsb_rimcircle_hybrid | upper_q_1s | all_cup      |  -0.22 |   1.39 |   2.09 |      4.34 |           nan    |           0.01 |                        0    |                |              |
| fsb_default          | upper_q_1s | all_cup      |   1.23 |   1.69 |   2.34 |      5.04 |           nan    |           0.01 |                        0    |                |              |
| fsb_nested           | upper_q_1s | all_cup      |   0.81 |   1.97 |   2.5  |      5.04 |           nan    |           0.01 |                        0    |                |              |
| B0_constant_101      | upper_q_1s | all_cup      |   0    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| rimcircle            | upper_q_1s | all_cup      |  -2.02 |   2.38 |   2.85 |      4.5  |           nan    |           0.01 |                        0    |                |              |
| ml_v2_cnn            | upper_q_1s | all_cup      |  14.82 |  15.07 |  22.36 |     44.38 |           nan    |           0.01 |                        0    |                |              |
| ml_cnn_sim2real      | upper_q_1s | all_cup      | -15.12 |  15.36 |  23.71 |     55.49 |           nan    |           0.01 |                        0    |                |              |
| B2_leading_edge      | upper_q_1s | all_cup      |   4.16 |  16.04 |  18.63 |     32.24 |           nan    |           0.29 |                        0    |                |              |
| physics_anchored     | upper_q_1s | all_cup      | -18.76 |  21.17 |  34.92 |     69.32 |           nan    |           0.26 |                        0    |                |              |
| physics_selfcal      | upper_q_1s | all_cup      | -14.01 |  22.06 |  32.34 |     65.22 |           nan    |           0.26 |                        0    |                |              |
| B1_std_ranging       | upper_q_1s | all_cup      | -31.78 |  31.78 |  34.58 |     56.5  |           nan    |           0.29 |                        0    |                |              |
| B3_residual_energy   | upper_q_1s | all_cup      | -29.08 |  35.02 |  52.65 |     97.29 |           nan    |           0.29 |                        0    |                |              |
| fsb_rimcircle_hybrid | upper_q_1s | glass_all    |  -1.16 |   1.86 |   2.6  |      5.75 |           nan    |           0.01 |                        0    |                |              |
| rimcircle            | upper_q_1s | glass_all    |  -1.16 |   1.87 |   2.6  |      5.75 |           nan    |           0.01 |                        0    |                |              |
| B0_constant_101      | upper_q_1s | glass_all    |  -2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| fsb_default          | upper_q_1s | glass_all    |   1.51 |   2.26 |   2.85 |      5.18 |           nan    |           0.01 |                        0    |                |              |
| fsb_nested           | upper_q_1s | glass_all    |   1.51 |   2.26 |   2.85 |      5.18 |           nan    |           0.01 |                        0    |                |              |
| B2_leading_edge      | upper_q_1s | glass_all    | -19.35 |  20.01 |  24.47 |     41.04 |           nan    |           0.57 |                        0    |                |              |
| ml_v2_cnn            | upper_q_1s | glass_all    |  29.12 |  29.12 |  31.62 |     46.74 |           nan    |           0.01 |                        0    |                |              |
| ml_cnn_sim2real      | upper_q_1s | glass_all    | -30.09 |  30.09 |  33.55 |     55.93 |           nan    |           0.01 |                        0    |                |              |
| B1_std_ranging       | upper_q_1s | glass_all    | -48.2  |  48.2  |  49.36 |     71.92 |           nan    |           0.57 |                        0    |                |              |
| physics_selfcal      | upper_q_1s | glass_all    | -54.59 |  54.59 |  55.59 |     66.82 |           nan    |           0.51 |                        0    |                |              |
| physics_anchored     | upper_q_1s | glass_all    | -59.98 |  59.98 |  60.61 |     72.57 |           nan    |           0.51 |                        0    |                |              |
| B3_residual_energy   | upper_q_1s | glass_all    | -93.48 |  93.48 |  93.54 |     99.12 |           nan    |           0.57 |                        0    |                |              |
| fsb_default          | upper_q_1s | glass_motion |   0.03 |   1.4  |   2.15 |      4.28 |           nan    |           0.01 |                        0    |                |              |
| fsb_nested           | upper_q_1s | glass_motion |   0.03 |   1.4  |   2.15 |      4.28 |           nan    |           0.01 |                        0    |                |              |
| B0_constant_101      | upper_q_1s | glass_motion |  -2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| fsb_rimcircle_hybrid | upper_q_1s | glass_motion |  -2.17 |   2.51 |   3.31 |      6.5  |           nan    |           0.01 |                        0    |                |              |
| rimcircle            | upper_q_1s | glass_motion |  -2.18 |   2.52 |   3.31 |      6.5  |           nan    |           0.01 |                        0    |                |              |
| B2_leading_edge      | upper_q_1s | glass_motion | -19.35 |  20.01 |  24.47 |     41.04 |           nan    |           0.15 |                        0    |                |              |
| ml_cnn_sim2real      | upper_q_1s | glass_motion | -27.73 |  27.73 |  30.87 |     47.36 |           nan    |           0.01 |                        0    |                |              |
| ml_v2_cnn            | upper_q_1s | glass_motion |  37.47 |  37.47 |  38.25 |     48.3  |           nan    |           0.01 |                        0    |                |              |
| B1_std_ranging       | upper_q_1s | glass_motion | -48.2  |  48.2  |  49.36 |     71.92 |           nan    |           0.15 |                        0    |                |              |
| physics_selfcal      | upper_q_1s | glass_motion | -54.59 |  54.59 |  55.59 |     66.82 |           nan    |           0.02 |                        0    |                |              |
| physics_anchored     | upper_q_1s | glass_motion | -59.98 |  59.98 |  60.61 |     72.57 |           nan    |           0.02 |                        0    |                |              |
| B3_residual_energy   | upper_q_1s | glass_motion | -93.48 |  93.48 |  93.54 |     99.12 |           nan    |           0.15 |                        0    |                |              |
| fsb_rimcircle_hybrid | upper_q_1s | glass_static |  -0.15 |   1.21 |   1.6  |      3    |           nan    |           0.01 |                        0    |                |              |
| rimcircle            | upper_q_1s | glass_static |  -0.15 |   1.21 |   1.6  |      3    |           nan    |           0.01 |                        0    |                |              |
| B0_constant_101      | upper_q_1s | glass_static |  -2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| fsb_default          | upper_q_1s | glass_static |   2.99 |   3.11 |   3.4  |      5.21 |           nan    |           0.01 |                        0    |                |              |
| fsb_nested           | upper_q_1s | glass_static |   2.99 |   3.11 |   3.4  |      5.21 |           nan    |           0.01 |                        0    |                |              |
| ml_v2_cnn            | upper_q_1s | glass_static |  20.77 |  20.77 |  23.17 |     37.8  |           nan    |           0.01 |                        0    |                |              |
| ml_cnn_sim2real      | upper_q_1s | glass_static | -32.44 |  32.44 |  36.04 |     56.11 |           nan    |           0.01 |                        0    |                |              |
| B1_std_ranging       | upper_q_1s | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| B2_leading_edge      | upper_q_1s | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| B3_residual_energy   | upper_q_1s | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| physics_anchored     | upper_q_1s | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| physics_selfcal      | upper_q_1s | glass_static | nan    | nan    | nan    |    nan    |           nan    |           1    |                        0    |                |              |
| ml_cnn_sim2real      | upper_q_1s | paper_all    |  -0.21 |   0.68 |   0.88 |      1.63 |           nan    |           0.01 |                        0    |                |              |
| fsb_rimcircle_hybrid | upper_q_1s | paper_all    |   0.71 |   0.93 |   1.42 |      3.67 |           nan    |           0.01 |                        0    |                |              |
| ml_v2_cnn            | upper_q_1s | paper_all    |   0.57 |   1.06 |   1.34 |      2.72 |           nan    |           0.01 |                        0    |                |              |
| fsb_default          | upper_q_1s | paper_all    |   0.95 |   1.12 |   1.68 |      4.01 |           nan    |           0.01 |                        0    |                |              |
| fsb_nested           | upper_q_1s | paper_all    |   0.12 |   1.69 |   2.11 |      4.05 |           nan    |           0.01 |                        0    |                |              |
| physics_anchored     | upper_q_1s | paper_all    |   1.65 |   1.96 |   2.19 |      3.67 |           nan    |           0.01 |                        0    |                |              |
| B0_constant_101      | upper_q_1s | paper_all    |   2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| rimcircle            | upper_q_1s | paper_all    |  -2.88 |   2.88 |   3.08 |      4    |           nan    |           0.01 |                        0    |                |              |
| physics_selfcal      | upper_q_1s | paper_all    |   6.01 |   6.01 |   6.11 |      7.89 |           nan    |           0.01 |                        0    |                |              |
| B3_residual_energy   | upper_q_1s | paper_all    |  -1.32 |   9.81 |  13.97 |     26.98 |           nan    |           0.01 |                        0    |                |              |
| B2_leading_edge      | upper_q_1s | paper_all    |  14.29 |  14.32 |  15.44 |     20.85 |           nan    |           0.01 |                        0    |                |              |
| B1_std_ranging       | upper_q_1s | paper_all    | -24.69 |  24.69 |  25.7  |     36.64 |           nan    |           0.01 |                        0    |                |              |
| fsb_rimcircle_hybrid | upper_q_1s | paper_motion |   0.29 |   0.67 |   0.83 |      1.38 |           nan    |           0.01 |                        0    |                |              |
| ml_cnn_sim2real      | upper_q_1s | paper_motion |  -0.16 |   0.8  |   1.01 |      1.93 |           nan    |           0.01 |                        0    |                |              |
| ml_v2_cnn            | upper_q_1s | paper_motion |  -0.03 |   0.83 |   1.05 |      2.15 |           nan    |           0.01 |                        0    |                |              |
| fsb_default          | upper_q_1s | paper_motion |   0.6  |   0.91 |   1.11 |      2.23 |           nan    |           0.01 |                        0    |                |              |
| fsb_nested           | upper_q_1s | paper_motion |  -0.5  |   1.51 |   1.77 |      3.06 |           nan    |           0.01 |                        0    |                |              |
| B0_constant_101      | upper_q_1s | paper_motion |   2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| physics_anchored     | upper_q_1s | paper_motion |   1.89 |   2.17 |   2.43 |      3.87 |           nan    |           0.01 |                        0    |                |              |
| rimcircle            | upper_q_1s | paper_motion |  -2.96 |   2.96 |   3.08 |      4    |           nan    |           0.01 |                        0    |                |              |
| physics_selfcal      | upper_q_1s | paper_motion |   6.58 |   6.58 |   6.71 |      8.22 |           nan    |           0.01 |                        0    |                |              |
| B2_leading_edge      | upper_q_1s | paper_motion |  10.09 |  10.15 |  11.39 |     19.87 |           nan    |           0.01 |                        0    |                |              |
| B3_residual_energy   | upper_q_1s | paper_motion |  -3.4  |  12.31 |  18.06 |     49.43 |           nan    |           0.01 |                        0    |                |              |
| B1_std_ranging       | upper_q_1s | paper_motion | -29.16 |  29.16 |  29.91 |     37.94 |           nan    |           0.01 |                        0    |                |              |
| ml_cnn_sim2real      | upper_q_1s | paper_static |  -0.27 |   0.55 |   0.73 |      1.49 |           nan    |           0.01 |                        0    |                |              |
| fsb_rimcircle_hybrid | upper_q_1s | paper_static |   1.13 |   1.18 |   1.82 |      4.28 |           nan    |           0.01 |                        0    |                |              |
| ml_v2_cnn            | upper_q_1s | paper_static |   1.17 |   1.29 |   1.57 |      2.75 |           nan    |           0.01 |                        0    |                |              |
| fsb_default          | upper_q_1s | paper_static |   1.3  |   1.34 |   2.11 |      4.82 |           nan    |           0.01 |                        0    |                |              |
| physics_anchored     | upper_q_1s | paper_static |   1.42 |   1.74 |   1.91 |      2.69 |           nan    |           0.01 |                        0    |                |              |
| fsb_nested           | upper_q_1s | paper_static |   0.74 |   1.88 |   2.4  |      4.82 |           nan    |           0.01 |                        0    |                |              |
| B0_constant_101      | upper_q_1s | paper_static |   2    |   2    |   2    |      2    |           nan    |           0.01 |                        0.99 |                |              |
| rimcircle            | upper_q_1s | paper_static |  -2.8  |   2.8  |   3.09 |      4    |           nan    |           0.01 |                        0    |                |              |
| physics_selfcal      | upper_q_1s | paper_static |   5.44 |   5.44 |   5.44 |      5.78 |           nan    |           0.01 |                        0    |                |              |
| B3_residual_energy   | upper_q_1s | paper_static |   0.79 |   7.3  |   7.95 |     11.03 |           nan    |           0.01 |                        0    |                |              |
| B2_leading_edge      | upper_q_1s | paper_static |  18.52 |  18.52 |  18.65 |     20.97 |           nan    |           0.01 |                        0    |                |              |
| B1_std_ranging       | upper_q_1s | paper_static | -20.2  |  20.2  |  20.62 |     25    |           nan    |           0.01 |                        0    |                |              |
