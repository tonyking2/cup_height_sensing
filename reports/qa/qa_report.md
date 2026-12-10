# Phase 1 QA report

Recordings checked: 10 (in-scope only; glass excluded).

## Per-recording summary

| recording       |   n_frames |   duration_s |    fps |   dt_max_ms |   seq_gaps |   recorder_frames_missing | stream_count_deltas   |   valid_frac |   valid_frac_rows0_5 |   temp_min_c |   temp_max_c |   hist_min |   hist_max |   hist_neg_frac |   ambient_mean |   motion_indicator_nonzero | finite   | raw_block_ok   |
|:----------------|-----------:|-------------:|-------:|------------:|-----------:|--------------------------:|:----------------------|-------------:|---------------------:|-------------:|-------------:|-----------:|-----------:|----------------:|---------------:|---------------------------:|:---------|:---------------|
| base_black_00   |         77 |        5.039 | 15.083 |      66.979 |          0 |                         0 | 4,132                 |        0.999 |                    1 |           44 |           45 |     -0.976 |    113.629 |           0.395 |          0.511 |                          0 | True     | True           |
| base_black_01   |         77 |        5.039 | 15.081 |      67.26  |          0 |                         0 | 4,132                 |        0.999 |                    1 |           44 |           45 |     -1     |    115.844 |           0.396 |          0.515 |                          0 | True     | True           |
| paper_static_00 |         77 |        5.037 | 15.09  |      66.812 |          0 |                         0 | 4,132                 |        1     |                    1 |           44 |           45 |     -2.037 |    806.771 |           0.282 |          0.754 |                          0 | True     | True           |
| paper_static_01 |         77 |        5.031 | 15.105 |      67.21  |          0 |                         0 | 4,132                 |        1     |                    1 |           44 |           45 |     -2.137 |    837.229 |           0.275 |          0.764 |                          0 | True     | True           |
| paper_static_03 |         77 |        5.025 | 15.126 |      67.197 |          0 |                         0 | 4,132                 |        1     |                    1 |           44 |           45 |     -2.201 |    846.809 |           0.267 |          0.757 |                          0 | True     | True           |
| paper_static_04 |         77 |        5.028 | 15.117 |      67.473 |          0 |                         0 | 4,132                 |        1     |                    1 |           44 |           45 |     -2.053 |    845.708 |           0.269 |          0.768 |                          0 | True     | True           |
| paper_motion_00 |         78 |        5.088 | 15.134 |      66.465 |          0 |                         0 | 4,132                 |        1     |                    1 |           44 |           45 |     -2.025 |    844.816 |           0.277 |          0.775 |                          0 | True     | True           |
| paper_motion_01 |         77 |        5.023 | 15.131 |      66.605 |          0 |                         0 | 4,132                 |        1     |                    1 |           44 |           45 |     -2.312 |    832.104 |           0.294 |          0.745 |                          0 | True     | True           |
| paper_motion_02 |         77 |        5.021 | 15.137 |      66.815 |          0 |                         0 | 4,132                 |        1     |                    1 |           44 |           45 |     -2.156 |    837.293 |           0.274 |          0.744 |                          0 | True     | True           |
| paper_motion_03 |         78 |        5.087 | 15.137 |      66.573 |          0 |                         0 | 4,132                 |        1     |                    1 |           44 |           45 |     -2.234 |    855.854 |           0.278 |          0.747 |                          0 | True     | True           |

## CONFIG consistency

All CONFIG `ranging`/`cnh` fields identical across files.

CNH: start_bin=-3, num_bins=18, subsample=1, bin_width=37.5348 mm, window 187-450 mm.

## Raw CNH block layout

Parsed arrays found at byte offsets {"histogram_raw": 28, "histogram_scaler": 4636, "ambient_raw": 5788, "ambient_scaler": 6044}; byte-identical in every frame: True.

## Zone masks from empty tray

`far` = zones whose empty-scene return is beyond the tray (>= 600 mm). `tray` = near, valid, signal >= 200 kcps/spad.

```
far:
[[0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]
 [1 1 1 0 0 0 1 1]
 [1 1 1 1 1 1 1 1]]
tray:
[[1 1 1 1 1 1 1 1]
 [1 1 1 1 1 1 1 1]
 [1 1 1 1 1 1 1 1]
 [1 1 1 1 1 1 1 1]
 [1 1 1 1 1 1 1 1]
 [0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0]]
```
