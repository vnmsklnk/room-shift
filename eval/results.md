# Validation Results

Detection and graph predictions were replayed on saved RGB-D measurements. The same 56 matched additions retain their recorded names.

## Change Detection

| Event | Pairs | GT | Predictions | TP | FP | FN | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moved | 110 | 162 | 936 | 99 | 837 | 63 | 10.58% | 61.11% |
| removed | 110 | 283 | 983 | 205 | 778 | 78 | 20.85% | 72.44% |
| added | 110 | 131 | 547 | 56 | 491 | 75 | 10.24% | 42.75% |

Inference failures = 0. Exclusions due to missing ground truth = 0.

The judge accepted 37 of 56 names for added objects (66.07%). Matches without a ground-truth name = 0.

## Scene Graph Relations

| Input | Targets | TP | FP | FN | Precision | Recall | Micro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| True-positive detections | all | 1264 | 400 | 534 | 75.96% | 70.30% | 73.02% |
| True-positive detections | added | 239 | 136 | 149 | 63.73% | 61.60% | 62.65% |
| True-positive detections | moved | 1026 | 267 | 388 | 79.35% | 72.56% | 75.80% |
| All ground-truth changes | all | 2008 | 632 | 879 | 76.06% | 69.55% | 72.66% |
| All ground-truth changes | added | 312 | 313 | 361 | 49.92% | 46.36% | 48.07% |
| All ground-truth changes | moved | 1705 | 344 | 546 | 83.21% | 75.74% | 79.30% |

### F1 by Relation

Counts are ground-truth directed edges. Oracle uses all ground-truth changes.

| Relation | Detector edges | Detector F1 | Detector F1 · added | Detector F1 · moved | Oracle edges | Oracle F1 | Oracle F1 · added | Oracle F1 · moved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standing on | 97 | 89.13% | 41.67% | 95.71% | 139 | 83.94% | 43.33% | 95.45% |
| lying on | 19 | 61.54% | 33.33% | 68.29% | 45 | 73.08% | 31.58% | 81.40% |
| supported by | 14 | 66.67% | 0.00% | 93.33% | 21 | 74.29% | 22.22% | 92.31% |
| hanging on | 2 | 0.00% | 0.00% | 0.00% | 5 | 50.00% | 0.00% | 66.67% |
| leaning against | 2 | 50.00% | N/A | 50.00% | 2 | 40.00% | N/A | 40.00% |
| standing in | 0 | N/A | N/A | N/A | 1 | 0.00% | N/A | 0.00% |
| lying in | 2 | 0.00% | N/A | 0.00% | 3 | 0.00% | 0.00% | 0.00% |
| attached to | 0 | 0.00% | N/A | 0.00% | 9 | 13.33% | 18.18% | 0.00% |
| left | 497 | 80.50% | 68.84% | 83.71% | 749 | 80.35% | 58.01% | 86.55% |
| right | 497 | 80.50% | 68.84% | 83.71% | 749 | 80.35% | 58.01% | 86.55% |
| front | 208 | 51.30% | 61.11% | 47.31% | 372 | 52.31% | 31.79% | 57.82% |
| behind | 208 | 51.30% | 61.11% | 47.31% | 372 | 52.31% | 31.79% | 57.82% |
| close by | 252 | 74.07% | 48.65% | 78.64% | 420 | 75.18% | 42.35% | 82.35% |
