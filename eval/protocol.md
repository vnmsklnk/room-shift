# Validation Protocol

- **Split.** 110 scan pairs from 47 rooms. Each room's reference scan is compared with its revisits.
- **Scoring order.** Change predictions and their names are saved before scoring. Graph predictions are saved before comparison with the revisit graphs.

## Scene change detection

### Prediction IDs

- **`reference_id`** is an annotated integer object ID from the reference scan. Moves and removals require it.
- **`revisit_id`** is a local label assigned by the detector, either an integer or a nonblank string. Moves and additions require it and a finite 3D box with positive size along all three axes. The evaluator matches the box to a labeled object in the revisit scan. That object's dataset ID can differ from the detector's local ID.
- **Duplicates.** Within a scan pair, the first valid prediction in output order reserves the IDs it uses. A later prediction reusing an ID in the same field cannot match. A reference ID of 12 and a local revisit ID of 12 are separate identifiers.

### Matching and metrics

- **Box assignment.** Moved and added boxes are matched jointly against all valid revisit boxes, including static objects. Boxes are axis-aligned in reference coordinates. A match requires **3D IoU > 0.25**. The one-to-one assignment maximizes the match count, then the total IoU, then favors the lexicographically smallest sorted list of ID pairs.
- **Correct events.** A removal must identify the removed reference object. An addition must match a ground-truth addition. A move must match a ground-truth move with the correct reference ID.
- **Aggregation.** Precision and recall pool counts across pairs by event type. Every prediction of an evaluable type counts toward precision, including invalid or duplicate predictions and predictions on pairs with empty ground truth.
- **Missing data.** A failed run contributes no predictions. Unavailable event types are excluded by pair and reported.

### Naming

- Naming accuracy covers true-positive additions with a ground-truth name. Matches without a ground-truth name are counted separately.
- The [fixed judge](judge.json) receives only the two names. Synonyms, compatible descriptions, and meaningful everyday categories are accepted. Missing names and generic placeholders for specific objects score zero.
- Each distinct name pair gets one verdict. Failed requests are retried with the same settings.

## Scene graph relations

- **Matched detector changes.** The graph predictor receives true-positive detector events, including its predicted boxes and names and the confirmed removals. During scoring, object correspondences are recovered from the complete detector output using the same joint box assignment.
- **Ground-truth changes.** The same predictor and thresholds are used with all ground-truth changes, including their boxes, names, and removed IDs.
- **Edge matching.** A correct edge matches the subject, object, and relation in the specified direction. Edges with unmatched endpoints count as false positives.
- **Aggregation.** Only edges touching an added or moved object are scored. A relation between an added and a moved object counts once overall and appears in both breakdowns. Micro-F1 pools counts across pairs. Results are reported overall, by event type, and for each of the 13 relation types. Zero denominators are reported as `N/A`.
