# Validation

Run validation with the same environment as the pair pipeline.

```bash
./run_pipeline.sh --eval --datasets-dir /path/to/datasets
```

With Docker, use the same `roomshift` image and command from the [main README](../README.md#run-from-rgb-d). Replace the arguments after the image name with `--eval --datasets-dir /datasets`.

The command writes a run directory under `work/eval/` with the predictions and scores. The ground-truth generator reads the original datasets on demand and uses temporary files during evaluation.

### How the ground truth is built

- **Moved.** The annotations link a reference object to exactly one revisit object and vice versa, without an identity ambiguity. The revisit object has a valid 3D box. Its center moves more than 15 cm or its rotation exceeds 20° after accounting for symmetry.
- **Removed.** The object's reference ID is absent from the revisit annotations. At least half the object's vertices are observable at its old location in the revisit.
- **Added.** The object's ID occurs only in the revisit annotations and has a valid 3D box. At least half its vertices are observable at its new location in the reference.
- **Visibility.** A vertex is observable if a valid depth frame measures its position within 5 cm or sees a surface behind it.

The generator checks addition candidates against the [3RScan annotations](https://github.com/WaldJohannaU/3RScan#data-formats).

- **Existing objects.** Objects with the same ID in both scans are excluded. The scan pair's `rigid` entries also link existing objects whose IDs differ.
- **Uncertain identity.** The room's `ambiguity` list names objects that could be confused across scans, such as two identical chairs. IDs on either side of an ambiguity entry are excluded. [3RScan annotation methodology](https://mediatum.ub.tum.de/doc/1613393/2150l2a9lc84mg9rs3et3m00u.Wald-Johanna.pdf#page=47)
- **Removal and shape-change flags.** The revisit's `removed` list answers which reference objects are missing by that visit. The `nonrigid` list records IDs flagged by the dataset for shape changes, such as a blanket being folded. If a candidate ID also appears in either list, the generator excludes it from additions.

If `rigid` contains more than one transform for the **same pair of object IDs in the same scan pair**, the entries are alternative alignments of two snapshots. For example, more than one rotation can align a symmetric object. The generator selects the transform that brings the two annotated shapes closest together. [3RScan symmetry annotations](https://openaccess.thecvf.com/content_ICCV_2019/supplemental/Wald_RIO_3D_Object_ICCV_2019_supplemental.pdf#page=2)

The graph ground truth uses the directed relations in the 3DSSG revisit graphs.

[Scoring protocol](protocol.md) · [Validation results](results.md)
