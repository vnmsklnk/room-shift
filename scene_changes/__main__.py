"""Detect scene changes, save both graphs and open the interactive comparison."""

import argparse
import os
import webbrowser
from pathlib import Path

DEMO = ("8eabc45f-5af7-2f32-8528-640861d2a135", "5341b7b3-8a66-2cdd-856d-9d70e194568b")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scans",
        nargs="*",
        metavar="SCAN",
        help="reference followed by revisit ID(s), optionally a result.json path",
    )
    parser.add_argument("--out", type=Path, help="result JSON under work/")
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        metavar="DIR",
        help="directory containing 3RScan and 3DSSG",
    )
    parser.add_argument(
        "--prepared", action="store_true", help="skip feature preparation"
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="save the viewer without launching a browser",
    )
    args = parser.parse_args()
    launch_dir = Path(os.environ.pop("ROOMSHIFT_LAUNCH_DIR", Path.cwd()))
    if args.datasets_dir is not None:
        datasets = launch_dir / args.datasets_dir.expanduser()
        os.environ["SCD_DATASETS_DIR"] = str(datasets.resolve())

    from scene_changes.data import alignment
    from scene_changes.paths import DATA, WORK
    from scene_changes.pipeline import predict_pair
    from scene_changes.prepare import prepare
    from scene_changes.settings import load_settings
    from scene_changes.storage import write_json
    from scene_changes.viewer import save_viewer

    try:
        load_settings()
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot load algorithm settings: {exc}")

    if args.scans and args.scans[-1].endswith(".json"):
        if args.out:
            parser.error("choose a single output file")
        args.out = Path(args.scans.pop())
    ref, *revisits = args.scans or DEMO
    if not revisits or len(revisits) != len(set(revisits)):
        parser.error(
            "provide a reference and distinct revisit IDs, or omit both for the demo"
        )
    metadata = DATA / "3RScan.json"
    if not metadata.is_file():
        parser.error(
            f"{metadata} not found. Pass --datasets-dir DIR with both datasets."
        )
    for rev in revisits:
        try:
            alignment(ref, rev)
        except ValueError as exc:
            parser.error(str(exc))
    batch = len(revisits) > 1
    output = (
        args.out or WORK / "pairs" / (ref if batch else revisits[0]) / "result.json"
    ).resolve()
    if not output.is_relative_to(WORK) or output.suffix != ".json":
        parser.error("output must be a .json file inside work/")
    root = output.parent if output.name == "result.json" else output.with_suffix("")
    open_browser = not args.no_open and (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    predictions = []
    viewers = []
    for rev in revisits:
        folder = root / rev if batch else root
        folder.mkdir(parents=True, exist_ok=True)
        if not args.prepared:
            prepare((ref, rev))
        pair = predict_pair(ref, rev)
        write_json(folder / "graph-before.json", pair["reference_graph"])
        write_json(folder / "graph-after.json", pair["graph"])
        viewers.append(save_viewer(pair, folder))
        predictions.append(pair)
    write_json(
        output, {"reference": ref, "pairs": predictions} if batch else predictions[0]
    )
    print(f"Result: {output}", flush=True)
    for viewer in viewers:
        print(
            f"Graphs: {viewer.parent}/graph-{{before,after}}.json\nViewer: {viewer}",
            flush=True,
        )
        if open_browser:
            webbrowser.open(viewer.as_uri())


if __name__ == "__main__":
    main()
