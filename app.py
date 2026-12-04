from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import time
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

import numpy as np
import rasterio
import streamlit as st
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window


APP_TITLE = "Raster Band Stack + Pyramids"
LISS_BAND_ORDER = ("B02", "B03", "B04")
LISS_BAND_LABELS = {"B02": "B2", "B03": "B3", "B04": "B4"}
SENTINEL_BAND_LABELS = {f"B{band:02d}": f"B{band:02d}" for band in range(1, 13)}
SENTINEL_BAND_LABELS["B8A"] = "B8A"
ALL_SENTINEL_BANDS = tuple(SENTINEL_BAND_LABELS)
SUPPORTED_EXTENSIONS = {
    ".tif",
    ".tiff",
    ".jp2",
    ".img",
    ".vrt",
    ".dat",
    ".bil",
    ".asc",
}
OVERVIEW_CHOICES = [2, 4, 8, 16, 32]
IO_WINDOW_SIZE = 2048

# Recognizes common one- and two-digit names such as *_B2.tif, *_B03.jp2,
# *_BAND_08.tif, and Band4.tif. The marker is removed for scene grouping.
BAND_TOKEN = re.compile(
    r"(?i)(?P<prefix>^|[^A-Za-z0-9])"
    r"(?:BAND[_\-\s]?(?P<word>0?\d{1,2}A?)|B(?P<short>0?\d{1,2}A?))"
    r"(?=$|[^A-Za-z0-9])"
)


def _parse_paths(raw: str) -> list[Path]:
    paths: list[Path] = []
    seen: set[str] = set()
    for line in raw.splitlines():
        value = line.strip().strip('"').strip("'")
        if not value:
            continue
        path = Path(value).expanduser()
        key = str(path.resolve()).casefold()
        if key not in seen:
            paths.append(path)
            seen.add(key)
    return paths


def _extract_band_and_group(path: Path, band_order: tuple[str, ...]) -> tuple[str, str] | None:
    match = BAND_TOKEN.search(path.stem)
    if not match:
        return None
    band_value = (match.group("word") or match.group("short")).upper()
    suffix = "A" if band_value.endswith("A") else ""
    digits = band_value[:-1] if suffix else band_value
    band = f"B{int(digits):02d}{suffix}"
    if band not in band_order:
        return None
    group = BAND_TOKEN.sub(lambda item: f"{item.group('prefix')}BAND", path.stem, count=1)
    group = re.sub(r"(?i)[_.\-]*(?:10m|20m|60m)$", "", group)
    group = re.sub(r"[.\-\s]+", "_", group).strip("_").casefold()
    return band, group


def scan_folders(
    folder_paths: list[Path],
    recursive: bool,
    band_order: tuple[str, ...],
    band_labels: dict[str, str],
    group_across_folders: bool = False,
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    seen_files: set[str] = set()
    roots_to_scan: list[tuple[Path, bool]] = []
    for folder in folder_paths:
        if group_across_folders:
            img_data_roots = [folder] if folder.name.casefold() == "img_data" else [
                path for path in folder.rglob("*") if path.is_dir() and path.name.casefold() == "img_data"
            ]
            roots_to_scan.extend((root, True) for root in img_data_roots)
            if not img_data_roots:
                roots_to_scan.append((folder, True))
        else:
            roots_to_scan.append((folder, False))

    for root, combine_subfolders in roots_to_scan:
        if not root.is_dir():
            continue
        candidates = root.rglob("*") if recursive else root.iterdir()
        for path in candidates:
            if not path.is_file() or path.suffix.casefold() not in SUPPORTED_EXTENSIONS:
                continue
            resolved_path = path.resolve()
            if (
                resolved_path.stem.casefold().endswith("_b2_b3_b4_stack")
                or resolved_path.stem.casefold() == path.parent.name.casefold()
            ):
                continue
            file_key = str(resolved_path).casefold()
            if file_key in seen_files:
                continue
            seen_files.add(file_key)
            parsed = _extract_band_and_group(path, band_order)
            if parsed is None:
                continue
            band, group_name = parsed
            folder = str(path.parent.resolve())
            grouping_folder = str(root.resolve()) if combine_subfolders else folder
            group_key = (grouping_folder.casefold(), group_name)
            record = groups.setdefault(
                group_key,
                {
                    "folder": folder,
                    "group_name": group_name,
                    "bands": {band: [] for band in band_order},
                    "band_order": band_order,
                    "band_labels": band_labels,
                },
            )
            record["bands"][band].append(str(resolved_path))
    return sorted(groups.values(), key=lambda item: (item["folder"].casefold(), item["group_name"]))


def scan_zip_band_catalog(zip_paths: list[Path]) -> list[str]:
    """Read band names from ZIP paths without extracting the satellite imagery."""
    found: set[str] = set()
    for zip_path in zip_paths:
        try:
            with zipfile.ZipFile(zip_path) as archive:
                names = [name for name in archive.namelist() if not name.endswith("/")]
            img_data_names = [name for name in names if "IMG_DATA" in {part.upper() for part in PurePosixPath(name).parts}]
            for name in img_data_names:
                path = PurePosixPath(name)
                if Path(path.name).suffix.casefold() not in SUPPORTED_EXTENSIONS:
                    continue
                parsed = _extract_band_and_group(Path(path.name), ALL_SENTINEL_BANDS)
                if parsed:
                    found.add(parsed[0])
        except (OSError, zipfile.BadZipFile):
            continue
    return sorted(found, key=lambda band: (int(re.search(r"\d+", band).group()), band.endswith("A")))


def _display_name(record: dict[str, Any]) -> str:
    group = record["group_name"].replace("_band", "").strip("_")
    return group or Path(record["folder"]).name or "raster"


def _output_filename(record: dict[str, Any]) -> str:
    folder = Path(record["folder"])
    name = folder.name or folder.drive.rstrip("\\/: ") or "raster"
    return f"{name}.tif"


def _folders_with_output_conflicts(records: list[dict[str, Any]]) -> set[str]:
    ready_folder_counts = Counter(
        record["folder"].casefold()
        for record in records
        if _scene_status(record) == "Ready"
    )
    return {folder for folder, count in ready_folder_counts.items() if count > 1}


def _scene_status(record: dict[str, Any]) -> str:
    band_order = record.get("band_order", LISS_BAND_ORDER)
    duplicates = [record.get("band_labels", {}).get(band, band) for band in band_order if len(record["bands"].get(band, [])) > 1]
    missing = [record.get("band_labels", {}).get(band, band) for band in band_order if not record["bands"].get(band, [])]
    if duplicates:
        return "Ambiguous " + ", ".join(duplicates)
    if missing:
        return "Missing " + ", ".join(missing)
    return "Ready"


def _grid_matches(source: rasterio.io.DatasetReader, reference: rasterio.io.DatasetReader) -> bool:
    return (
        source.width == reference.width
        and source.height == reference.height
        and source.crs == reference.crs
        and source.transform.almost_equals(reference.transform)
    )


def _convert_nodata(value: float | None, dtype: np.dtype[Any]) -> int | float | None:
    if value is None:
        return None
    numeric_value = float(value)
    if dtype.kind in "iu":
        limits = np.iinfo(dtype)
        if not np.isfinite(numeric_value) or not numeric_value.is_integer():
            raise ValueError("Integer output types require a finite whole-number NoData value.")
        if numeric_value < limits.min or numeric_value > limits.max:
            raise ValueError(f"NoData value {value} cannot be represented by output type {dtype}.")
        return int(numeric_value)
    converted = dtype.type(numeric_value).item()
    if np.isfinite(numeric_value) and not np.isfinite(converted):
        raise ValueError(f"NoData value {value} cannot be represented by output type {dtype}.")
    return converted


SENTINEL_COMBINATIONS = [
    "False-color FCC (B03, B04, B08)",
    "True-color composite (B04, B03, B02)",
    "Custom combination (choose three bands)",
]


def _sync_sentinel_combination(source: str) -> None:
    """Keep the combination chooser in the page header and post-scan panels in sync."""
    combo = st.session_state.get(f"{source}_sentinel_combo", "False-color FCC (B03, B04, B08)")
    st.session_state["sentinel_combo"] = combo
    custom_order = [st.session_state.get(f"{source}_sentinel_band_{index}") for index in range(3)]
    if all(custom_order):
        st.session_state["sentinel_custom_order"] = custom_order
    for target in ("main", "folder", "zip"):
        st.session_state[f"{target}_sentinel_combo"] = combo
        for index, band in enumerate(custom_order):
            if band:
                st.session_state[f"{target}_sentinel_band_{index}"] = band


def _render_sentinel_combination(source: str, available_bands: list[str]):
    combo_key = f"{source}_sentinel_combo"
    if combo_key not in st.session_state:
        st.session_state[combo_key] = st.session_state.get(
            "sentinel_combo", "False-color FCC (B03, B04, B08)"
        )
    st.selectbox(
        "Sentinel band combination",
        SENTINEL_COMBINATIONS,
        key=combo_key,
        on_change=_sync_sentinel_combination,
        args=(source,),
    )
    combo = st.session_state[combo_key]
    if combo.startswith("False-color"):
        order = ("B03", "B04", "B08")
        valid = True
    elif combo.startswith("True-color"):
        order = ("B04", "B03", "B02")
        valid = True
    elif len(available_bands) >= 3:
        defaults = [band for band in ("B03", "B04", "B08") if band in available_bands]
        defaults += [band for band in available_bands if band not in defaults]
        chosen = []
        for index in range(3):
            key = f"{source}_sentinel_band_{index}"
            choices = [band for band in available_bands if band not in chosen]
            default = defaults[index] if defaults[index] in choices else choices[0]
            if st.session_state.get(key) not in choices:
                st.session_state[key] = st.session_state.get("sentinel_custom_order", defaults)[index]
                if st.session_state[key] not in choices:
                    st.session_state[key] = default
            selected = st.selectbox(
                f"Output band {index + 1}",
                choices,
                key=key,
                on_change=_sync_sentinel_combination,
                args=(source,),
            )
            chosen.append(selected)
        order = tuple(chosen)
        valid = len(set(order)) == 3
    else:
        st.info("Scan the source folder or ZIP / IMG_DATA files to discover at least three bands for a custom combination.")
        order = ("B03", "B04", "B08")
        valid = False
    labels = {band: SENTINEL_BAND_LABELS.get(band, band) for band in order}
    return order, labels, valid


def _stack_scene(
    record: dict[str, Any],
    *,
    resampling_name: str,
    overview_resampling_name: str,
    overview_levels: list[int],
    compression: str,
    worker_threads: str,
    overwrite: bool,
    nodata_override: float | None,
    output_path_override: Path | None = None,
) -> tuple[str, str]:
    folder = Path(record["folder"])
    output_path = output_path_override or (folder / _output_filename(record))
    if output_path.exists() and not overwrite:
        return "Skipped", f"Already exists: {output_path}"

    temp_path: Path | None = None
    try:
        with rasterio.Env(GDAL_NUM_THREADS=worker_threads):
            with ExitStack() as stack:
                band_order = record.get("band_order", LISS_BAND_ORDER)
                band_labels = record.get("band_labels", {band: band for band in band_order})
                datasets = {
                    band: stack.enter_context(rasterio.open(record["bands"][band][0]))
                    for band in band_order
                }
                reference_band = band_order[0]
                reference_label = band_labels[reference_band]
                reference = datasets[reference_band]
                if any(dataset.count < 1 for dataset in datasets.values()):
                    raise ValueError("A source raster has no readable first band.")

                output_dtype = np.result_type(*[np.dtype(dataset.dtypes[0]) for dataset in datasets.values()])
                output_nodata = _convert_nodata(
                    nodata_override if nodata_override is not None else reference.nodata,
                    output_dtype,
                )
                grid_matches = {band: _grid_matches(datasets[band], reference) for band in band_order}
                for band in band_order[1:]:
                    source = datasets[band]
                    if not grid_matches[band] and (source.crs is None or reference.crs is None):
                        raise ValueError(
                            f"{band_labels[band]} does not share {reference_label}'s grid and one or both rasters lack a CRS. "
                            "Add matching georeferencing or align these bands before stacking."
                        )

                resampling = getattr(Resampling, resampling_name)
                read_sources: dict[int, Any] = {reference_band: reference}
                for band in band_order[1:]:
                    if grid_matches[band]:
                        read_sources[band] = datasets[band]
                    else:
                        read_sources[band] = stack.enter_context(
                            WarpedVRT(
                                datasets[band],
                                crs=reference.crs,
                                transform=reference.transform,
                                width=reference.width,
                                height=reference.height,
                                resampling=resampling,
                                nodata=output_nodata,
                                dtype=output_dtype.name,
                            )
                        )

                profile: dict[str, Any] = {
                    "driver": "GTiff",
                    "width": reference.width,
                    "height": reference.height,
                    "count": 3,
                    "dtype": output_dtype.name,
                    "crs": reference.crs,
                    "transform": reference.transform,
                    "nodata": output_nodata,
                    "tiled": True,
                    "blockxsize": 512,
                    "blockysize": 512,
                    "bigtiff": "IF_SAFER",
                }
                if compression != "none":
                    profile["compress"] = compression
                    profile["predictor"] = 3 if output_dtype.kind == "f" else 2
                    profile["num_threads"] = worker_threads

                file_descriptor, temp_name = tempfile.mkstemp(
                    prefix=f".{output_path.stem}_",
                    suffix=".tif",
                    dir=str(output_path.parent),
                )
                os.close(file_descriptor)
                temp_path = Path(temp_name)
                with rasterio.open(temp_path, "w", **profile) as destination:
                    for row_offset in range(0, reference.height, IO_WINDOW_SIZE):
                        for column_offset in range(0, reference.width, IO_WINDOW_SIZE):
                            window = Window(
                                column_offset,
                                row_offset,
                                min(IO_WINDOW_SIZE, reference.width - column_offset),
                                min(IO_WINDOW_SIZE, reference.height - row_offset),
                            )
                            stack_array = np.empty(
                                (3, int(window.height), int(window.width)), dtype=output_dtype
                            )
                            for output_index, band in enumerate(band_order):
                                read_sources[band].read(
                                    1,
                                    window=window,
                                    out=stack_array[output_index],
                                )
                            destination.write(stack_array, window=window)
                    for index, band in enumerate(band_order, start=1):
                        destination.set_band_description(index, band_labels[band])
                    destination.update_tags(
                        source_bands=",".join(band_labels[band] for band in band_order),
                        stack_order=", ".join(band_labels[band] for band in band_order),
                        pyramid_resampling=overview_resampling_name,
                    )
                    valid_levels = [
                        level for level in overview_levels
                        if max(reference.width, reference.height) >= level
                    ]
                    if valid_levels:
                        destination.build_overviews(
                            valid_levels,
                            getattr(Resampling, overview_resampling_name),
                        )
                        destination.update_tags(ns="rio_overview", resampling=overview_resampling_name)

        os.replace(temp_path, output_path)
        temp_path = None
        overview_text = ", ".join(map(str, valid_levels)) if valid_levels else "none (image too small)"
        return "Completed", f"Saved to {output_path}; overview levels: {overview_text}"
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _extract_zip_safely(zip_path: Path, destination: Path, *, img_data_only: bool = False) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    extraction_root = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            normalized_name = info.filename.replace("\\", "/")
            member = PurePosixPath(normalized_name)
            if (
                member.is_absolute()
                or any(part == ".." or ":" in part for part in member.parts)
            ):
                raise ValueError(f"Unsafe path in ZIP archive: {info.filename}")
            if not member.parts:
                if info.is_dir():
                    continue
                raise ValueError(f"ZIP member has an empty path: {info.filename}")

            target = destination.joinpath(*member.parts)
            resolved_target = target.resolve()
            if resolved_target != extraction_root and extraction_root not in resolved_target.parents:
                raise ValueError(f"ZIP member escapes its extraction folder: {info.filename}")

            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symbolic links are not supported in ZIP archives: {info.filename}")
            if img_data_only and "IMG_DATA" not in {part.upper() for part in member.parts}:
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, "r") as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def _process_zip_archive(
    zip_path: Path,
    *,
    band_order: tuple[str, ...],
    band_labels: dict[str, str],
    scan_band_order: tuple[str, ...],
    scan_band_labels: dict[str, str],
    img_data_only: bool,
    resampling_name: str,
    overview_resampling_name: str,
    overview_levels: list[int],
    compression: str,
    worker_threads: str,
    overwrite: bool,
    nodata_override: float | None,
) -> tuple[str, str]:
    zip_path = zip_path.resolve()
    if not zip_path.is_file() or zip_path.suffix.casefold() != ".zip":
        raise ValueError(f"Not a ZIP file: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"The file is not a valid ZIP archive: {zip_path.name}")

    output_folder = zip_path.parent / zip_path.stem
    if output_folder.exists() and not output_folder.is_dir():
        raise ValueError(f"Cannot create output folder because this path is a file: {output_folder}")

    output_folder_created = not output_folder.exists()
    try:
        with tempfile.TemporaryDirectory(prefix="raster_stack_zip_") as temp_dir:
            extraction_folder = Path(temp_dir)
            _extract_zip_safely(zip_path, extraction_folder, img_data_only=img_data_only)
            img_data_folders = sorted(
                (path for path in extraction_folder.rglob("*") if path.is_dir() and path.name.casefold() == "img_data"),
                key=lambda path: str(path).casefold(),
            )
            scan_roots = img_data_folders or [extraction_folder]
            records = scan_folders(
                scan_roots,
                recursive=True,
                band_order=scan_band_order,
                band_labels=scan_band_labels,
                group_across_folders=img_data_only,
            )
            for record in records:
                record["band_order"] = band_order
                record["band_labels"] = band_labels
            ready_records = [record for record in records if _scene_status(record) == "Ready"]
            if not ready_records:
                expected = " / ".join(band_labels[band] for band in band_order)
                available = sorted({band for record in records for band, paths in record["bands"].items() if paths})
                available_text = ", ".join(available) if available else "none found under IMG_DATA"
                raise ValueError(f"No complete {expected} set was found under IMG_DATA. Bands found: {available_text}.")

            output_paths: list[Path] = []
            used_names: set[str] = set()
            for index, record in enumerate(ready_records):
                if len(ready_records) == 1:
                    name = f"{zip_path.stem}.tif"
                else:
                    relative_folder = str(Path(record["folder"]).relative_to(extraction_folder))
                    scene_token = re.sub(r"[^A-Za-z0-9]+", "_", f"{relative_folder}_{record['group_name']}").strip("_")
                    name = f"{zip_path.stem}_{scene_token[:100]}.tif"
                base_name = name
                suffix_number = 2
                while name.casefold() in used_names:
                    name = f"{Path(base_name).stem}_{suffix_number}.tif"
                    suffix_number += 1
                used_names.add(name.casefold())
                output_paths.append(output_folder / name)

            if output_folder.is_dir():
                expected_paths = {path.resolve() for path in output_paths}
                extra_items = [item for item in output_folder.iterdir() if item.resolve() not in expected_paths]
                if extra_items:
                    raise ValueError(
                        f"Output folder already contains unrelated files. Move them out before processing: {output_folder}"
                    )

            output_folder.mkdir(parents=True, exist_ok=True)
            results = []
            for record, output_path in zip(ready_records, output_paths):
                status, details = _stack_scene(
                    record,
                    resampling_name=resampling_name,
                    overview_resampling_name=overview_resampling_name,
                    overview_levels=overview_levels,
                    compression=compression,
                    worker_threads=worker_threads,
                    overwrite=overwrite,
                    nodata_override=nodata_override,
                    output_path_override=output_path,
                )
                results.append((status, details))
            completed = sum(status == "Completed" for status, _ in results)
            skipped = sum(status == "Skipped" for status, _ in results)
            failures = [details for status, details in results if status not in {"Completed", "Skipped"}]
            summary = f"{completed} stack(s) created, {skipped} skipped, {len(failures)} failed. Outputs: " + "; ".join(path.name for path in output_paths)
            if failures:
                summary += " Errors: " + " | ".join(failures)
                return "Failed", summary
            return ("Skipped" if completed == 0 else "Completed"), summary
    finally:
        if output_folder_created and output_folder.is_dir() and not any(output_folder.iterdir()):
            output_folder.rmdir()


def _choose_folders() -> list[str]:
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        common_parent = filedialog.askdirectory(
            parent=root,
            title="Choose the parent folder containing your source folders",
            mustexist=True,
        )
        if not common_parent:
            root.destroy()
            return []

        parent_path = Path(common_parent)
        child_folders = sorted(
            (path for path in parent_path.iterdir() if path.is_dir()),
            key=lambda path: path.name.casefold(),
        )
        parent_has_rasters = any(
            path.is_file() and path.suffix.casefold() in SUPPORTED_EXTENSIONS
            for path in parent_path.iterdir()
        )
        options = ([parent_path] if parent_has_rasters or not child_folders else []) + child_folders
        if not options:
            options = [parent_path]

        root.deiconify()
        root.title("Select source folders")
        root.geometry("780x560")
        root.minsize(580, 360)
        root.attributes("-topmost", True)
        tk.Label(
            root,
            text="Check every folder to include. All listed folders start selected.",
            anchor="w",
            justify="left",
        ).pack(fill="x", padx=14, pady=(14, 4))
        tk.Label(root, text=f"Common parent: {parent_path}", anchor="w", justify="left").pack(
            fill="x", padx=14, pady=(0, 8)
        )

        list_frame = tk.Frame(root)
        list_frame.pack(fill="both", expand=True, padx=14, pady=4)
        canvas = tk.Canvas(list_frame, highlightthickness=0)
        scrollbar = tk.Scrollbar(list_frame, orient="vertical", command=canvas.yview)
        folder_frame = tk.Frame(canvas)
        folder_frame.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        frame_window = canvas.create_window((0, 0), window=folder_frame, anchor="nw")
        canvas.bind(
            "<Configure>",
            lambda event: canvas.itemconfigure(frame_window, width=event.width),
        )
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        folder_checks: list[tuple[Path, tk.BooleanVar]] = []
        for path in options:
            checked = tk.BooleanVar(master=root, value=True)
            tk.Checkbutton(
                folder_frame,
                text=str(path),
                variable=checked,
                anchor="w",
                justify="left",
                wraplength=690,
            ).pack(fill="x", anchor="w", padx=6, pady=2)
            folder_checks.append((path, checked))

        selected_folders: list[str] = []
        button_frame = tk.Frame(root)
        button_frame.pack(fill="x", padx=14, pady=(8, 14))

        def set_all(value: bool) -> None:
            for _path, checked in folder_checks:
                checked.set(value)

        def use_selection() -> None:
            selected_folders.extend(str(path) for path, checked in folder_checks if checked.get())
            root.destroy()

        def cancel_selection() -> None:
            root.destroy()

        tk.Button(button_frame, text="Select all", command=lambda: set_all(True)).pack(side="left")
        tk.Button(button_frame, text="Clear all", command=lambda: set_all(False)).pack(side="left", padx=(8, 0))
        tk.Button(button_frame, text="Use selected folders", command=use_selection).pack(side="right")
        tk.Button(button_frame, text="Cancel", command=cancel_selection).pack(side="right", padx=(0, 8))
        root.protocol("WM_DELETE_WINDOW", cancel_selection)
        root.mainloop()
        return selected_folders
    except Exception:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
        return []


def _choose_zip_folder() -> str:
    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            parent=root,
            title="Select the folder containing the ZIP archives",
            mustexist=True,
        )
        root.destroy()
        return selected
    except Exception:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
        return []


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🛰️", layout="wide")
    st.markdown(
        """
        <style>
          .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
          [data-testid="stAppViewContainer"] { background: #f5f7fa; }
          [data-testid="stHeader"] { background: rgba(0,0,0,0); }
          .hero { padding: 1.35rem 1.55rem; border-radius: 18px; color: #f7fbff;
                  background: linear-gradient(120deg, #12334a, #176b78); margin-bottom: 1.2rem; }
          .hero h1 { margin: 0 0 .3rem 0; font-size: 2rem; }
          .hero p { margin: 0; color: #d9edf1; font-size: 1rem; }
          .step-card { padding: 1rem 1.1rem; background: white; border: 1px solid #e4eaf0;
                       border-radius: 14px; margin-bottom: .8rem; }
          div.stButton > button[kind="primary"] { background: #126b78; border-color: #126b78; }
        </style>
        <div class="hero">
          <h1>🛰️ Raster Band Stack + Pyramids</h1>
          <p>Choose a sensor band order, batch stack your imagery, and build GeoTIFF overview pyramids.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "source_folders_text" not in st.session_state:
        st.session_state.source_folders_text = ""
    if "scan_records" not in st.session_state:
        st.session_state.scan_records = []
    if "scan_signature" not in st.session_state:
        st.session_state.scan_signature = None
    if "zip_folder_path" not in st.session_state:
        st.session_state.zip_folder_path = ""
    if "zip_band_catalog" not in st.session_state:
        st.session_state.zip_band_catalog = []

    stack_type = st.selectbox("Stacking option", ["LISS FCC band stack (B2, B3, B4)", "Sentinel data stack"])
    zip_folder_for_catalog = st.session_state.get("zip_folder_path", "").strip().strip('"').strip("'")
    catalog_matches_folder = False
    if zip_folder_for_catalog and st.session_state.get("zip_band_catalog_folder"):
        try:
            catalog_matches_folder = Path(zip_folder_for_catalog).expanduser().resolve() == Path(
                st.session_state["zip_band_catalog_folder"]
            ).expanduser().resolve()
        except OSError:
            catalog_matches_folder = False
    available_band_set = set(st.session_state.get("zip_band_catalog", [])) if catalog_matches_folder else set()
    for scanned_record in st.session_state.scan_records:
        available_band_set.update(
            band for band, paths in scanned_record.get("bands", {}).items() if paths
        )
    available_bands = sorted(
        available_band_set,
        key=lambda band: (int(re.search(r"\d+", band).group()), band.endswith("A")),
    )

    combination_valid = True
    if stack_type == "LISS FCC band stack (B2, B3, B4)":
        band_order = LISS_BAND_ORDER
        band_labels = LISS_BAND_LABELS
        scan_band_order = LISS_BAND_ORDER
        scan_band_labels = LISS_BAND_LABELS
        st.caption("LISS stack order: B2, B3, B4.")
    else:
        combination_name = st.session_state.get("sentinel_combo", SENTINEL_COMBINATIONS[0])
        if combination_name.startswith("False-color"):
            band_order = ("B03", "B04", "B08")
        elif combination_name.startswith("True-color"):
            band_order = ("B04", "B03", "B02")
        elif len(available_bands) >= 3:
            defaults = [band for band in ("B03", "B04", "B08") if band in available_bands]
            defaults += [band for band in available_bands if band not in defaults]
            saved_order = st.session_state.get("sentinel_custom_order", defaults)
            band_order = tuple(saved_order[:3])
            combination_valid = len(set(band_order)) == 3
        else:
            band_order = ("B03", "B04", "B08")
            combination_valid = False
        band_labels = {band: SENTINEL_BAND_LABELS.get(band, band) for band in band_order}
        scan_band_order = ALL_SENTINEL_BANDS
        scan_band_labels = SENTINEL_BAND_LABELS

    band_set_text = " / ".join(band_labels[band] for band in band_order)
    if stack_type == "Sentinel data stack":
        st.caption("The Sentinel band combination is chosen after scanning and then applies to every folder scene and ZIP archive in this batch.")

    st.markdown(
        '<div class="step-card"><b>1. Choose source folders</b><br>'
        'Select multiple folders together, or paste a list of folder paths. Each stack is saved beside its bands using the folder name.</div>',
        unsafe_allow_html=True,
    )
    folder_button, folder_hint = st.columns([1, 4])
    with folder_button:
        if st.button("＋ Choose folders", use_container_width=True):
            selected_folders = _choose_folders()
            if selected_folders:
                existing = st.session_state.source_folders_text.strip()
                st.session_state.source_folders_text = "\n".join(
                    [existing, *selected_folders] if existing else selected_folders
                )
                st.rerun()
    with folder_hint:
        st.caption(
            "Choose a common parent, check all folders to include in one window, or paste multiple full paths below, one per line."
        )
    source_text = st.text_area(
        "Source folders — one path per line",
        key="source_folders_text",
        height=145,
        placeholder="C:\\imagery\\scene_01\nD:\\satellite\\scene_02",
    )
    recursive = st.toggle("Also scan subfolders", value=True, help="When enabled, matching rasters in nested folders are included.")

    st.markdown('<div class="step-card"><b>2. Review the bands and processing options</b></div>', unsafe_allow_html=True)
    with st.expander("Processing options", expanded=True):
        option_columns = st.columns(4)
        with option_columns[0]:
            resampling_name = st.selectbox(
                "Resampling if grids differ",
                ["nearest", "bilinear", "cubic"],
                index=0,
                help=f"{band_labels[band_order[0]]} defines the output grid. Other bands are aligned to it when necessary.",
            )
        with option_columns[1]:
            overview_resampling_name = st.selectbox(
                "Pyramid resampling",
                ["average", "nearest", "bilinear", "cubic"],
                index=0,
            )
        with option_columns[2]:
            compression = st.selectbox(
                "GeoTIFF compression",
                ["deflate", "lzw", "zstd", "none"],
                index=0,
                help="ZSTD is often faster and smaller; DEFLATE is more widely supported by older GIS software.",
            )
        with option_columns[3]:
            thread_choice = st.selectbox(
                "Processing threads",
                ["All CPU cores", "4", "2", "1"],
                index=0,
                help="Uses GDAL multithreading for raster reads, compression, alignment, and pyramid generation.",
            )
            worker_threads = "ALL_CPUS" if thread_choice == "All CPU cores" else thread_choice
        overview_levels = st.multiselect("Overview pyramid levels", OVERVIEW_CHOICES, default=OVERVIEW_CHOICES)
        nodata_input = st.text_input(
            "Output NoData override (optional)",
            placeholder=f"Leave blank to use {band_labels[band_order[0]]}'s NoData value",
            help=f"Set a value such as -9999 when aligned bands may leave pixels outside the {band_labels[band_order[0]]} footprint.",
        )
        overwrite = st.checkbox("Overwrite an existing folder-name .tif", value=False)

    nodata_override = None
    nodata_is_valid = True
    if nodata_input.strip():
        try:
            nodata_override = float(nodata_input.strip())
        except ValueError:
            nodata_is_valid = False
            st.error("The NoData override must be numeric.")

    col_scan, col_spacer = st.columns([1, 4])
    with col_scan:
        scan_clicked = st.button("Scan for band sets", type="primary", use_container_width=True)
    folder_paths = _parse_paths(source_text)
    st.caption(f"{len(folder_paths)} source folder(s) listed. Stacks are saved beside each matched band set.")
    signature = (tuple(str(path.resolve()) for path in folder_paths), recursive, stack_type)
    if scan_clicked:
        invalid = [str(path) for path in folder_paths if not path.is_dir()]
        if not folder_paths:
            st.error("Add at least one source folder first.")
        elif invalid:
            st.error("These folders could not be found: " + ", ".join(invalid))
        else:
            with st.spinner("Scanning folders for matching band files…"):
                st.session_state.scan_records = scan_folders(
                    folder_paths,
                    recursive,
                    scan_band_order,
                    scan_band_labels,
                    group_across_folders=stack_type == "Sentinel data stack",
                )
                st.session_state.scan_signature = signature
            st.rerun()

    records = st.session_state.scan_records
    scan_is_current = st.session_state.scan_signature == signature and bool(records)
    if scan_is_current:
        if stack_type == "Sentinel data stack":
            st.markdown("#### Choose one Sentinel band combination for all scanned images")
            st.caption("Bands found: " + (", ".join(available_bands) if available_bands else "none"))
            band_order, band_labels, combination_valid = _render_sentinel_combination("folder", available_bands)
            st.caption("This selection is shared with ZIP processing.")
            band_set_text = " / ".join(band_labels[band] for band in band_order)
        for record in records:
            record["band_order"] = band_order
            record["band_labels"] = band_labels
        conflicting_folders = _folders_with_output_conflicts(records)
        ready_records = [
            record
            for record in records
            if _scene_status(record) == "Ready"
            and record["folder"].casefold() not in conflicting_folders
        ]
        rows = []
        for record in records:
            status = _scene_status(record)
            if status == "Ready" and record["folder"].casefold() in conflicting_folders:
                status = "Multiple complete scenes in folder; output names would collide"
            rows.append(
                {
                    "Status": status,
                    "Folder": record["folder"],
                    "Scene": _display_name(record),
                    "Output file": _output_filename(record),
                    **{
                        band_labels[band]: Path(record["bands"][band][0]).name if record["bands"][band] else "—"
                        for band in band_order
                    },
                }
            )
        metric_columns = st.columns(3)
        metric_columns[0].metric("Band sets found", len(records))
        metric_columns[1].metric("Ready to stack", len(ready_records))
        metric_columns[2].metric("Need attention", len(records) - len(ready_records))
        st.dataframe(rows, use_container_width=True, hide_index=True)
        if conflicting_folders:
            st.warning(
                "More than one complete band set was found in at least one folder. "
                "Because the output name must match the folder name, split those scenes into separate folders before processing."
            )
        if not ready_records:
            st.info(f"No complete, unambiguous {band_set_text} sets were found.")
        if not overview_levels:
            st.warning("Select at least one overview level to build pyramids.")
        process_clicked = st.button(
            "Stack bands and build pyramids",
            type="primary",
            disabled=not ready_records or not overview_levels or not nodata_is_valid or not combination_valid,
            use_container_width=True,
        )
        if process_clicked:
            progress = st.progress(0, text="Starting batch…")
            results_area = st.container()
            summaries: list[tuple[str, str, str]] = []
            for index, record in enumerate(ready_records, start=1):
                scene = _display_name(record)
                scene_started = time.perf_counter()
                progress.progress((index - 1) / len(ready_records), text=f"Processing {scene} ({index}/{len(ready_records)})…")
                try:
                    status, details = _stack_scene(
                        record,
                        resampling_name=resampling_name,
                        overview_resampling_name=overview_resampling_name,
                        overview_levels=overview_levels,
                        compression=compression,
                        worker_threads=worker_threads,
                        overwrite=overwrite,
                        nodata_override=nodata_override,
                    )
                except Exception as error:
                    status, details = "Failed", str(error)
                details += f" ({time.perf_counter() - scene_started:.1f}s)"
                summaries.append((scene, status, details))
                progress.progress(index / len(ready_records), text=f"Finished {scene} ({index}/{len(ready_records)})")
            with results_area:
                st.markdown("### Batch results")
                st.dataframe(
                    [{"Scene": scene, "Result": status, "Details": details} for scene, status, details in summaries],
                    use_container_width=True,
                    hide_index=True,
                )
            completed = sum(status == "Completed" for _, status, _ in summaries)
            failed = sum(status == "Failed" for _, status, _ in summaries)
            skipped = sum(status == "Skipped" for _, status, _ in summaries)
            message = (
                f"Batch finished: {completed} stack(s) created, {skipped} skipped, {failed} failed. "
                "Outputs are beside their source bands."
            )
            if failed:
                st.warning(message)
            else:
                st.success(message)
    elif records and not scan_is_current:
        st.info("The folder list or scan setting changed. Scan again to refresh the band list.")
    elif st.session_state.scan_signature is not None and not records:
        st.info(f"The scan completed, but no files with recognizable {band_set_text} names were found.")

    with st.expander("Process every ZIP file in a folder", expanded=True):
        st.caption(
            "Choose one folder containing ZIP archives. Each ZIP is extracted to temporary storage; "
            "a sibling output folder named after the ZIP will contain only the same-named stack."
        )
        zip_picker, zip_hint = st.columns([1, 4])
        with zip_picker:
            if st.button("Choose ZIP folder", use_container_width=True):
                selected_folder = _choose_zip_folder()
                if selected_folder:
                    st.session_state.zip_folder_path = selected_folder
                    st.rerun()
        with zip_hint:
            st.caption("Only .zip files directly inside this folder are included.")
        zip_folder_text = st.text_input(
            "Folder containing ZIP files",
            key="zip_folder_path",
            placeholder="C:\\imagery\\zip_batches",
        )
        zip_folder_value = zip_folder_text.strip().strip('"').strip("'")
        zip_folder = Path(zip_folder_value).expanduser() if zip_folder_value else None
        zip_files: list[Path] = []
        zip_folder_read_error: str | None = None
        zip_folder_exists = zip_folder is not None and zip_folder.is_dir()
        if zip_folder_exists and zip_folder is not None:
            try:
                zip_files = sorted(
                    (path for path in zip_folder.iterdir() if path.is_file() and path.suffix.casefold() == ".zip"),
                    key=lambda path: path.name.casefold(),
                )
            except OSError as error:
                zip_folder_read_error = str(error)
        if zip_folder_value:
            if not zip_folder_exists:
                st.error("The ZIP folder path does not exist.")
            elif zip_folder_read_error:
                st.error(f"The ZIP folder could not be read: {zip_folder_read_error}")
            elif not zip_files:
                st.info("No .zip files were found directly inside this folder.")
            else:
                st.caption(f"Found {len(zip_files)} ZIP archive(s). Each valid archive can produce one or more stacks if IMG_DATA contains multiple complete scenes.")
                st.dataframe(
                    [
                        {
                            "ZIP file": path.name,
                            "Output folder": str(path.parent / path.stem),
                            "Stack output": f"{path.stem}.tif (or one file per IMG_DATA scene)",
                        }
                        for path in zip_files
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
        scan_zip_bands = st.button(
            "Scan bands in ZIP / IMG_DATA folders",
            disabled=not zip_files,
            help="Reads filenames inside IMG_DATA without extracting the raster data, then shows the band-combination selector below the scan result.",
        )
        if scan_zip_bands:
            with st.spinner("Reading band names inside ZIP archives…"):
                st.session_state.zip_band_catalog = scan_zip_band_catalog(zip_files)
                st.session_state.zip_band_catalog_folder = str(zip_folder.resolve()) if zip_folder else ""
            if st.session_state.zip_band_catalog:
                st.session_state.zip_band_catalog_message = "Available Sentinel bands in IMG_DATA: " + ", ".join(st.session_state.zip_band_catalog)
            else:
                st.session_state.zip_band_catalog_message = "No recognized raster band names were found inside IMG_DATA."
            st.rerun()
        if catalog_matches_folder and st.session_state.get("zip_band_catalog_message"):
            st.info(st.session_state["zip_band_catalog_message"])
            if stack_type == "Sentinel data stack":
                st.markdown("#### Choose one Sentinel band combination for all ZIP images")
                zip_available_bands = available_bands
                band_order, band_labels, combination_valid = _render_sentinel_combination("zip", zip_available_bands)
                band_set_text = " / ".join(band_labels[band] for band in band_order)
                st.caption("This selection is shared with folder processing and applies to every ZIP in the batch.")
        overwrite_zip = st.checkbox("Overwrite an existing ZIP stack image", value=False, key="overwrite_zip")
        process_zips = st.button(
            "Process all ZIP files in this folder",
            type="primary",
            disabled=not zip_files or not overview_levels or not nodata_is_valid or not combination_valid,
            use_container_width=True,
        )
        if process_zips:
            progress = st.progress(0, text="Starting ZIP batch…")
            zip_summaries: list[tuple[str, str, str]] = []
            for index, zip_path in enumerate(zip_files, start=1):
                started = time.perf_counter()
                progress.progress((index - 1) / len(zip_files), text=f"Processing {zip_path.name} ({index}/{len(zip_files)})…")
                try:
                    status, details = _process_zip_archive(
                        zip_path,
                        band_order=band_order,
                        band_labels=band_labels,
                        scan_band_order=scan_band_order,
                        scan_band_labels=scan_band_labels,
                        img_data_only=stack_type == "Sentinel data stack",
                        resampling_name=resampling_name,
                        overview_resampling_name=overview_resampling_name,
                        overview_levels=overview_levels,
                        compression=compression,
                        worker_threads=worker_threads,
                        overwrite=overwrite_zip,
                        nodata_override=nodata_override,
                    )
                except Exception as error:
                    status, details = "Failed", str(error)
                details += f" ({time.perf_counter() - started:.1f}s)"
                zip_summaries.append((zip_path.name, status, details))
                progress.progress(index / len(zip_files), text=f"Finished {zip_path.name} ({index}/{len(zip_files)})")
            st.markdown("### ZIP batch results")
            st.dataframe(
                [{"ZIP file": name, "Result": status, "Details": details} for name, status, details in zip_summaries],
                use_container_width=True,
                hide_index=True,
            )
            completed = sum(status == "Completed" for _, status, _ in zip_summaries)
            failed = sum(status == "Failed" for _, status, _ in zip_summaries)
            skipped = sum(status == "Skipped" for _, status, _ in zip_summaries)
            summary = f"ZIP batch finished: {completed} created, {skipped} skipped, {failed} failed."
            if failed:
                st.warning(summary)
            else:
                st.success(summary)

    if stack_type == "Sentinel data stack":
        st.caption(
            f"Sentinel stack order applies to all selected folders and ZIP files: {band_set_text}. "
            f"{band_labels[band_order[0]]} defines the output grid."
        )
    else:
        st.caption(
            f"Selected stack order: {band_set_text}. LISS filenames such as *_B2, *_B3, and *_B4 are grouped by their shared name. "
            f"{band_labels[band_order[0]]} defines the output grid."
        )


if __name__ == "__main__":
    main()

