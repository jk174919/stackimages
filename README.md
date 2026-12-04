# Raster Band Stack + Pyramids

A local Streamlit app for batch-stacking three selected satellite bands into georeferenced GeoTIFFs and building overview pyramids.

## Select a stacking profile

Choose a profile before scanning:

- **LISS FCC (B2, B3, B4)** keeps the existing LISS order: B2, then B3, then B4.
- **Sentinel FCC (B03, B04, B08)** stacks Sentinel bands in this order: B03, then B04, then B08. A matching filename set looks like:
  ```text
  T43SDT_20260518T054251_B03.jp2
  T43SDT_20260518T054251_B04.jp2
  T43SDT_20260518T054251_B08.jp2
  ```

The scanner groups files in the same folder when the names match apart from a recognized band marker. In the Sentinel example, all three files share the same product name and differ only by B03, B04, or B08. Incomplete groups and groups with duplicate files for a required band are flagged for review and not processed.

## Batch process folders

Open the app, choose a profile, select one or more source folders, and click **Scan for band sets**. The optional recursive scan includes subfolders. Review the listed band files, select processing options, then click **Stack bands and build pyramids**.

Each stack is saved beside its source bands using the folder name, for example `scene_folder.tif`. The first band in the selected profile defines the output grid; the other bands are aligned to it when their georeferencing differs. Internal GeoTIFF overview pyramids are built at the chosen levels.

## Batch process ZIP archives

Choose a folder containing ZIP files and click **Process all ZIP files in this folder**. The currently selected profile is used for every archive. Each archive must contain one complete, unambiguous band set for that profile.

For `scene_name.zip`, the result is created beside the archive as `scene_name/scene_name.tif`. The archive is extracted to temporary storage, so the output folder contains only the stacked GeoTIFF. Existing stacks are skipped unless overwrite is enabled.

## Processing options

- Resampling for bands whose grids differ from the first selected band.
- Pyramid resampling and overview levels from 2× through 32×.
- Processing threads: all CPU cores, 4, 2, or 1.
- GeoTIFF compression: DEFLATE, LZW, ZSTD, or none.
- Optional output NoData override.
- Overwrite existing output.

## Run on Windows

Use Python 3.10 or newer. Double-click `install_windows.bat` once, then `run_windows.bat`. The installer creates a local `.venv` and installs packages from `requirements.txt`.

If you use Conda, create the environment with `conda env create -f environment.yml`, then start the app with `conda run -n raster-band-stack-pyramids streamlit run app.py`.

The app opens in your browser. The folder picker requires running the app on the same PC that stores the imagery.

## Supported raster formats

GeoTIFF (`.tif`, `.tiff`), JPEG 2000 (`.jp2`), ERDAS Imagine (`.img`), VRT, and common GDAL raster formats (`.dat`, `.bil`, `.asc`). Actual format support depends on the Rasterio/GDAL build installed with your Python environment.
