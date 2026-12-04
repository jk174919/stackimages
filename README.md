# Raster Band Stack + Pyramids

A local Streamlit app for batch-stacking satellite raster bands into GeoTIFFs and building overview pyramids.

## Stacking options

Choose the sensor type at the top of the app. In Sentinel mode, scan a source folder or ZIP folder first; the band-combination selector then appears beneath the scan results.

- **LISS FCC band stack (B2, B3, B4)** keeps the existing LISS order: B2, B3, B4.
- **Sentinel data stack** provides Sentinel composites. Choose the band combination once; it applies to all selected source folders and ZIP archives:
  - **False-color FCC:** B03, B04, B08, in this exact order.
  - **True-color composite:** B04, B03, B02, in this exact order.
  - **Custom combination:** scan the source folder or ZIP folder first, then choose three distinct bands from the bands found.

For example, a Sentinel FCC set has matching names like:

```text
T43SDT_20260518T054251_B03.jp2
T43SDT_20260518T054251_B04.jp2
T43SDT_20260518T054251_B08.jp2
```

Band filenames are grouped when they share a scene name apart from the band marker. The scanner recognizes two-digit Sentinel names including B02, B03, B04, B08, and B8A. Sentinel SAFE bands can be in separate resolution subfolders under `IMG_DATA`; the app groups matching bands across those subfolders and aligns them to the first selected band.

## Process source folders

Choose the stacking option, select one or more source folders, and click **Scan for band sets**. The optional recursive scan includes subfolders. In Sentinel mode, the scan lists all discovered bands and shows a band-combination selector immediately below the results. Choose FCC, true color, or a custom three-band combination once; the same selection is shared with ZIP processing. Review the selected bands and processing options, then click **Stack bands and build pyramids**.

Each stack is saved beside its source bands using the folder name, for example `scene_folder.tif`. The first band in the selected combination defines the output grid; the other bands are aligned to it when their georeferencing differs. Internal GeoTIFF overview pyramids are built at the selected levels.

## Process ZIP archives

Choose a folder containing ZIP archives and click **Scan bands in ZIP / IMG_DATA folders**. The app reads raster filenames inside the archives, looks inside `IMG_DATA` when that Sentinel folder exists, and then shows the band-combination selector directly beneath the scan result. Select FCC, true color, or a custom combination; this setting is shared with folder processing and applies to every ZIP in the batch. Then click **Process all ZIP files in this folder**.

For Sentinel SAFE archives, only files under `IMG_DATA` are extracted and scanned. Matching bands are grouped across resolution subfolders such as `R10m` and `R20m`. If an archive contains multiple complete band sets or granules, the app creates a separate stack for each set instead of failing. A ZIP with one complete set produces `zip_name/zip_name.tif`; multiple sets produce uniquely named TIFFs inside the same output folder. LISS ZIP archives continue to use the LISS B2/B3/B4 combination.

The ZIP extraction is temporary. Outputs are written beside the archive in a folder named after the ZIP. Existing outputs are skipped unless overwrite is enabled.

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
