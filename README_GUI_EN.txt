VegWeave v7.4 — User guide
Documentation revised: 2 December 2026

GETTING STARTED
Extract the entire Windows ZIP, then launch VegWeave/VegWeave.exe.
Keep _internal and the other supplied folders together. Python is not required.
Choose Japanese or English in the GUI. Settings are restored between sessions;
each task tab has a reset button. Use a new output directory for each run.

QUICK WORKFLOW
1. Supply a georeferenced RGB orthomosaic (GeoTIFF).
2. Run Unsupervised classification on a small area first. MiniBatchKMeans is the
   default; GMM is optional. Start with RGB alone to inspect the basic result.
3. Inspect clusters.tif in QGIS, then edit names in Class labels & GIS export.
4. Export classified.tif and class_mapping.csv. Keep the matching pair together.
5. Optionally train a model, remove small regions or integrate reviewed GIS data.

THE TEN TASK TABS
1. Unsupervised classification
   Specify an image and optional AOI (west longitude, south latitude, east
   longitude, north latitude in WGS84, or a GIS file). Start with k around 5–20.
   Available features include RGB, HSV, ExG/VARI, texture, edges, terrain and DSM.
   Image/terrain neighbourhood widths are in metres; multiple widths are allowed.
   Optional k comparison writes separate elbow/information-criterion and mean
   silhouette charts, plus PCA sample plots and centres, under k_search/.
   It does not automatically change the k used for the final classification.
   No per-cluster silhouette band diagrams are produced.
   Main outputs: clusters.tif, class_labels.csv, features.tif, run_info.json.

2. Class labels & GIS export
   Edit class names in the application. Equal names are merged into one semantic
   class; semantic IDs may differ from original cluster IDs.
   Raster default: GeoTIFF; PNG is optional and needs its georeferencing files.
   Vector default: GeoJSON; choose GPKG for large results, or SHP if required.
   Outputs include classified.*, class_mapping.csv and export_info.json.

3. Train a model
   Select matching features and semantic labels. Raster labels must match the
   feature grid; vector labels need class_id/class_name attributes and a CRS.
   Choose Random Forest, SVM or LightGBM. Defaults: 20 tuning trials, 3-fold CV,
   200 m spatial blocks, 20% of blocks held out. This is not exactly 20% of pixels.
   Per-class sample caps default to 2,000 for RF/LightGBM and 500 for SVM.
   Samples are selected across valid labelled pixels, then split by spatial block.
   The buffer must be nonnegative and strictly below half the block width.
   There is no class-exclusion checkbox: use a copy of the teacher raster with
   unwanted class pixels set to 0/NoData, or omit unwanted training polygons.
   Deleting CSV rows alone does not exclude labelled pixels.
   Outputs: model.joblib, training_info.json, confusion_matrix.csv,
   tuning_results.csv, sample_locations.csv and optional feature_importance.csv.
   PNG/SVG evaluation charts are created automatically under evaluation_plots/.
   Metrics describe agreement with the teacher data, not independent field truth.

4. Classify a new image
   Load model.joblib and a new orthomosaic. The stored feature recipe is reused.
   A DSM-trained model needs an appropriate DSM for the new image too.
   Significant pixel-size changes can require explicit permission in the settings.
   Outputs: prediction.tif, class_labels.csv, features.tif, prediction_info.json.

5. Remove small regions
   Available for cluster, semantic and supervised results. Set a minimum area in
   whole square metres; the standalone default is 10 m² with 8-connectivity.
   Output is named clusters_sieved.tif for all input types. Originals are kept.
   Inspect sieve_changes.tif and the audit files. Geographic-CRS area is an estimate.

6. Rebuild features
   Recompute features.tif and run_info.json with a revised feature configuration.
   Changing the feature recipe requires retraining before model use.

7. Create farmland candidates
   Supply the semantic raster, its class mapping and RGB image; optionally use
   existing parcel polygons. All semantic classes are eligible, not only water.
   Shape, vegetation/row texture and context support proposals; review is required.
   Default analysis spacing is 0.5 m, automatically coarsened above 12 million cells.
   Area/shape thresholds mark suggestions; out-of-range parcels remain in the table.
   Seed-area limits and final candidate-area thresholds have different purposes.
   Output: paddy_candidates.gpkg and its companion files. All start unreviewed.

8. Integrate adopted farmland
   Review candidates, assign target classes and adopt selected parcels. Batch
   actions help with large sets. Pending/rejected parcels are not integrated.
   Import downloaded public agricultural GIS through this tab's import button.
   Japanese land_type 100/田 maps to 水田 and 200/畑 to 畑; confirm field mappings.
   Values not inspected/mapped remain unassigned. Public GIS is a proposal source,
   not automatically verified current land use. Main output: vegetation_with_paddy.*.

9. Integrate roads and railways
   Choose either OSM or GSI XML as the source, prepare candidates, review, then merge.
   OSM supports online retrieval and local line data. Line buffers use widths;
   overlapping road masks or railway masks are dissolved within each kind.
   GSI roads and railways have separate file/folder inputs. Roads use paired road
   edges; railways use centreline buffers. Closed diagnostic faces are not roads.
   Set road/rail overlap priority explicitly; it does not infer bridge visibility.
   Main output: vegetation_with_transport.*. Keep candidate metadata and lineage.

10. Integrate forest GIS
    Import a downloaded GPKG polygon layer. For each feature, use a valid species
    attribute, then the analysis-species attribute if the first is missing/invalid.
    Numeric codes are not guessed as species. Species groups retain source names.
    Optional value mapping defaults to the original valid text, including unseen
    valid values. Inspect names, source attributes and survey year before adoption.
    All features start unreviewed. Main output: vegetation_with_forest.*.

DEM AND OPTIONAL DSM
DEM retrieval uses Geospatial Information Authority of Japan elevation tiles.
DEM5A mode uses DEM5A only. DEM1A mode prefers DEM1A and fills gaps with DEM5A.
Uncovered cells remain missing. Terrain defaults: 5 m grid, 2 million cells,
2,000 tiles. Increase terrain spacing or reduce the AOI if limits are exceeded.
This terrain grid is not automatically coarsened like the farmland analysis grid.
A georeferenced, single-band DSM in metres can be selected as an optional feature.
DSM is surface elevation, not automatically canopy height above the ground.

REVIEWED GIS INTEGRATION
Keep candidate GPKGs, their .paddy.json metadata and the original candidate folder.
Adopted regions overwrite valid base pixels; NoData remains unchanged. Later
integrations take precedence, so choose the order and use the latest raster and
class_mapping.csv when creating the next candidates. NoData=0, up to 255 classes.
Overlaps of different adopted target classes stop integration and produce
parcel_conflicts.csv and parcel_conflicts.gpkg. Fix decisions or boundaries.
Same-class overlaps are allowed. Check coarse previews against full data in QGIS.

TROUBLESHOOTING AND STORAGE
Large rasters still require a full scan when sample counts are small. Use an AOI
and inspect a small test before processing a large orthomosaic.
If GeoJSON is too large to open, export GPKG instead.
If a training buffer is too large, increase spatial block size or reduce the buffer
without ignoring the spatial range of the features. Each split needs every class.
Settings/logs default to %LOCALAPPDATA%\VegWeave. Old VegetationMapper settings
are read on first use if no new settings exist. VEGWEAVE_HOME overrides the location;
legacy VEGETATION_APP_HOME is also supported, with lower priority.
For dependencies see THIRD_PARTY_NOTICES.txt and licenses/.

LICENSE
VegWeave is licensed under the MIT License.
Copyright (c) 2026 kawaitomo456-rgb
Keep the copyright and license notices when distributing the software.
Third-party libraries and geographic data retain their own licenses and terms.
