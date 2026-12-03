"""GUI form schema and validated argument lists for the existing command entrypoints."""
from dataclasses import dataclass
from pathlib import Path
import math
from gui_i18n import Language


@dataclass
class Field:
    key: str
    label: str
    kind: str = "text"
    default: object = ""
    options: tuple = ()
    required: bool = False
    advanced: bool = False
    tip: str = ""


def F(key, label, kind="text", default="", **kw):
    return Field(key, label, kind, default, **kw)


FEATURES = (("rgb", "RGB"), ("hsv", "HSV"), ("vegetation", "ExG・VARI"),
            ("texture", "テクスチャ"), ("edge", "エッジ"), ("elevation", "標高DEM"),
            ("terrain", "傾斜・起伏・TPI"), ("curvature", "曲率"), ("dsm", "DSM標高"))
REGION = [F("region", "対象範囲", "choice", "whole", options=(("whole", "画像全体"), ("bbox", "緯度経度で指定"), ("aoi", "GISデータで指定"))),
          F("bbox", "西経度 南緯度 東経度 北緯度", default="135 34 136 35", tip="WGS84の経度・緯度を4つ入力（例：135 34 136 35）。"),
          F("aoi", "対象範囲のGISデータ", "file", tip="SHP / GeoJSON / GPKG / KMLのポリゴン"),
          F("layer", "GISレイヤー名（必要時）")]
OUTPUT = F("out", "出力フォルダ（新規）", "output", required=True,
           tip="参照で親フォルダを選ぶと、日時付きの新規フォルダ名を設定します。既存の結果は上書きしません。")
CACHE = [F("cache_dir", "DEMタイルのキャッシュ", "folder", advanced=True),
         F("tile_limit", "DEMタイル数の上限", "int", "2000", advanced=True),
         F("terrain_max_cells", "地形グリッドのセル上限", "int", "2000000", advanced=True)]

ACTIONS = {
 "cluster": dict(title="教師なし分類", subtitle="オルソ画像の特徴量からクラスタを作成します。クラス名は後で意味付けします。", fields=[
    F("image", "オルソ画像（GeoTIFF）", "file", required=True), OUTPUT, *REGION,
    F("algorithm", "分類方法", "choice", "kmeans", options=(("kmeans", "MiniBatchKMeans（標準）"), ("gmm", "GMM（混合ガウスモデル）"))),
    F("features", "使用する特徴量", "features", ["rgb", "vegetation", "texture", "edge"]),
    F("dsm", "DSM（GeoTIFF、任意）", "file", tip="DSM標高を選択した場合に指定します。標高単位mの1バンドGeoTIFFを使用します。"),
    F("clusters", "分類するクラスタ数 k", "int", "15", tip="目安：まずはk=5～20程度で設定してください。データや目的に応じて調整できます。"),
    F("k_search_enabled", "複数のkを比較する", "bool", False),
    F("k_min", "比較する最小k", "int", "1"), F("k_max", "比較する最大k", "int", "20"),
    F("k_search_only", "kの比較だけ行う（分類画像を作らない）", "bool", False),
    F("samples", "学習標本の上限（画素）", "int", "50000"),
    F("dem_source", "DEMの取得方法", "choice", "DEM5A", options=(("DEM5A", "DEM5Aのみ"), ("DEM1A", "DEM1A優先 → なければDEM5A"))),
    F("terrain_resolution", "地形量の計算間隔（m）", "float", "5"),
    F("sieve_area_m2", "小領域除去の面積（m²、0＝無効）", "int", "0"),
    F("k_repeats", "kごとの試行回数", "int", "3", advanced=True),
    F("silhouette_samples", "シルエット評価の標本数", "int", "2000", advanced=True),
    F("k_plot_samples", "PCA図の表示標本数", "int", "3000", advanced=True),
    F("gmm_covariance", "GMMの共分散", "choice", "diag", options=(("diag", "対角（軽量）"), ("full", "フル（特徴量間の相関を考慮）")), advanced=True),
    F("gmm_n_init", "GMMの初期化回数", "int", "3", advanced=True),
    F("gmm_max_iter", "GMMの反復回数の上限", "int", "100", advanced=True),
    F("gmm_reg_covar", "GMMの共分散の正則化", "float", "0.000001", advanced=True),
    F("gmm_probability", "最大所属確率を出力する（GMM）", "bool", False, advanced=True,
      tip="cluster_probability.tifを追加出力します。所属確率は植生分類の正解確率ではありません。小領域除去前の分類に対応します。"),
    F("bands", "RGBバンド番号", default="1 2 3", advanced=True),
    F("rgb_max", "RGBの最大値（空欄＝自動）", "float", advanced=True),
    F("image_windows", "画像の近傍幅（m）", default="1 3", advanced=True),
    F("terrain_windows", "地形の近傍幅（m）", default="15 45", advanced=True),
    F("group_weights", "特徴量の重み（例：terrain=0.5）", advanced=True),
    F("dem_weight", "標高の重み", "float", "0.5", advanced=True),
    F("clip_percentiles", "外れ値処理の百分位（下限 上限）", default="0.5 99.5", advanced=True),
    F("terrain_crs", "地形計算の座標系（空欄＝自動）", advanced=True),
    F("aoi_crs", "対象範囲の座標系の補正（必要時）", advanced=True),
    F("entropy_bins", "テクスチャの階調数", "int", "16", advanced=True),
    F("edge_threshold", "エッジのしきい値", "float", "0.1", advanced=True),
    F("vari_epsilon", "VARI分母の下限", "float", "0.02", advanced=True),
    F("block_size", "処理ブロック幅（画素）", "int", "256", advanced=True),
    F("sieve_connectivity", "小領域の連結", "choice", "8", options=(("4", "4近傍"), ("8", "8近傍")), advanced=True),
    F("cache_days", "DEMキャッシュ有効日数", "float", "7", advanced=True),
    F("seed", "乱数の種", "int", "42", advanced=True), *CACHE,
    F("dem_only", "DEMのみ取得する（分類しない）", "bool", False, advanced=True)]),
 "export": dict(title="意味付け・GIS出力", subtitle="クラスタ名CSVを編集し、意味付け済みのラスタとポリゴンを作成します。", fields=[
    F("classification", "分類ラスタ（小領域除去済みも可）", "file", required=True),
    F("labels", "クラス名CSV", "file", required=True), OUTPUT,
    F("raster_format", "ラスタ形式", "choice", "tif", options=(("tif", "GeoTIFF"), ("png", "PNG＋位置情報ファイル"))),
    F("vector_format", "ベクタ形式", "choice", "geojson", options=(("geojson", "GeoJSON"), ("gpkg", "GPKG（大規模データの場合に推奨）"), ("shp", "Shapefile"))),
    F("unlabeled", "名前が空欄のクラス", "choice", "error", options=(("error", "エラーにする"), ("keep", "番号を残す"), ("nodata", "NoDataにする"))),
    F("name_column", "クラス名の列名", default="class_name", advanced=True)]),
 "train": dict(title="モデル学習", subtitle="意味付け・確認済みの分類を教師にして学習します。評価結果とグラフも保存します。", fields=[
    F("features", "特徴量画像（features.tif）", "file", required=True),
    F("feature_config", "特徴量設定（run_info.json）", "file", required=True),
    F("labels", "教師データ（TIFF または GPKG等）", "file", required=True),
    F("classes", "意味クラス対応表（class_mapping.csv）", "file", required=True), OUTPUT,
    F("algorithm", "学習アルゴリズム", "choice", "rf", options=(("rf", "ランダムフォレスト"), ("svm", "SVM"), ("lightgbm", "LightGBM"))),
    F("trials", "パラメータの探索回数", "int", "20"), F("cv", "交差検証の分割数", "int", "3"),
    F("spatial_block_m", "空間ブロックの大きさ（m）", "float", "200"),
    F("test_percent", "最終評価に使うブロックの割合（％）", "float", "20"),
    F("samples_per_class", "各クラスの標本上限（空欄＝標準値）", "int", advanced=True),
    F("buffer_m", "境界の除外幅（m、空欄＝自動）", "float", advanced=True),
    F("label_layer", "教師ポリゴンのレイヤー名", advanced=True),
    F("class_field", "教師ポリゴンのクラス列", "choice", "class_id", options=(("class_id", "class_id（番号）"), ("class_name", "class_name（名前）")), advanced=True),
    F("jobs", "探索の並列数", "int", "1", advanced=True), F("seed", "乱数の種", "int", "42", advanced=True),
    F("no_plots", "評価グラフを作成しない", "bool", False, advanced=True)]),
 "predict": dict(title="新画像の分類", subtitle="保存した学習モデルの特徴量設定を使って、新しい画像を分類します。", fields=[
    F("model", "学習モデル（model.joblib）", "file", required=True,
      tip="このツールで作成した信頼できるモデルを指定してください。"),
    F("image", "新しいオルソ画像（GeoTIFF）", "file", required=True), OUTPUT, *REGION,
    F("dsm", "新画像のDSM（必要時）", "file", tip="DSMを使って学習したモデルでは、新画像に対応するDSMが必要です。"),
    F("sieve_area_m2", "小領域除去の面積（m²、0＝無効）", "int", "0"),
    F("allow_resolution_change", "地上画素サイズの違いを許可する", "bool", False, advanced=True),
    F("block_size", "処理ブロック幅（画素）", "int", "256", advanced=True),
    F("cache_days", "DEMキャッシュ有効日数", "float", "7", advanced=True),
    F("cache_dir", "DEMタイルのキャッシュ", "folder", advanced=True),
    F("tile_limit", "DEMタイル数の上限（空欄＝モデル設定）", "int", advanced=True),
    F("terrain_max_cells", "地形セル上限（空欄＝モデル設定）", "int", advanced=True)]),
 "sieve": dict(title="小領域除去", subtitle="作成済みの分類ラスタに小領域除去を適用します。元のラスタを保持します。", fields=[
    F("classification", "分類ラスタ", "file", required=True), OUTPUT,
    F("area_m2", "小領域除去の面積（m²）", "int", "10"),
    F("connectivity", "連結の判定", "choice", "8", options=(("4", "4近傍"), ("8", "8近傍")))]),
 "features": dict(title="特徴量の再計算", subtitle="以前の設定で特徴量を再作成します。k-meansは実行しません。", fields=[
    F("image", "オルソ画像（GeoTIFF）", "file", required=True),
    F("feature_config", "特徴量設定（run_info.json）", "file", required=True), OUTPUT,
    F("dsm", "DSM（必要時）", "file", tip="元の特徴量にDSMが含まれる場合、この画像に対応するDSMを指定してください。"),
    F("region", "対象範囲", "choice", "saved", options=(("saved", "保存済み設定を使う"), ("whole", "画像全体"), ("bbox", "緯度経度で指定"), ("aoi", "GISデータで指定"))),
    *REGION[1:],
    F("cache_dir", "DEMタイルのキャッシュ", "folder", advanced=True),
    F("tile_limit", "DEMタイル数の上限（空欄＝保存済み設定）", "int", advanced=True),
    F("terrain_max_cells", "地形セル上限（空欄＝保存済み設定）", "int", advanced=True)]),
 "paddy_candidates": dict(title="農地候補の作成",subtitle="全クラスを対象に区画候補を作成します。元の植生図は変更しません。",fields=[
    F("image","オルソ画像（GeoTIFF）","file",required=True),
    F("classification","意味付け済み植生図（GeoTIFF）","file",required=True),
    F("classes","意味クラス対応表（class_mapping.csv）","file",required=True),OUTPUT,
    F("parcels","既存の区画GIS（任意）","file",tip="空欄なら画像境界から区画候補を作成します。指定時はその区画を計測します。"),
    F("resolution","区画解析の画素サイズ（m）","float","0.5"),
    F("auto_resolution","セル上限に合わせて解析画素サイズを自動調整する","bool",True,
        tip="標準は有効です。広い範囲では解析画素を粗くしてセル上限内に収めます。実際のサイズはログとpaddy_info.jsonに記録します。元の画像と植生図の解像度は変更しません。"),
    F("auto_seed_area","区画の種が多い場合に自動調整する","bool",True,
        tip="画像から作る区画の種が上限を超える場合、面積が大きい種を優先し、同面積の種は画像内の順に均等に間引きます。区画が統合されたり一部が候補にならない場合があります。既存の区画GISには適用しません。"),
    F("min_area","候補面積の下限（m²）","float","50"),F("max_area","候補面積の上限（m²）","float","50000"),
    F("min_rect","候補の矩形度の下限","float","0.7"),F("max_aspect","候補の縦横比の上限","float","8"),
    F("score_threshold","候補スコアの下限","float","0.55"),
    F("parcel_layer","区画GISのレイヤー名","text",advanced=True),
    F("max_cells","区画解析グリッドのセル上限","int","12000000",advanced=True),
    F("max_parcels","区画数の上限","int","50000",advanced=True),
    F("boundary_threshold","画像境界のしきい値","float","0.08",advanced=True),
    F("gap_m","境界の隙間を閉じる距離（m）","float","0.5",advanced=True),
    F("seed_inset_m","区画内部の境界からの距離（m）","float","1",advanced=True),
    F("seed_area","区画内部の最小面積（m²）","float","10",advanced=True),
    F("green_threshold","緑画素のExGしきい値","float","0.05",advanced=True),
    F("context_m","周辺農地を調べる距離（m）","float","20",advanced=True),
    F("farm_classes","周辺農地のクラス番号（空欄＝名前から推定）",advanced=True),
    F("bands","RGBバンド番号",default="1 2 3",advanced=True),
    F("rgb_max","RGBの最大値（空欄＝自動）","float",advanced=True)]),
 "paddy_merge": dict(title="農地の反映・統合",subtitle="画像解析や公共GISから確認した区画を、新しい植生図へ反映します。",fields=[
    F("classification","意味付け済み植生図（GeoTIFF）","file",required=True),
    F("classes","意味クラス対応表（class_mapping.csv）","file",required=True),
    F("candidates","確認する区画（GPKG）","file",required=True),OUTPUT,
    F("paddy_name","未指定区画の既定クラス名",default="農地",required=True,tip="区画ごとの割り当て先クラスを優先します。空欄の採用区画には、この名前を使います。"),
    F("raster_format","ラスタ形式","choice","tif",options=(("tif","GeoTIFF"),("png","PNG＋位置情報ファイル"))),
    F("vector_format","ベクタ形式","choice","gpkg",options=(("gpkg","GPKG（大規模データの場合に推奨）"),("geojson","GeoJSON"),("shp","Shapefile")))])
}


TRANSPORT_PREPARE = {"source", "osm_file", "xml_roads", "xml_railways", "image", "road_name", "rail_name", "roads", "rails",
    "priority", "use_width", "width_scale", "rail_width", "include_track", "include_subway", "keep_tunnels",
    "include_composition", "snap_m", "max_width", "surface_join_m", "context_m", "max_parcels", "timeout", "cache_dir"}
TRANSPORT_OSM = {"osm_file", "use_width", "width_scale", "include_track", "include_subway", "keep_tunnels", "timeout", "cache_dir"}
TRANSPORT_GSI = {"xml_roads", "xml_railways", "include_composition", "snap_m", "max_width", "surface_join_m"}


def transport_enabled(key, values):
    preparing = values.get("operation", "prepare") == "prepare"
    if key in TRANSPORT_PREPARE:
        if key in ('xml_roads','include_composition','snap_m','max_width','surface_join_m') and not values.get('roads',True):
            return False
        if key in ('xml_railways','rail_width') and not values.get('rails',True):
            return False
        return preparing and (key not in TRANSPORT_OSM or values.get("source") == "osm") and (key not in TRANSPORT_GSI or values.get("source") == "gsi")
    if key in ("candidates", "raster_format", "vector_format"):
        return not preparing
    return True


ACTIONS["transport"] = dict(title="道路・鉄道の反映・統合",subtitle="データ源を選んで候補を作成し、確認・採用した道路や鉄道を新しい植生図に反映します。",fields=[
    F("operation","作業","choice","prepare",options=(("prepare","1. 候補を作成"),("merge","2. 採用候補を統合"))),
    F("classification","意味付け済み植生図（GeoTIFF）","file",required=True),
    F("classes","意味クラス対応表（class_mapping.csv）","file",required=True),OUTPUT,
    F("source","道路・鉄道のデータ源","choice","osm",options=(("osm","OpenStreetMap（OSMnx）"),("gsi","国土地理院 基盤地図情報XML"))),
    F("osm_file","取得済みOSM（任意）","file",tip="空欄ならOSMnxで取得します。ローカルの.osm XML、または参考スクリプトのroads/railwaysレイヤーを含むGPKGも使用できます。"),
    F("xml_roads","道路縁XML（ファイル／フォルダ）","path",tip="道路縁のXMLファイル、または展開済みフォルダを指定します。サブフォルダも検索します。"),
    F("xml_railways","鉄道中心線XML（ファイル／フォルダ）","path",tip="RailCL等の中心線XMLを指定します。鉄道の全幅の半分ずつ中心線の左右へ広げます。"),
    F("image","背景のオルソ画像（任意）","file"),
    F("roads","道路を含める","bool",True),F("rails","鉄道を含める","bool",True),
    F("road_name","道路のクラス名",default="道路"),F("rail_name","鉄道のクラス名",default="鉄道"),
    F("priority","道路と鉄道が重なる場所","choice","railway",options=(("railway","鉄道を優先"),("road","道路を優先"))),
    F("candidates","確認済み候補（GPKG）","file"),
    F("raster_format","ラスタ形式","choice","tif",options=(("tif","GeoTIFF"),("png","PNG＋位置情報ファイル"))),
    F("vector_format","ベクタ形式","choice","gpkg",options=(("gpkg","GPKG（大規模データの場合に推奨）"),("geojson","GeoJSON"),("shp","Shapefile"))),
    F("use_width","OSMの幅属性を優先する","bool",True,advanced=True),
    F("width_scale","OSMの推定幅の倍率","float","1",advanced=True),
    F("rail_width","鉄道の全幅（m）","float","10",advanced=True,tip="中心線の左右に全幅の半分ずつ広げます。道路縁XMLの道路面には適用しません。"),
    F("include_track","OSMの農道・林道（track）を含める","bool",False,advanced=True),
    F("include_subway","OSMの地下鉄種別も対象にする","bool",False,advanced=True),
    F("keep_tunnels","OSMの地下・トンネル区間も含める","bool",False,advanced=True),
    F("include_composition","XMLの道路構成線も道路面推定に使う","bool",False,advanced=True),
    F("snap_m","XMLの座標丸め間隔（m、0で無効）","float","0",advanced=True,tip="頂点を格子に丸めます。必ずしも線の隙間を接続できず、境界位置も変化するため通常は0です。"),
    F("max_width","向かい合う道路縁の最大間隔（m）","float","30",advanced=True,tip="近接し、ほぼ平行に向かい合う道路縁の間を道路候補にします。幅の狭い敷地も候補になる場合があるため、写真で道路側を確認してください。"),
    F("surface_join_m","XML道路面の微小隙間補正（m、0で無効）","float","0.05",advanced=True,tip="推定面のごく小さな隙間を接続します。境界形状も変わるため、厳密に比較する場合は0にしてください。"),
    F("context_m","周囲も読み込む距離（m）","float","100",advanced=True),
    F("max_parcels","候補数の上限","int","50000",advanced=True),
    F("timeout","OSM取得のタイムアウト（秒）","int","90",advanced=True),
    F("cache_dir","OSM取得データのキャッシュ","folder",advanced=True)])


ACTIONS['forest']=dict(title='森林GISの反映・統合',subtitle='森林GISの樹種ポリゴンを取り込み、樹種と解析樹種からクラス名を提案し、採用した区画を反映します。',fields=[
    F('classification','意味付け済み植生図（GeoTIFF）','file',required=True),
    F('classes','意味クラス対応表（class_mapping.csv）','file',required=True),
    F('candidates','確認する森林区画（GPKG）','file',required=True),OUTPUT,
    F('forest_name','未指定区画の既定クラス名',default='森林',required=True,tip='区画ごとの割り当て先クラスを優先します。空欄の採用区画には、この名前を使います。'),
    F('raster_format','ラスタ形式','choice','tif',options=(('tif','GeoTIFF'),('png','PNG＋位置情報ファイル'))),
    F('vector_format','ベクタ形式','choice','gpkg',options=(('gpkg','GPKG（大規模データの場合に推奨）'),('geojson','GeoJSON'),('shp','Shapefile')))])


def defaults(action):
    return {field.key: field.default.copy() if isinstance(field.default, list) else field.default for field in ACTIONS[action]["fields"]}


def build_arguments(action, supplied, validate_paths=True, language="ja"):
    t = Language(language).t
    if action not in ACTIONS:
        raise ValueError(t("不明な処理です。"))
    values = defaults(action)
    if action=='transport' and supplied.get('xml_folder') and not supplied.get('xml_roads'):
        supplied=dict(supplied,xml_roads=supplied['xml_folder'])
    values.update(supplied)
    arguments = []
    region = values.get("region")
    search = bool(values.get("k_search_enabled"))
    for field in ACTIONS[action]["fields"]:
        key, value = field.key, values.get(field.key, "")
        if action == "transport" and not transport_enabled(key, values):
            continue
        if key in ("region", "k_search_enabled", "k_min", "k_max"):
            continue
        if key.startswith("gmm_") and action == "cluster" and values.get("algorithm") != "gmm":
            continue
        if key == "dsm" and action == "cluster" and "dsm" not in values.get("features", []):
            continue
        if key in ("bbox", "aoi", "layer") and (key == "bbox" and region != "bbox" or key in ("aoi", "layer") and region != "aoi"):
            continue
        if key in ("k_search_only", "k_repeats", "silhouette_samples", "k_plot_samples") and not search:
            continue
        if field.kind == "bool":
            if value:
                arguments.append("--"+key.replace("_", "-"))
            continue
        if field.kind == "features":
            if not value or set(value)-{code for code, _ in FEATURES}:
                raise ValueError(t("特徴量を1つ以上選択してください。"))
            arguments += ["--features", ",".join(value)]
            continue
        value = str(value).strip()
        if not value:
            transport_required=action=='transport' and (key=='candidates' and values.get('operation')=='merge' or
                key in ('xml_roads','xml_railways') and values.get('operation')=='prepare' and values.get('source')=='gsi')
            if (field.required or transport_required or key == "aoi" and region == "aoi" or key == "bbox" and region == "bbox"
                    or key == "dsm" and action == "cluster" and "dsm" in values.get("features", [])):
                raise ValueError(t("{label}を指定してください。", label=t(field.label)))
            continue
        if field.kind in ("int", "float"):
            try:
                number = int(value) if field.kind == "int" else float(value)
                if not math.isfinite(number):
                    raise ValueError()
            except (ValueError, OverflowError):
                raise ValueError(t("{label}に正しい数値を入力してください。", label=t(field.label))) from None
        if field.kind == "choice" and value not in {code for code, _ in field.options}:
            raise ValueError(t("{label}の選択が不正です。", label=t(field.label)))
        if validate_paths:
            if field.kind == "file" and not Path(value).is_file():
                raise ValueError(t("{label}が見つかりません。\n{path}", label=t(field.label), path=value))
            if field.kind == "path" and not Path(value).exists():
                raise ValueError(t("{label}が見つかりません。\n{path}", label=t(field.label), path=value))
            if field.kind == "folder" and (field.required and not Path(value).is_dir()):
                raise ValueError(t("{label}が見つかりません。", label=t(field.label)))
            if field.kind == "output" and Path(value).exists():
                raise ValueError(t("出力フォルダは新しい名前を指定してください。既存の結果は上書きしません。"))
        if key == "test_percent":
            if not 0 < float(value) < 50:
                raise ValueError(t("最終評価の割合は0％より大きく50％未満にしてください。"))
            arguments += ["--test-fraction", str(float(value)/100)]
        elif key in ("bbox", "bands", "image_windows", "terrain_windows", "clip_percentiles"):
            parts = value.replace(",", " ").replace("、", " ").split()
            expected = {"bbox": 4, "bands": 3, "clip_percentiles": 2}.get(key)
            try:
                parsed = [int(part) if key == "bands" else float(part) for part in parts]
                if not parts or expected and len(parts) != expected or not all(math.isfinite(x) for x in parsed):
                    raise ValueError()
            except ValueError:
                raise ValueError(t("{label}の数値と個数を確認してください。", label=t(field.label))) from None
            arguments += ["--"+key.replace("_", "-"), *parts]
        elif key in ("image", "classification") and action in ("cluster", "export", "sieve"):
            arguments.insert(0, value)
        else:
            arguments += ["--"+key.replace("_", "-"), value]
    if search:
        try:
            low, high = int(values["k_min"]), int(values["k_max"])
            if not 1 <= low <= high <= 254:
                raise ValueError()
        except (ValueError, TypeError):
            raise ValueError(t("比較するkは1～254で、最小k≦最大kにしてください。")) from None
        if values.get("dem_only"):
            raise ValueError(t("k比較とDEMのみ取得は同時に指定できません。"))
        if values.get("k_search_only") and int(values.get("sieve_area_m2", 0)):
            raise ValueError(t("kの比較のみの場合、小領域除去の面積は0にしてください。"))
        arguments += ["--k-search", str(low), str(high)]
    if action == "features" and region == "whole":
        arguments.append("--whole-image")
    return arguments


def dispatch(action):
    # Static imports allow PyInstaller to discover all processing entrypoints.
    if action == "cluster":
        from classify_ortho import main
    elif action == "export":
        from export_classes import main
    elif action == "train":
        from train_model import main
    elif action == "predict":
        from predict_image import main
    elif action == "sieve":
        from sieve_clusters import main
    elif action == "plots":
        from plot_evaluation import main
    elif action == "features":
        from prepare_features import main
    elif action == "paddy_candidates":
        from paddy_candidates import main
    elif action == "paddy_merge":
        from paddy_merge import main
    elif action == "transport":
        from transport import main
    elif action == 'forest':
        from forest_gis import main
    else:
        raise ValueError("Unknown action")
    return main()
