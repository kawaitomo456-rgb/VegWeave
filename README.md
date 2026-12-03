# VegWeave v7.4

<img src="assets/VegWeave.png" alt="VegWeave icon" width="128">

航空写真・ドローンのオルソ画像とGISデータから植生・土地被覆図を作成するWindowsアプリです。
日本語・英語の画面に対応しています。

## 仕上がりのイメージ

![航空写真と植生・土地被覆図を並べた説明用イメージ](assets/vegetation_example.png)

左が航空写真、右が樹林・草地・水田・畑・裸地・構造物／道路・水域に色分けした図のイメージです。
この画像はAIで生成した架空の説明用イメージで、VegWeaveによる実際の解析結果ではありません。
水田・畑等の意味付けやGIS統合を含めた仕上がりを表現しています。実際の結果は入力画像・設定・確認内容により異なります。

## ダウンロード

このリポジトリの **Releases** から `VegWeave_Windows_v7_4.zip` をダウンロードしてください。
GitHubが自動表示する「Source code (zip)」はソースコードで、実行ファイルは含みません。

## 起動と説明書

Windows版ZIPをすべて展開し、`VegWeave/VegWeave.exe` を起動します。
`_internal` 等の同梱フォルダを一緒に保持してください。Pythonのインストールは不要です。

- [はじめに](使い方.txt)：最初に試す流れと説明書の案内
- [GUIの使い方](GUIの使い方.txt)：現在の10作業タブの操作
- [English guide](README_GUI_EN.txt)
- [教師あり学習](教師あり学習の使い方.txt)、[k比較](k比較の使い方.txt)
- [農地候補](農地候補の使い方.txt)、[公共GIS・筆ポリゴン](公共GIS・筆ポリゴンの使い方.txt)
- [道路・鉄道](道路・鉄道の使い方.txt)、[森林GIS](森林GISの使い方.txt)
- [技術資料](技術資料.txt)、[検証結果](検証結果.txt)、[変更履歴](変更履歴.txt)

## 主な機能

MiniBatchKMeans／GMM、複数kの比較、RGB・植生指標・模様・地形・任意DSMの特徴量、
RF／SVM／LightGBMの学習と評価、新画像の分類、小領域除去、クラス名編集、GIS出力、
農地・道路鉄道・森林GISの確認と統合に対応します。

## ソースから起動・ビルド

64bit Python 3.12を用意し、ソースフォルダで実行します。

```powershell
python -m pip install -r requirements-gui.txt -c requirements-locked.txt
python vegetation_app.py
python build_gui.py --dist dist --work build
```

ビルド結果は `dist/VegWeave/VegWeave.exe` です。
内部モジュール名は互換性のため保持しています。設定・ログは `%LOCALAPPDATA%/VegWeave` に保存します。
詳細は技術資料、第三者ライブラリの情報は `THIRD_PARTY_NOTICES.txt` と `licenses/` を参照してください。

## ライセンスと地理データ

VegWeave本体は [MIT License](LICENSE) で公開しています。
Copyright (c) 2026 kawaitomo456-rgb

利用・改変・商用利用・再配布が可能です。配布時には著作権表示とライセンス文を保持してください。
本ソフトウェアは無保証で提供されます。正式な条件は `LICENSE` を参照してください。
第三者ライブラリにはそれぞれのライセンスが適用されます。
`THIRD_PARTY_NOTICES.txt` と `licenses/` の通知・原文を保持してください。
OSM・国土地理院・公共GIS等のデータには、それぞれの出典表記と利用条件が適用されます。
このソース一式には、利用者の航空写真・教師データ・取得GIS・学習済みモデルは含みません。
