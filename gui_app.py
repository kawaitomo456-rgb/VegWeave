"""Japanese desktop forms, a CSV class-name editor, settings and live job logs."""
import codecs
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PySide6.QtCore import Qt, QTimer, QSize, QTranslator, QLibraryInfo, QLocale
from PySide6.QtGui import QDesktopServices, QFont, QFontDatabase, QIcon
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog,
    QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QSplitter, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget)

from gui_jobs import ACTIONS, FEATURES, build_arguments, defaults, transport_enabled
from gui_i18n import Language
from vegetation_app import application_home,settings_restore_path,APP_NAME

VERSION = "7.4"


def application_icon():
    """Resolve the bundled icon beside this module in source and frozen builds."""
    return QIcon(str(Path(__file__).resolve().parent / "assets" / "VegWeave.ico"))


class Localized:
    def setup_text(self, language):
        self.i18n = language
        self.text_bindings = []

    def t(self, text, **values):
        return self.i18n.t(text, **values)

    def bind_text(self, widget, source, method="setText", suffix=""):
        self.text_bindings.append((widget, source, method, suffix))
        getattr(widget, method)(self.t(source)+suffix)
        return widget

    def refresh_text(self):
        for widget, source, method, suffix in self.text_bindings:
            getattr(widget, method)(self.t(source)+suffix)


class TaskForm(QWidget, Localized):
    def __init__(self, action, language=None):
        super().__init__()
        self.setup_text(language or Language())
        self.reset_callback = None
        self.action, self.controls = action, {}
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        title = self.bind_text(QLabel(), ACTIONS[action]["title"])
        title.setObjectName("pageTitle")
        header.addWidget(title, 1)
        if action == "export":
            self.edit_csv_button = self.bind_text(QPushButton(), "クラス名CSVを編集…")
            self.edit_csv_button.setObjectName("primary")
            self.edit_csv_button.clicked.connect(self.edit_csv)
            header.addWidget(self.edit_csv_button)
        if action in ("paddy_candidates","paddy_merge","transport","forest"):
            self.review_button=self.bind_text(QPushButton(),"候補を確認・選択…")
            self.review_button.setObjectName("primary")
            self.review_button.clicked.connect(self.review_candidates)
            header.addWidget(self.review_button)
        if action in ("paddy_merge","forest"):
            self.public_gis_button=self.bind_text(QPushButton(),"森林GISを取り込む…" if action=='forest' else "公共GISを取り込む…")
            self.public_gis_button.clicked.connect(self.import_public_gis)
            header.addWidget(self.public_gis_button)
        self.reset_button = self.bind_text(QPushButton(), "初期設定に戻す")
        self.reset_button.clicked.connect(lambda: self.reset_defaults())
        header.addWidget(self.reset_button)
        layout.addLayout(header)
        subtitle = self.bind_text(QLabel(), ACTIONS[action]["subtitle"])
        subtitle.setWordWrap(True)
        subtitle.setObjectName("subtitle")
        layout.addWidget(subtitle)
        scroll = self.scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        body = QVBoxLayout(content)
        basic = QFormLayout()
        basic.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        basic.setVerticalSpacing(12)
        advanced_box = self.advanced_box = self.bind_text(QGroupBox(), "詳細設定を表示", "setTitle")
        advanced_box.setCheckable(True)
        advanced_box.setChecked(False)
        advanced_wrap = QVBoxLayout(advanced_box)
        advanced_content = QWidget()
        advanced = QFormLayout(advanced_content)
        advanced.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        advanced.setVerticalSpacing(12)
        advanced_wrap.addWidget(advanced_content)
        advanced_content.setVisible(False)
        advanced_box.toggled.connect(advanced_content.setVisible)
        body.addLayout(basic)
        body.addWidget(advanced_box)
        body.addStretch()
        for field in ACTIONS[action]["fields"]:
            row, control = self.make_control(field)
            self.controls[field.key] = control
            self.bind_text(row, field.tip, "setToolTip")
            row.setObjectName(f"field_{action}_{field.key}")
            label = self.bind_text(QLabel(), field.label, suffix=" *" if field.required else "")
            label.setWordWrap(True)
            label.setMinimumWidth(225)
            label.setMaximumWidth(250)
            (advanced if field.advanced else basic).addRow(label, row)
            if field.key == "clusters":
                note = self.bind_text(QLabel(), field.tip)
                note.setWordWrap(True)
                basic.addRow(note)
            if field.key == "dem_source":
                note = self.bind_text(QLabel(), "DEMには、国土地理院の標高タイルデータを使用します。")
                note.setWordWrap(True)
                basic.addRow(note)
            if field.key == "dsm":
                note = self.bind_text(QLabel(), "DSMは樹木・建物を含む表面の標高です。樹高ではありません。欠損部分は分類対象から除外します。")
                note.setWordWrap(True)
                basic.addRow(note)
            if field.key == "algorithm" and action == "cluster":
                note = self.bind_text(QLabel(), "GMMのk比較はAIC・BIC、平均シルエット、PCA図を出力します。所属確率は正解確率ではありません。")
                note.setWordWrap(True)
                basic.addRow(note)
        if not any(field.advanced for field in ACTIONS[action]["fields"]):
            advanced_box.hide()
        if action == "export":
            hint = self.bind_text(QLabel(), "大量のポリゴンを扱う場合は、GPKG形式を選択してください。")
            hint.setWordWrap(True)
            basic.addRow(hint)
        if action == "train":
            note = self.bind_text(QLabel(), "教師データの誤分類も学習します。写真等で確認・修正した分類を使ってください。")
            note.setWordWrap(True)
            basic.addRow(note)
        if action in ("paddy_candidates","paddy_merge"):
            note=self.bind_text(QLabel(),"候補スコアは確率ではありません。区画の境界と採用状態を写真で確認してください。採用した区画だけを別の植生図に反映します。")
            note.setWordWrap(True)
            basic.addRow(note)
        if action=='forest':
            note=self.bind_text(QLabel(),"先に植生図と対応表を指定し、「森林GISを取り込む…」からGPKGを選んでください。樹種の提案を確認・採用した後、実行して新しい植生図へ反映します。")
            note.setWordWrap(True);basic.addRow(note)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        self.rows = {field.key: self.findChild(QWidget, f"field_{action}_{field.key}") for field in ACTIONS[action]["fields"]}
        if action == "transport":
            note=self.bind_text(QLabel(),"選択したデータ源だけを使用します。XMLは向かい合う道路縁の間から道路面を推定します。写真で道路側を確認し、採用した候補だけを統合してください。")
            note.setWordWrap(True)
            basic.addRow(note)
            attribution=self.bind_text(QLabel(),"出典：© OpenStreetMap contributors（ODbL）／国土地理院 基盤地図情報。出典情報は結果にも保存します。")
            attribution.setWordWrap(True)
            basic.addRow(attribution)
        for key in ("region", "k_search_enabled", "operation", "source", "roads", "rails"):
            if key in self.controls:
                control = self.controls[key]
                (control.currentIndexChanged if key in ("region", "operation", "source") else control.toggled).connect(self.conditions)
        if action == "cluster":
            self.controls["features"]["dsm"].toggled.connect(self.conditions)
            self.controls["algorithm"].currentIndexChanged.connect(self.conditions)
        self.conditions()

    def make_control(self, field):
        if field.kind == "bool":
            widget = self.bind_text(QCheckBox(), "有効")
            widget.setChecked(bool(field.default))
            return widget, widget
        if field.kind == "choice":
            widget = QComboBox()
            for value, text in field.options:
                widget.addItem(self.t(text), value)
            widget.setCurrentIndex(max(0, widget.findData(field.default)))
            return widget, widget
        if field.kind == "features":
            row, checks = QWidget(), {}
            grid = QGridLayout(row)
            grid.setContentsMargins(0, 0, 0, 0)
            for index, (value, text) in enumerate(FEATURES):
                check = self.bind_text(QCheckBox(), text)
                check.setChecked(value in field.default)
                checks[value] = check
                grid.addWidget(check, index//3, index % 3)
            return row, checks
        entry = QLineEdit(str(field.default))
        self.bind_text(entry, field.label, "setAccessibleName")
        if field.tip:
            self.bind_text(entry, field.tip, "setPlaceholderText")
        if field.kind not in ("file", "folder", "output", "path"):
            return entry, entry
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(entry, 1)
        if field.kind=='path':
            for kind,label in (('file','ファイル…'),('folder','フォルダ…')):
                button=self.bind_text(QPushButton(),label)
                button.clicked.connect(lambda checked=False,kind=kind:self.browse(field,entry,kind))
                line.addWidget(button)
            return row,entry
        button = self.bind_text(QPushButton(), "参照…")
        button.setMinimumWidth(84)
        button.clicked.connect(lambda: self.browse(field, entry))
        line.addWidget(button)
        return row, entry

    def browse(self, field, entry, kind=None):
        current = entry.text().strip()
        parent = str(Path(current).parent) if current else str(Path.home()/"Documents")
        if (kind or field.kind) == "file":
            filters = ("XML (*.xml);;" if field.kind=='path' else '')+self.t("対応ファイル")+" (*.tif *.tiff *.png *.gpkg *.geojson *.json *.shp *.kml *.csv *.joblib *.xml *.osm);;"+self.t("すべてのファイル")+" (*)"
            chosen, _ = QFileDialog.getOpenFileName(self, self.t(field.label), parent, filters, options=QFileDialog.Option.DontUseNativeDialog)
        else:
            chosen = QFileDialog.getExistingDirectory(self, self.t("出力先の親フォルダを選択" if field.kind == "output" else field.label), parent, options=QFileDialog.Option.DontUseNativeDialog)
            if chosen and field.kind == "output":
                chosen = str(Path(chosen)/f"{self.action}_{datetime.now():%Y%m%d_%H%M%S}")
        if chosen:
            entry.setText(chosen)

    def values(self):
        result = {}
        for key, widget in self.controls.items():
            if isinstance(widget, dict):
                result[key] = [value for value, check in widget.items() if check.isChecked()]
            elif isinstance(widget, QCheckBox):
                result[key] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                result[key] = widget.currentData()
            else:
                result[key] = widget.text()
        return result

    def retranslate(self):
        self.refresh_text()
        for field in ACTIONS[self.action]["fields"]:
            if field.kind == "choice":
                widget = self.controls[field.key]
                widget.blockSignals(True)
                for index, (_, text) in enumerate(field.options):
                    widget.setItemText(index, self.t(text))
                widget.blockSignals(False)

    def reset_defaults(self, confirm=True):
        if confirm and QMessageBox.question(self, self.t("初期設定に戻す"), self.t(
            "この作業の設定と入力・出力パスを初期値に戻しますか？\n他の作業の設定や保存済みファイルは変更しません。"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return False
        self.apply_values(defaults(self.action))
        self.advanced_box.setChecked(False)
        self.scroll.verticalScrollBar().setValue(0)
        if self.reset_callback:
            self.reset_callback(self.action)
        return True

    def apply_values(self, values):
        if self.action=='transport' and values.get('xml_folder') and not values.get('xml_roads'):
            values=dict(values,xml_roads=values['xml_folder'])
        for key, value in values.items():
            widget = self.controls.get(key)
            if widget is None:
                continue
            if isinstance(widget, dict):
                for name, check in widget.items():
                    check.setChecked(name in value)
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                index = widget.findData(value)
                if index >= 0:
                    widget.setCurrentIndex(index)
            else:
                widget.setText(str(value))
        self.conditions()

    def conditions(self, *_):
        if self.action == "transport":
            values=self.values()
            for key,row in self.rows.items():
                row.setEnabled(transport_enabled(key,values))
        if self.action == "cluster":
            self.rows["dsm"].setEnabled(self.controls["features"]["dsm"].isChecked())
            for key in ("gmm_covariance", "gmm_n_init", "gmm_max_iter", "gmm_reg_covar", "gmm_probability"):
                self.rows[key].setEnabled(self.controls["algorithm"].currentData() == "gmm")
        region = self.controls.get("region")
        if region is not None:
            mode = region.currentData()
            for key in ("bbox", "aoi", "layer"):
                self.rows[key].setEnabled(mode == ("bbox" if key == "bbox" else "aoi"))
        if "k_search_enabled" in self.controls:
            enabled = self.controls["k_search_enabled"].isChecked()
            for key in ("k_min", "k_max", "k_search_only", "k_repeats", "silhouette_samples", "k_plot_samples"):
                self.rows[key].setEnabled(enabled)

    def review_candidates(self):
        if self.action=="transport":
            value=(self.controls["candidates"].text().strip() if self.controls["operation"].currentData()=="merge"
                else str(Path(self.controls["out"].text().strip())/"transport_candidates.gpkg"))
        elif self.action in ("paddy_merge","forest"):
            value=self.controls["candidates"].text().strip()
        else:
            value=str(Path(self.controls["out"].text().strip())/"paddy_candidates.gpkg")
        if not Path(value).is_file():
            value,_=QFileDialog.getOpenFileName(self,self.t("確認する区画を選択"),value,
                "GeoPackage (*.gpkg)",options=QFileDialog.Option.DontUseNativeDialog)
            if not value:
                return
        try:
            from paddy_review import PaddyReview
            dialog=PaddyReview(Path(value),self)
            if dialog.exec()==QDialog.DialogCode.Accepted:
                host=self.window()
                if self.action=="transport":
                    self.apply_values(dict(operation="merge",candidates=str(dialog.saved_path),
                        out=str(Path(value).parent.parent/("transport_merged_"+datetime.now().strftime("%Y%m%d_%H%M%S")))))
                    return
                if self.action=='forest':
                    self.controls['candidates'].setText(str(dialog.saved_path))
                    return
                merge=getattr(host,"forms",{}).get("paddy_merge")
                if merge is not None:
                    merge.controls["candidates"].setText(str(dialog.saved_path))
                    if self.action=="paddy_candidates":
                        merge.apply_values({key:self.controls[key].text() for key in ("classification","classes")})
                elif self.action=="paddy_merge":
                    self.controls["candidates"].setText(str(dialog.saved_path))
        except Exception as exc:
            QMessageBox.warning(self,self.t("区画を開けません"),str(exc))

    def import_public_gis(self):
        classification=self.controls["classification"].text().strip()
        classes=self.controls["classes"].text().strip()
        if not Path(classification).is_file() or not Path(classes).is_file():
            QMessageBox.warning(self,self.t("公共GISの取り込み"),self.t("先に意味付け済み植生図と意味クラス対応表を指定してください。"))
            return
        from public_gis_dialog import PublicGISDialog
        image=""
        candidates=getattr(self.window(),"forms",{}).get("paddy_candidates")
        if candidates is not None:
            image=candidates.controls["image"].text().strip()
        dialog=PublicGISDialog(classification,classes,image if Path(image).is_file() else "",self,forest=self.action=='forest')
        if dialog.exec()==QDialog.DialogCode.Accepted:
            self.controls["candidates"].setText(str(dialog.output_path))
            self.review_candidates()

    def edit_csv(self):
        value = self.controls["labels"].text().strip()
        if not Path(value).is_file():
            classification = self.controls["classification"].text().strip()
            initial = str(Path(classification).parent / "class_labels.csv") if classification else str(Path.home()/"Documents")
            value, _ = QFileDialog.getOpenFileName(self, self.t("編集するクラス名CSVを選択"),
                value or initial, "CSV (*.csv);;"+self.t("すべてのファイル")+" (*)",
                options=QFileDialog.Option.DontUseNativeDialog)
            if not value:
                return
        try:
            column = self.controls["name_column"].text().strip() or "class_name"
            dialog = ClassEditor(Path(value), self, name_column=column)
            self.controls["labels"].setText(value)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.controls["labels"].setText(str(dialog.saved_path))
        except Exception as exc:
            QMessageBox.warning(self, self.t("CSVを開けません"), str(exc))


class ClassEditor(QDialog, Localized):
    def __init__(self, path, parent=None, name_column="class_name"):
        super().__init__(parent)
        self.setup_text(getattr(parent, "i18n", Language()))
        self.setWindowTitle(self.t("クラス名を編集"))
        self.resize(720, 480)
        self.path, self.saved_path = path, None
        self.name_column = name_column
        for encoding in ("utf-8-sig", "cp932"):
            try:
                with path.open(encoding=encoding, newline="") as stream:
                    reader = csv.DictReader(stream)
                    self.rows = list(reader)
                    self.columns = reader.fieldnames or []
                break
            except UnicodeDecodeError:
                if encoding == "cp932":
                    raise
        if self.name_column not in self.columns:
            raise ValueError(self.t("CSVに{column}列が必要です。", column=self.name_column))
        layout = QVBoxLayout(self)
        filename = QLabel(str(path))
        filename.setWordWrap(True)
        filename.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(filename)
        explanation = QLabel(self.t("クラス名をダブルクリックして編集します。同じ名前のクラスは出力時に統合されます。"))
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.table = QTableWidget(len(self.rows), 3)
        self.table.setHorizontalHeaderLabels([self.t(text) for text in ("クラス番号", "画素数", "クラス名（編集可）")])
        for index, row in enumerate(self.rows):
            for col, text in enumerate((row.get("cluster_id", row.get("class_id", "")), row.get("pixel_count", ""), row[self.name_column])):
                item = QTableWidgetItem(text)
                if col != 2:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(index, col, item)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)
        if self.rows:
            self.table.setCurrentCell(0, 2)
        buttons = QHBoxLayout()
        cancel = QPushButton(self.t("キャンセル"))
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        buttons.addStretch()
        save = QPushButton(self.t("名前を付けて保存…"))
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        buttons.addWidget(save)
        layout.addLayout(buttons)

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, self.t("編集済みクラス名CSVを保存"), str(self.path.with_stem(self.path.stem+"_named")), "CSV (*.csv)", options=QFileDialog.Option.DontUseNativeDialog)
        if not path:
            return
        try:
            target = Path(path)
            for index, row in enumerate(self.rows):
                row[self.name_column] = self.table.item(index, 2).text().strip()
            temporary = target.with_name(target.name+".tmp")
            with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.columns)
                writer.writeheader()
                writer.writerows(self.rows)
            temporary.replace(target)
            self.saved_path = target
            self.accept()
        except Exception as exc:
            QMessageBox.warning(self, self.t("保存に失敗しました"), str(exc))


class MainWindow(QMainWindow, Localized):
    def __init__(self):
        super().__init__()
        self.setWindowIcon(application_icon())
        self.setup_text(Language())
        self.qt_translator = None
        self.resize(1180, 860)
        self.setMinimumSize(940, 680)
        self.process = None
        self.log_path = self.job_path = self.output_path = None
        self.log_offset = 0
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        self.navigation = QListWidget()
        self.navigation.setFixedWidth(205)
        for action in ACTIONS:
            self.navigation.addItem(ACTIONS[action]["title"])
            self.navigation.item(self.navigation.count()-1).setSizeHint(QSize(180, 48))
        layout.addWidget(self.navigation)
        right = QVBoxLayout()
        layout.addLayout(right, 1)
        settings = QHBoxLayout()
        settings.addWidget(QLabel(APP_NAME))
        settings.addStretch()
        for text, callback in (("設定を読み込む", self.load_project), ("設定を保存", self.save_project), ("使い方", self.help)):
            button = self.bind_text(QPushButton(), text)
            button.clicked.connect(callback)
            settings.addWidget(button)
        settings.addWidget(QLabel("言語 / Language"))
        self.language_picker = QComboBox()
        self.language_picker.addItem("日本語", "ja")
        self.language_picker.addItem("English", "en")
        self.language_picker.setAccessibleName("言語 / Language")
        self.language_picker.currentIndexChanged.connect(lambda: self.change_language(self.language_picker.currentData()))
        settings.addWidget(self.language_picker)
        right.addLayout(settings)
        splitter = QSplitter(Qt.Orientation.Vertical)
        self.stack = QStackedWidget()
        self.forms = {}
        for action in ACTIONS:
            form = TaskForm(action, self.i18n)
            form.reset_callback = lambda key: self.set_status("{title}を初期設定に戻しました。", title=ACTIONS[key]["title"])
            self.forms[action] = form
            self.stack.addWidget(form)
        splitter.addWidget(self.stack)
        log_box = QWidget()
        logs = QVBoxLayout(log_box)
        logs.setContentsMargins(0, 0, 0, 0)
        self.status = QLabel()
        self.set_status("準備完了。左から作業を選び、入力と出力先を指定してください。")
        self.status.setWordWrap(True)
        logs.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(7)
        logs.addWidget(self.progress)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(6000)
        self.bind_text(self.log, "処理の進捗・エラーはここに表示されます。", "setPlaceholderText")
        logs.addWidget(self.log)
        splitter.addWidget(log_box)
        splitter.setSizes([580, 180])
        right.addWidget(splitter, 1)
        footer = QHBoxLayout()
        self.open_output = self.bind_text(QPushButton(), "結果フォルダを開く")
        self.open_output.clicked.connect(lambda: self.open_path(self.output_path))
        footer.addWidget(self.open_output)
        self.open_log = self.bind_text(QPushButton(), "ログを開く")
        self.open_log.clicked.connect(lambda: self.open_path(self.log_path))
        footer.addWidget(self.open_log)
        footer.addStretch()
        self.stop_button = self.bind_text(QPushButton(), "停止")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.cancel)
        footer.addWidget(self.stop_button)
        self.run_button = self.bind_text(QPushButton(), "実行する")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.start)
        footer.addWidget(self.run_button)
        right.addLayout(footer)
        self.navigation.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.navigation.setCurrentRow(0)
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.poll)
        self.restore()
        self.change_language(self.i18n.code)

    def change_language(self, code):
        self.i18n.code = code if code in ("ja", "en") else "ja"
        application = QApplication.instance()
        if self.qt_translator is not None:
            application.removeTranslator(self.qt_translator)
            self.qt_translator.deleteLater()
            self.qt_translator = None
        if self.i18n.code == "ja":
            translator = QTranslator(self)
            directory = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
            if translator.load("qtbase_ja", directory):
                application.installTranslator(translator)
                self.qt_translator = translator
        QLocale.setDefault(QLocale("ja_JP" if self.i18n.code == "ja" else "en_US"))
        self.language_picker.blockSignals(True)
        self.language_picker.setCurrentIndex(self.language_picker.findData(self.i18n.code))
        self.language_picker.blockSignals(False)
        self.setWindowTitle(f"{APP_NAME} v{VERSION} — {self.t('植生・土地被覆分類')}")
        self.refresh_text()
        self.navigation.setFixedWidth(245 if self.i18n.code == "en" else 205)
        for index, (action, form) in enumerate(self.forms.items()):
            self.navigation.item(index).setText(self.t(ACTIONS[action]["title"]))
            form.retranslate()
        self.render_status()

    def set_status(self, source, **values):
        self.status_source, self.status_values = source, values
        self.render_status()

    def render_status(self):
        values = dict(self.status_values)
        if "title" in values:
            values["title"] = self.t(values["title"])
        self.status.setText(self.t(self.status_source, **values))

    def project(self):
        return {"version": VERSION, "language": self.i18n.code, "action": list(ACTIONS)[self.navigation.currentRow()],
                "forms": {action: form.values() for action, form in self.forms.items()}}

    def apply_project(self, value):
        self.change_language(value.get("language", self.i18n.code))
        for action, fields in value.get("forms", {}).items():
            if action in self.forms:
                if action == "cluster" and "algorithm" not in fields:
                    fields = dict(fields, algorithm="kmeans")
                self.forms[action].apply_values(fields)
        action = value.get("action")
        if action in ACTIONS:
            self.navigation.setCurrentRow(list(ACTIONS).index(action))

    def restore(self):
        try:
            path = settings_restore_path()
            if path.exists():
                self.apply_project(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            self.set_status("以前の設定を読み込めなかったため、標準設定で起動しました。")

    def save_project(self):
        path, _ = QFileDialog.getSaveFileName(self, self.t("設定を保存"), "vegweave_settings.json", "JSON (*.json)", options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            try:
                Path(path).write_text(json.dumps(self.project(), ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:
                QMessageBox.warning(self, self.t("設定の保存"), str(exc))

    def load_project(self):
        path, _ = QFileDialog.getOpenFileName(self, self.t("設定を読み込む"), "", "JSON (*.json)", options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            try:
                self.apply_project(json.loads(Path(path).read_text(encoding="utf-8")))
            except Exception as exc:
                QMessageBox.warning(self, self.t("設定の読み込み"), str(exc))

    def help(self):
        base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
        self.open_path(base/("README_GUI_EN.txt" if self.i18n.code == "en" else "GUIの使い方.txt"))

    def open_path(self, path):
        if path and Path(path).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve())))
        else:
            self.set_status("対象のファイル・フォルダはまだ作成されていません。")

    def start(self):
        if self.process is not None:
            return
        action = list(ACTIONS)[self.navigation.currentRow()]
        values = self.forms[action].values()
        try:
            arguments = build_arguments(action, values, language=self.i18n.code)
            directory = application_home()/"jobs"
            directory.mkdir(exist_ok=True)
            self.job_path = directory/f"{datetime.now():%Y%m%d_%H%M%S_%f}_{action}.json"
            self.log_path = self.job_path.with_suffix(".log")
            self.output_path = Path(values["out"]).resolve()
            job = {"action": action, "language": self.i18n.code, "arguments": arguments, "log": str(self.log_path), "values": values}
            self.job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
            command = ([sys.executable] if getattr(sys, "frozen", False) else [sys.executable, str(Path(__file__).with_name("vegetation_app.py"))])
            command += ["--worker", str(self.job_path)]
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
            # Native libraries and Python logs share the same append-only UTF-8 log.
            with self.log_path.open("ab") as output:
                self.process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        except Exception as exc:
            QMessageBox.warning(self, self.t("実行前の確認"), str(exc))
            return
        self.log.clear()
        self.log_offset = 0
        self.decoder.reset()
        self.cancelled = False
        self.started = time.monotonic()
        self.running_title = ACTIONS[action]["title"]
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.stack.setEnabled(False)
        self.navigation.setEnabled(False)
        self.progress.setRange(0, 0)
        self.set_status("{title}を実行中…", title=self.running_title)
        self.timer.start()

    def poll(self):
        if self.process is None:
            return
        if self.log_path.exists():
            with self.log_path.open("rb") as stream:
                stream.seek(self.log_offset)
                chunk = stream.read()
                self.log_offset = stream.tell()
            if chunk:
                text = self.decoder.decode(chunk)
                cursor = self.log.textCursor()
                cursor.movePosition(cursor.MoveOperation.End)
                cursor.insertText(text)
                self.log.setTextCursor(cursor)
                self.log.ensureCursorVisible()
        elapsed = int(time.monotonic()-self.started)
        self.set_status("{title}を実行中…　経過 {minutes}分{seconds:02d}秒", title=self.running_title, minutes=elapsed//60, seconds=elapsed%60)
        exit_code = self.process.poll()
        if exit_code is None:
            return
        self.timer.stop()
        self.process = None
        result_path = self.job_path.with_suffix(".result.json")
        try:
            result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
        except Exception:
            result = {}
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.stack.setEnabled(True)
        self.navigation.setEnabled(True)
        self.progress.setRange(0, 100)
        ok = exit_code == 0 and result.get("ok") is True
        self.progress.setValue(100 if ok else 0)
        if self.cancelled:
            self.set_status("処理を停止しました。再実行時は新しい出力フォルダを指定してください。")
        elif ok:
            job=json.loads(self.job_path.read_text(encoding="utf-8"))
            if job.get("action")=="paddy_candidates":
                values=job["values"]
                self.forms["paddy_merge"].apply_values(dict(classification=values["classification"],classes=values["classes"],
                    candidates=str(Path(values["out"])/"paddy_candidates.gpkg")))
            self.set_status("完了しました（{minutes}分{seconds:02d}秒）。「結果フォルダを開く」で確認できます。", minutes=elapsed//60, seconds=elapsed%60)
        else:
            conflict_info={}
            if result.get("action") in ("paddy_merge","transport","forest") and self.output_path:
                try:
                    conflict_info=json.loads((self.output_path/"paddy_merge_info.json").read_text(encoding="utf-8"))
                except (OSError,ValueError):
                    pass
            if conflict_info.get("status")=="conflicting_adopted_parcels":
                message=("区画の競合 {count} 組を検出しました。統合を停止し、結果フォルダにCSV・GPKGを保存しました。" if conflict_info.get("conflict_scan_complete") else
                    "区画の競合レポート（先頭 {count} 組）を保存しました。統合を停止しました。対象範囲を分割して確認してください。")
                self.set_status(message,count=conflict_info["reported_conflict_pairs"])
            else:
                self.set_status("処理に失敗しました。{error}", error=result.get("error", self.t("ログ末尾のエラーを確認してください。")))

    def terminate_job(self):
        if self.process is not None and self.process.poll() is None:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                self.process.kill()
        self.cancelled = True

    def cancel(self):
        if QMessageBox.question(self, self.t("処理を停止"), self.t("実行中の処理を停止しますか？\n出力途中のファイルが残る場合があります。")) == QMessageBox.StandardButton.Yes:
            self.terminate_job()

    def closeEvent(self, event):
        if self.process is not None and self.process.poll() is None:
            if QMessageBox.question(self, self.t("実行中です"), self.t("処理を停止してアプリを終了しますか？")) != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.terminate_job()
        try:
            (application_home()/"settings.json").write_text(json.dumps(self.project(), ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            pass
        if self.qt_translator is not None:
            QApplication.instance().removeTranslator(self.qt_translator)
            self.qt_translator = None
        event.accept()


def create_application(arguments):
    os.environ.setdefault("QT_STYLE_OVERRIDE", "Fusion")
    app = QApplication(arguments)
    app.setStyle("Fusion")
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setWindowIcon(application_icon())
    font_family = "Yu Gothic UI"
    fonts = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"
    # Explicit registration also makes Japanese text available in offscreen checks.
    for filename in ("YuGothM.ttc", "meiryo.ttc", "msgothic.ttc"):
        path = fonts/filename
        if path.exists():
            index = QFontDatabase.addApplicationFont(str(path))
            families = QFontDatabase.applicationFontFamilies(index)
            if families:
                font_family = families[0]
                break
    app.setFont(QFont(font_family, 10))
    app.setStyleSheet("""
        QMainWindow, QWidget { background: #f5f7f6; color: #1d3029; }
        QLabel#pageTitle { font-size: 23px; font-weight: 600; margin: 5px 0; }
        QLabel#subtitle { color: #54665e; margin-bottom: 12px; }
        QLineEdit, QComboBox, QPlainTextEdit, QTableWidget { background: white; border: 1px solid #c9d5ce; border-radius: 4px; padding: 5px; selection-background-color: #28745a; }
        QPushButton { padding: 7px 12px; background: white; border: 1px solid #b9c9c0; border-radius: 5px; }
        QPushButton:hover { background: #e8f1ec; }
        QPushButton#primary { background: #246b50; color: white; padding: 9px 28px; font-weight: 600; }
        QPushButton:disabled { color: #89948e; background: #ecf0ee; }
        QListWidget { background: #e8efeb; border: none; border-radius: 7px; padding: 8px; }
        QListWidget::item { padding: 13px 7px; margin-bottom: 3px; border-radius: 4px; }
        QListWidget::item:selected { background: #246b50; color: white; }
        QGroupBox { border: 1px solid #d0dbd5; border-radius: 5px; margin-top: 12px; padding-top: 16px; }
        QProgressBar { border: none; background: #dbe5df; }
        QProgressBar::chunk { background: #318b65; }
    """)
    return app


def run():
    app = create_application(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


def check_gui(manifest):
    """Integration test of the application's own widgets and worker lifecycle."""
    config = json.loads(manifest.read_text(encoding="utf-8"))
    target = Path(config["report_dir"])
    target.mkdir(parents=True, exist_ok=True)
    application = create_application([])
    window = MainWindow()
    if "language" in config:
        window.change_language(config["language"])
    window.forms[config["action"]].apply_values(config["values"])
    window.navigation.setCurrentRow(list(ACTIONS).index(config["action"]))
    window.show()
    application.processEvents()
    public_gis_ok=None
    if config.get("public_gis_check"):
        from public_gis_dialog import check_public_gis_widgets
        public_gis_ok=check_public_gis_widgets(config["public_gis_check"],application,window.forms[config["action"]],target)
    window.grab().save(str(target/"gui_form.png"))
    window.start()
    if window.process is None:
        raise RuntimeError("GUI did not start its worker")
    timeout = time.monotonic()+180
    timer = QTimer()
    timer.setInterval(300)
    def finished():
        application.processEvents()
        if time.monotonic() > timeout:
            window.terminate_job()
            application.exit(1)
        elif window.process is None:
            ok = window.progress.value() == 100
            review_ok=None
            if ok and config.get("review_check"):
                from paddy_review import PaddyReview
                settings=config["review_check"]
                dialog=PaddyReview(Path(settings["path"]),window.forms[config["action"]])
                dialog.show()
                application.processEvents()
                ids=set(settings["adopt_ids"])
                for row,record in enumerate(dialog.records):
                    if record["properties"]["parcel_id"] in ids:
                        dialog.select_source_row(row)
                        name=settings.get("assignments",{}).get(str(record["properties"]["parcel_id"]))
                        if name:
                            dialog.class_box.setCurrentText(name)
                            dialog.assign_rows(dialog.selected_rows())
                        else:
                            dialog.set_selected(1)
                if settings.get("conditions"):
                    dialog.set_conditions(settings["conditions"])
                application.processEvents()
                dialog.grab().save(str(target/"parcel_review.png"))
                dialog.save_to(settings["target"])
                review_ok=dialog.result()==QDialog.DialogCode.Accepted and Path(settings["target"]).is_file()
                ok=ok and review_ok
            (target/"gui_check.json").write_text(json.dumps({"ok": ok, "status": window.status.text(),
                "log_characters": len(window.log.toPlainText()), "controls_restored": window.run_button.isEnabled(),"review_ok":review_ok,"public_gis_ok":public_gis_ok},
                ensure_ascii=False, indent=2), encoding="utf-8")
            window.grab().save(str(target/"gui_complete.png"))
            timer.stop()
            window.close()
            application.exit(0 if ok else 1)
    timer.timeout.connect(finished)
    timer.start()
    return application.exec()
