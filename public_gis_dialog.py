"""Local public GIS import and editable category mapping, outside the GUI thread."""
from datetime import datetime
from pathlib import Path
import re

from PySide6.QtCore import QThread,Signal
from PySide6.QtWidgets import (QComboBox,QDialog,QFileDialog,QFormLayout,QHBoxLayout,QLabel,
    QLineEdit,QMessageBox,QProgressBar,QPushButton,QTableWidget,QTableWidgetItem,QVBoxLayout,QWidget)

from gui_i18n import Language
from public_gis import ImportCancelled,category_key,import_public_gis,inspect_public_gis,suggested_class
from forest_gis import inspect_forest_gis,import_forest_gis


class GISJob(QThread):
    progress=Signal(str)

    def __init__(self,kind,arguments,parent=None):
        super().__init__(parent)
        self.kind=kind
        self.arguments=arguments
        self.result=None
        self.error=""
        self.cancelled=False

    def run(self):
        try:
            functions={'inspect':inspect_public_gis,'import':import_public_gis,
                'forest_inspect':inspect_forest_gis,'forest_import':import_forest_gis}
            function=functions[self.kind]
            self.result=function(**self.arguments,cancelled=self.isInterruptionRequested,progress=self.progress.emit)
        except ImportCancelled:
            self.cancelled=True
        except Exception as exc:
            self.error=str(exc)


class PublicGISDialog(QDialog):
    def __init__(self,classification,classes,image="",parent=None,forest=False):
        super().__init__(parent)
        self.i18n=getattr(parent,"i18n",Language())
        self.t=self.i18n.t
        self.forest=forest
        self.classification=classification
        self.classes=classes
        self.output_path=None
        self.job=None
        self.inspection=None
        self.close_requested=False
        self.resize(860,830)
        self.setWindowTitle(self.t("森林GISの取り込み" if forest else "公共GISの取り込み"))
        layout=QVBoxLayout(self)
        hint=QLabel(self.t("森林GISのGPKGを読み込み、区画ごとに樹種を優先し、空欄・不明等なら解析樹種を使います。提案クラス名は編集できます。全区画を未確認で保存します。" if forest else "ダウンロード・展開済みの筆ポリゴン等を読み込みます。田・畑の属性からクラス名を提案し、全区画を未確認で保存します。写真との位置ずれ・年度差を確認してから採用してください。"))
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.settings=QWidget()
        settings=QVBoxLayout(self.settings)
        settings.setContentsMargins(0,0,0,0)
        form=QFormLayout()
        self.gis=QLineEdit()
        self.gis.textEdited.connect(self.invalidate)
        form.addRow(self.t("公共GISファイル"),self.browse_row(self.gis,"gis"))
        self.layers=QComboBox()
        self.layers.currentTextChanged.connect(self.layer_changed)
        form.addRow(self.t("GISレイヤー"),self.layers)
        self.field=QComboBox()
        self.field.currentIndexChanged.connect(self.forest_fields_changed if forest else self.populate_mapping)
        form.addRow(self.t("優先する樹種の属性" if forest else "クラスに対応する属性項目"),self.field)
        if forest:
            self.analysis_field=QComboBox()
            self.analysis_field.currentIndexChanged.connect(self.forest_fields_changed)
            form.addRow(self.t("代替の解析樹種の属性"),self.analysis_field)
        self.image=QLineEdit(image)
        form.addRow(self.t("確認用の航空写真（任意）"),self.browse_row(self.image,"image"))
        self.out=QLineEdit()
        form.addRow(self.t("取り込み結果の保存先（新規）"),self.browse_row(self.out,"out"))
        self.source_name=QLineEdit("森林GIS（樹種ポリゴン）" if forest else "筆ポリゴン（農林水産省）")
        form.addRow(self.t("出典名"),self.source_name)
        self.source_year=QLineEdit()
        self.source_year.setPlaceholderText(self.t("公開年度などを入力（任意）"))
        form.addRow(self.t("データ年度"),self.source_year)
        self.source_url=QLineEdit("" if forest else "https://www.maff.go.jp/j/tokei/porigon/")
        form.addRow(self.t("出典URL"),self.source_url)
        settings.addLayout(form)
        inspect=QPushButton(self.t("属性を読み込む"))
        inspect.clicked.connect(self.inspect)
        settings.addWidget(inspect)
        self.mapping=QTableWidget(0,2)
        self.mapping.setHorizontalHeaderLabels([self.t("提案に使う樹種名" if forest else "元の属性値"),self.t("提案するクラス名（空欄＝未割当）")])
        self.mapping.horizontalHeader().setStretchLastSection(True)
        self.mapping.setColumnWidth(0,210)
        settings.addWidget(self.mapping,1)
        add=QPushButton(self.t("対応を追加"))
        add.clicked.connect(lambda:self.add_mapping("",""))
        settings.addWidget(add)
        note=QLabel(self.t("樹種一覧は対象範囲の先頭最大50,000件から表示します。未表示の有効な樹種も同名クラスを自動提案します。その他・不明・数値だけの値は未割り当てです。その他N/L等の区分は原表記を残します。" if forest else "属性値は対象範囲の先頭最大2,000件から表示します。未表示・未対応の値は未割当で取り込みます。航空写真を省略すると分類図を背景に使います。ZIPは展開してから指定してください。"))
        note.setWordWrap(True)
        settings.addWidget(note)
        layout.addWidget(self.settings,1)
        self.progress=QProgressBar()
        self.progress.setRange(0,1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status=QLabel(self.t("公共GISファイルを選択し、属性を読み込んでください。"))
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        buttons=QHBoxLayout()
        cancel=QPushButton(self.t("閉じる"))
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        buttons.addStretch()
        self.import_button=QPushButton(self.t("確認用の区画を作成"))
        self.import_button.setObjectName("primary")
        self.import_button.setEnabled(False)
        self.import_button.clicked.connect(self.prepare)
        buttons.addWidget(self.import_button)
        layout.addLayout(buttons)

    def browse_row(self,edit,kind):
        row=QWidget()
        layout=QHBoxLayout(row);layout.setContentsMargins(0,0,0,0)
        layout.addWidget(edit,1)
        button=QPushButton(self.t("参照…"))
        button.clicked.connect(lambda:self.browse(edit,kind))
        layout.addWidget(button)
        return row

    def browse(self,edit,kind):
        if kind=="out":
            parent=QFileDialog.getExistingDirectory(self,self.t("取り込み結果を保存する親フォルダ"),str(Path(self.classification).parent),
                options=QFileDialog.Option.DontUseNativeDialog)
            if parent:
                edit.setText(str(Path(parent)/(("forest_gis_" if self.forest else "public_gis_")+datetime.now().strftime("%Y%m%d_%H%M%S"))))
            return
        pattern="GIS (*.gpkg *.geojson *.json *.shp *.fgb);;All files (*)" if kind=="gis" else "GeoTIFF (*.tif *.tiff);;All files (*)"
        path,_=QFileDialog.getOpenFileName(self,self.t("公共GISファイル" if kind=="gis" else "確認用の航空写真（任意）"),edit.text(),pattern,
            options=QFileDialog.Option.DontUseNativeDialog)
        if path:
            edit.setText(path)
            if kind=="gis":
                self.invalidate()
                self.inspect()

    def invalidate(self,*args):
        self.inspection=None
        self.import_button.setEnabled(False)

    def inspect(self,layer=None,species_field=None,analysis_field=None):
        path=self.gis.text().strip()
        if not Path(path).is_file():
            QMessageBox.warning(self,self.t("公共GISの取り込み"),self.t("公共GISファイルを指定してください。"))
            return
        self.inspection=None
        arguments=dict(path=path,layer=layer if isinstance(layer,str) else None,classification=self.classification)
        if self.forest:
            arguments.update(species_field=species_field,analysis_field=analysis_field)
        self.start_work("forest_inspect" if self.forest else "inspect",arguments)

    def forest_fields_changed(self,*args):
        if self.inspection and not self.job:
            self.inspect(self.layers.currentText(),self.field.currentData() or '',self.analysis_field.currentData() or '')

    def layer_changed(self,layer):
        if self.inspection and layer and layer!=self.inspection["layer"]:
            self.invalidate()
            self.inspect(layer)

    def start_work(self,kind,arguments):
        if self.job:
            return
        self.settings.setEnabled(False)
        self.import_button.setEnabled(False)
        self.progress.setRange(0,0)
        self.status.setText(self.t("読み込み中…"))
        self.job=GISJob(kind,arguments,self)
        self.job.progress.connect(self.show_progress)
        self.job.finished.connect(self.work_finished)
        self.job.start()

    def show_progress(self,message):
        forest_match=re.fullmatch(r'Forest GIS: inspected ([0-9,]+) polygons',message)
        if forest_match:
            self.status.setText(self.t("森林GIS: {count} 区画の属性を確認しました",count=forest_match[1]))
            return
        match=re.fullmatch(r"公共GIS: ([0-9,]+) 区画を準備しました",message)
        if match:
            message=self.t("公共GIS: {count} 区画を準備しました",count=match[1])
        else:
            match=re.fullmatch(r"公共GIS: ([0-9,]+) 区画を取り込みました。全区画が未確認です。",message)
            message=self.t("公共GIS: {count} 区画を取り込みました。全区画が未確認です。",count=match[1]) if match else self.t(message)
        self.status.setText(message)

    def work_finished(self):
        job=self.job
        self.job=None
        self.settings.setEnabled(True)
        self.progress.setRange(0,1)
        self.progress.setValue(0)
        if job.cancelled:
            self.status.setText(self.t("取り込みを中止しました。"))
        elif job.error:
            self.status.setText(job.error)
            if not self.close_requested:
                QMessageBox.warning(self,self.t("公共GISの取り込み"),job.error)
        elif job.kind in ("inspect","forest_inspect"):
            self.inspection=job.result
            self.layers.blockSignals(True)
            self.layers.clear();self.layers.addItems(job.result["layers"])
            self.layers.setCurrentText(job.result["layer"])
            self.layers.blockSignals(False)
            self.field.blockSignals(True)
            self.field.clear();self.field.addItem(self.t("属性を使用しない"),"")
            for key in job.result["fields"]:
                self.field.addItem(key,key)
            self.field.setCurrentIndex(max(0,self.field.findData(job.result["preferred"])))
            self.field.blockSignals(False)
            if self.forest:
                self.analysis_field.blockSignals(True)
                self.analysis_field.clear();self.analysis_field.addItem(self.t("属性を使用しない"),'')
                for key in job.result['fields']:
                    self.analysis_field.addItem(key,key)
                self.analysis_field.setCurrentIndex(max(0,self.analysis_field.findData(job.result['analysis_preferred'])))
                self.analysis_field.blockSignals(False)
            self.populate_mapping()
            if self.forest:
                uses=job.result['resolution_counts']
                self.status.setText(self.t("樹種一覧 {count} 件：樹種から {primary}、解析樹種から {analysis}、未判明 {unknown}。最大50,000件の標本です。",count=job.result['sampled'],primary=uses.get('species',0),analysis=uses.get('analysis',0),unknown=uses.get('unresolved',0)))
            else:
                self.status.setText(self.t("属性を読み込みました（標本 {count} 件）。対応を確認してください。",count=job.result["sampled"]))
        elif job.kind in ("import","forest_import"):
            self.output_path=Path(job.arguments["out"])/("forest_candidates.gpkg" if self.forest else "paddy_candidates.gpkg")
            self.status.setText(self.t("取り込みが完了しました。採用区画を確認してください。"))
            self.progress.setValue(1)
        self.import_button.setEnabled(self.inspection is not None)
        job.deleteLater()
        if self.close_requested:
            super().reject()
        elif self.output_path:
            self.accept()

    def add_mapping(self,value,name):
        row=self.mapping.rowCount()
        self.mapping.insertRow(row)
        self.mapping.setItem(row,0,QTableWidgetItem(value))
        self.mapping.setItem(row,1,QTableWidgetItem(name))

    def populate_mapping(self,*args):
        self.mapping.setRowCount(0)
        if self.inspection:
            if self.forest:
                for value in self.inspection['resolved_values']:
                    self.add_mapping(value,value)
                return
            key=self.field.currentData()
            for value in self.inspection["values"].get(key,[]):
                if value:
                    self.add_mapping(value,suggested_class(value) if key in ("land_type","耕地の種類","地目") else "")

    def values(self):
        assignments={}
        for row in range(self.mapping.rowCount()):
            item=self.mapping.item(row,0)
            key=category_key(item.text()) if item else ""
            value=self.mapping.item(row,1)
            name=value.text().strip() if value else ""
            if key:
                if key in assignments and assignments[key]!=name:
                    raise ValueError(self.t("同じ属性値に異なるクラス名が指定されています。"))
                assignments[key]=name
        result=dict(gis=self.gis.text().strip(),classification=self.classification,classes=self.classes,
            out=self.out.text().strip(),class_field=self.field.currentData() or "",class_mapping=assignments,
            layer=self.layers.currentText(),image=self.image.text().strip() or None,
            source_name=self.source_name.text().strip(),source_year=self.source_year.text().strip(),source_url=self.source_url.text().strip())
        if self.forest:
            result['species_field']=result.pop('class_field')
            result['analysis_field']=self.analysis_field.currentData() or ''
        return result

    def prepare(self):
        try:
            values=self.values()
            if not values["out"] or Path(values["out"]).exists():
                raise ValueError(self.t("取り込み結果には新しい保存先フォルダを指定してください。"))
            if not self.inspection:
                raise ValueError(self.t("先に属性を読み込んでください。"))
            if not values["source_name"]:
                raise ValueError(self.t("出典名を入力してください。"))
            if self.forest and not (values['species_field'] or values['analysis_field']):
                raise ValueError(self.t("樹種または解析樹種の属性を指定してください。"))
        except Exception as exc:
            QMessageBox.warning(self,self.t("公共GISの取り込み"),str(exc))
            return
        self.start_work("forest_import" if self.forest else "import",values)

    def reject(self):
        if self.job:
            self.close_requested=True
            self.job.requestInterruption()
            self.status.setText(self.t("中止しています…"))
            return
        super().reject()

    def closeEvent(self,event):
        if self.job:
            self.reject();event.ignore()
        else:
            event.accept();super().reject()


def check_public_gis_widgets(settings,application,form,target):
    """Exercise the shipped inspector, import thread, review and Save As widgets."""
    from PySide6.QtCore import QEventLoop,QTimer
    from paddy_review import PaddyReview
    dialog=PublicGISDialog(settings["classification"],settings["classes"],settings.get("image",""),form,forest=settings.get('forest',False))
    def wait():
        loop=QEventLoop()
        timer=QTimer();timer.setInterval(20)
        timer.timeout.connect(lambda:loop.quit() if dialog.job is None else None)
        timeout=QTimer();timeout.setSingleShot(True)
        timeout.timeout.connect(loop.quit)
        timer.start();timeout.start(60000)
        loop.exec();timer.stop();timeout.stop()
        if dialog.job is not None:
            dialog.reject()
            dialog.job.wait(10000)
            raise RuntimeError("Public GIS GUI job did not finish in time")
    dialog.show();application.processEvents()
    dialog.gis.setText(settings["gis"])
    dialog.inspect();wait()
    if not dialog.inspection:
        raise RuntimeError("Public GIS GUI attribute inspection failed")
    if settings.get("class_field"):
        dialog.field.setCurrentIndex(dialog.field.findData(settings["class_field"]))
        if dialog.forest:wait()
    if settings.get("mapping") is not None:
        dialog.mapping.setRowCount(0)
        for key,value in settings["mapping"].items():
            dialog.add_mapping(key,value)
    dialog.out.setText(settings["out"])
    dialog.source_name.setText(settings.get("source_name","森林GIS（樹種ポリゴン）" if dialog.forest else "筆ポリゴン（農林水産省）"))
    dialog.source_year.setText(settings.get("source_year",""))
    if "source_url" in settings:
        dialog.source_url.setText(settings["source_url"])
    application.processEvents()
    dialog.grab().save(str(target/"public_gis_import.png"))
    dialog.prepare();wait()
    if not dialog.output_path or not dialog.output_path.is_file():
        raise RuntimeError("Public GIS GUI preparation failed")
    review=PaddyReview(dialog.output_path,form)
    review.show();application.processEvents()
    if settings.get("conditions"):
        review.set_conditions(settings["conditions"])
    def confirm():
        active=application.activeModalWidget()
        if isinstance(active,QMessageBox):
            active.button(QMessageBox.StandardButton.Yes).click()
    QTimer.singleShot(30,confirm)
    review.adopt_visible_assigned()
    application.processEvents()
    review.grab().save(str(target/"public_gis_review.png"))
    review.save_to(settings["reviewed"])
    form.controls["candidates"].setText(str(review.saved_path))
    return True
