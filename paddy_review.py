"""Map/table parcel review; adoption is always an explicit human choice."""
from pathlib import Path
import math
import json

from rasterio.transform import Affine
from rasterio.warp import transform_geom
from shapely.geometry import shape
from PySide6.QtCore import Qt,QTimer,QAbstractTableModel,QModelIndex,QSortFilterProxyModel
from PySide6.QtGui import QColor,QPainterPath,QPen,QPixmap
from PySide6.QtWidgets import (QAbstractItemView,QCheckBox,QComboBox,QDialog,QFileDialog,
    QGraphicsScene,QGraphicsView,QHBoxLayout,QLabel,QMessageBox,QPushButton,QSplitter,
    QStyledItemDelegate,QTableView,QVBoxLayout,QDialogButtonBox,QFormLayout,QDoubleSpinBox)

from gui_i18n import Language
from paddy_common import load_metadata,read_parcels,save_review


def reason_text(value,t):
    if value in ("公共GISの属性からクラス名を提案（未採用）","公共GISの区分が未割り当てです"):
        return t(value)
    names={"area":"面積（m²）","rect":"矩形度","aspect":"縦横比","score":"候補スコア","not_clipped":"境界確認"}
    parts=[]
    for part in value.split("; "):
        key,separator,status=part.partition("=")
        parts.append(t(names[key])+": "+t("条件内" if status=="ok" else "要確認") if separator and key in names else part)
    return " / ".join(parts)


class ParcelModel(QAbstractTableModel):
    columns=[("parcel_id","区画ID"),("review","採用状態"),("score","候補スコア"),("area_m2","面積（m²）"),
        ("rect","矩形度"),("aspect","縦横比"),("green_frac","緑画素率"),("row_dir","模様の方向性"),
        ("farm_ctx","周辺農地率"),("edge_cut","端・欠損に接触"),("main_name","主な元クラス"),
        ("class_mix","元クラス構成比"),("note","確認メモ"),("target_class","割り当て先クラス"),("source_type","公共GISの区分")]

    def __init__(self,records,language,parent=None):
        super().__init__(parent)
        self.records=records
        self.t=language.t

    def rowCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.records)

    def columnCount(self,parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self,section,orientation,role=Qt.ItemDataRole.DisplayRole):
        if role in (Qt.ItemDataRole.DisplayRole,Qt.ItemDataRole.ToolTipRole):
            return self.t(self.columns[section][1]) if orientation==Qt.Orientation.Horizontal else section+1

    def data(self,index,role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        props=self.records[index.row()]["properties"]
        key=self.columns[index.column()][0]
        value=props.get(key)
        if role==Qt.ItemDataRole.EditRole:
            return value
        if role==Qt.ItemDataRole.DisplayRole:
            if key=="review":
                return self.t(("未確認","採用","不採用")[value])
            if value is None:
                return "—"
            if key in ("green_frac","farm_ctx"):
                return f"{value:.1%}"
            if isinstance(value,float):
                return f"{value:.1f}" if key=="area_m2" else f"{value:.3f}"
            return str(value)
        if role==Qt.ItemDataRole.BackgroundRole:
            return QColor("#ddf1e0") if props["review"]==1 else QColor("#f6e0de") if props["review"]==2 else None
        if role==Qt.ItemDataRole.ToolTipRole:
            return reason_text(props.get("reason",""),self.t)

    def flags(self,index):
        result=super().flags(index)
        if index.isValid() and self.columns[index.column()][0] in ("review","note","target_class"):
            result|=Qt.ItemFlag.ItemIsEditable
        return result

    def setData(self,index,value,role=Qt.ItemDataRole.EditRole):
        if not index.isValid() or role!=Qt.ItemDataRole.EditRole:
            return False
        key=self.columns[index.column()][0]
        if key=="review":
            if not isinstance(value,int) or value not in (0,1,2):
                return False
        elif key in ("note","target_class"):
            value=str(value).strip() if key=="target_class" else str(value)
        else:
            return False
        self.records[index.row()]["properties"][key]=value
        self.dataChanged.emit(self.index(index.row(),0),self.index(index.row(),self.columnCount()-1))
        return True


class ParcelProxy(QSortFilterProxyModel):
    only_candidates=False

    def __init__(self,parent=None):
        super().__init__(parent)
        self.conditions={}

    def accepts(self,props):
        if self.only_candidates and props.get("candidate")!=1 and props["review"]!=1:
            return False
        c=self.conditions
        if c.get("review",-1)!=-1 and props["review"]!=c["review"]:
            return False
        if c.get("main_name") and props.get("main_name")!=c["main_name"]:
            return False
        for key in ("target_class","source_type"):
            if c.get(key) and props.get(key)!=c[key]:
                return False
        if c.get("exclude_edge") and props.get("edge_cut")!=0:
            return False
        for key,minimum in (("score",c.get("score",0)),("rect",c.get("rect",0)),
                ("green_frac",c.get("green_frac",0)),("farm_ctx",c.get("farm_ctx",0))):
            value=props.get(key)
            if minimum>0 and (value is None or not math.isfinite(value) or value<minimum):
                return False
        area=props.get("area_m2")
        if c.get("min_area",0)>0 or c.get("max_area",1e9)<1e9:
            if area is None or not c.get("min_area",0)<=area<=c.get("max_area",1e9):
                return False
        return True

    def filterAcceptsRow(self,row,parent):
        props=self.sourceModel().records[row]["properties"]
        return self.accepts(props)


class ParcelConditions(QDialog):
    def __init__(self,conditions,records,parent):
        super().__init__(parent)
        t=parent.t
        self.setWindowTitle(t("絞り込み条件"))
        layout=QVBoxLayout(self)
        hint=QLabel(t("条件は表示だけに適用されます。値が未計算の区画は、その指標の下限を指定すると除外されます。")+"\n"+
            t("緑画素率・周辺農地率は0～1で入力します（0.5＝50%）。下限0は制限なしです。"))
        hint.setWordWrap(True)
        layout.addWidget(hint)
        form=QFormLayout()
        self.controls={}
        for key,label,maximum,default in (("score","候補スコアの下限",1,0),("rect","候補の矩形度の下限",1,0),
                ("min_area","候補面積の下限（m²）",1e9,0),("max_area","候補面積の上限（m²）",1e9,1e9),
                ("green_frac","緑画素率の下限",1,0),("farm_ctx","周辺農地率の下限",1,0)):
            widget=QDoubleSpinBox()
            widget.setRange(0,maximum)
            widget.setDecimals(3 if maximum==1 else 2)
            widget.setSingleStep(.05 if maximum==1 else 100)
            widget.setValue(conditions.get(key,default))
            self.controls[key]=widget
            form.addRow(t(label),widget)
        status=QComboBox()
        for code,label in ((-1,"すべて"),(0,"未確認"),(1,"採用"),(2,"不採用")):
            status.addItem(t(label),code)
        status.setCurrentIndex(status.findData(conditions.get("review",-1)))
        self.controls["review"]=status
        form.addRow(t("採用状態"),status)
        origin=QComboBox()
        origin.addItem(t("すべて"),"")
        for name in sorted({r["properties"].get("main_name","") for r in records}-{None,""}):
            origin.addItem(name,name)
        origin.setCurrentIndex(max(0,origin.findData(conditions.get("main_name",""))))
        self.controls["main_name"]=origin
        form.addRow(t("主な元クラス"),origin)
        for key,label in (("target_class","割り当て先クラス"),("source_type","公共GISの区分")):
            widget=QComboBox()
            widget.addItem(t("すべて"),"")
            for value in sorted({r["properties"].get(key) for r in records}-{None,""}):
                widget.addItem(value,value)
            widget.setCurrentIndex(max(0,widget.findData(conditions.get(key,""))))
            self.controls[key]=widget
            form.addRow(t(label),widget)
        self.exclude_edge=QCheckBox(t("端・欠損に接触する区画を除く"))
        self.exclude_edge.setChecked(conditions.get("exclude_edge",False))
        form.addRow(self.exclude_edge)
        layout.addLayout(form)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel|QDialogButtonBox.StandardButton.Reset)
        buttons.accepted.connect(self.validate)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self.reset)
        layout.addWidget(buttons)

    def reset(self):
        for key,widget in self.controls.items():
            if isinstance(widget,QDoubleSpinBox):
                widget.setValue(1e9 if key=="max_area" else 0)
            else:
                widget.setCurrentIndex(0)
        self.exclude_edge.setChecked(False)

    def values(self):
        return dict({key:widget.value() if isinstance(widget,QDoubleSpinBox) else widget.currentData()
            for key,widget in self.controls.items()},exclude_edge=self.exclude_edge.isChecked())

    def validate(self):
        if self.controls["min_area"].value()>self.controls["max_area"].value():
            QMessageBox.warning(self,self.parent().t("絞り込み条件"),self.parent().t("面積の下限は上限以下にしてください。"))
            return
        self.accept()


class ReviewDelegate(QStyledItemDelegate):
    def __init__(self,language,parent=None):
        super().__init__(parent)
        self.t=language.t

    def createEditor(self,parent,option,index):
        if index.column()==1:
            editor=QComboBox(parent)
            for code,text in enumerate(("未確認","採用","不採用")):
                editor.addItem(self.t(text),code)
            return editor
        return super().createEditor(parent,option,index)

    def setEditorData(self,editor,index):
        if index.column()==1:
            editor.setCurrentIndex(editor.findData(index.data(Qt.ItemDataRole.EditRole)))
        else:
            super().setEditorData(editor,index)

    def setModelData(self,editor,model,index):
        if index.column()==1:
            model.setData(index,editor.currentData(),Qt.ItemDataRole.EditRole)
        else:
            super().setModelData(editor,model,index)


class ParcelView(QGraphicsView):
    on_parcel=None

    def wheelEvent(self,event):
        factor=1.2 if event.angleDelta().y()>0 else 1/1.2
        self.scale(factor,factor)
        event.accept()

    def mousePressEvent(self,event):
        item=self.itemAt(event.position().toPoint())
        if item is not None and item.data(0) is not None and self.on_parcel:
            self.on_parcel(int(item.data(0)))
        super().mousePressEvent(event)


class PaddyReview(QDialog):
    def __init__(self,path,parent=None):
        super().__init__(parent)
        self.i18n=getattr(parent,"i18n",Language())
        self.t=self.i18n.t
        self.path=Path(path)
        self.saved_path=None
        self.dirty=False
        self.undo_stack=[]
        self.records,self.crs,self.schema=read_parcels(path)
        self.metadata=load_metadata(path)
        self.resize(1320,920)
        self.setWindowTitle(self.t("森林区画の確認・選択" if self.metadata.get('forest_gis') else "道路・鉄道候補の確認・選択" if self.metadata.get("transport") else "農地候補の確認・選択"))
        layout=QVBoxLayout(self)
        hint=QLabel(self.t("地図や表で区画を選び、採用・不採用を指定してください。候補スコアは確率ではありません。境界修正はQGIS等で行えます。"))
        hint.setWordWrap(True)
        layout.addWidget(hint)
        tools=QHBoxLayout()
        self.filter_box=QCheckBox(self.t("自動候補・採用区画のみ表示"))
        tools.addWidget(self.filter_box)
        self.auto_zoom=QCheckBox(self.t("選択区画へズーム"))
        self.auto_zoom.setChecked(True)
        tools.addWidget(self.auto_zoom)
        fit=QPushButton(self.t("全体を表示"))
        fit.clicked.connect(self.fit_all)
        tools.addWidget(fit)
        tools.addStretch()
        for text,status in (("選択を採用",1),("選択を不採用",2),("選択を未確認に戻す",0)):
            button=QPushButton(self.t(text))
            button.clicked.connect(lambda checked=False,state=status:self.set_selected(state))
            tools.addWidget(button)
        layout.addLayout(tools)
        assistance=QHBoxLayout()
        conditions=QPushButton(self.t("条件で絞り込む…"))
        self.conditions_button=conditions
        conditions.clicked.connect(self.edit_conditions)
        assistance.addWidget(conditions)
        reset=QPushButton(self.t("絞り込みを解除"))
        reset.clicked.connect(self.clear_conditions)
        assistance.addWidget(reset)
        self.visible_count=QLabel()
        assistance.addWidget(self.visible_count,1)
        self.class_box=QComboBox()
        self.class_box.setEditable(True)
        suggested_names=(["道路","鉄道"] if self.metadata.get("transport") else ["水田","畑","果樹園","茶畑","牧草地","農地"])
        if self.metadata.get('forest_gis'):
            suggested_names=[r['properties']['target_class'] for r in self.records if r['properties']['target_class']]+['森林']
        for name in dict.fromkeys(suggested_names+
                [r["properties"]["target_class"] for r in self.records if r["properties"]["target_class"]]):
            self.class_box.addItem(name)
        self.class_box.setMinimumWidth(125)
        assistance.addWidget(QLabel(self.t("割り当て先クラス")))
        assistance.addWidget(self.class_box)
        assign=QPushButton(self.t("選択に割り当てて採用"))
        assign.clicked.connect(lambda:self.assign_rows(self.selected_rows()))
        assistance.addWidget(assign)
        layout.addLayout(assistance)
        batch=QHBoxLayout()
        batch.addWidget(QLabel(self.t("クラス名は自由入力できます。空欄の採用区画には統合画面の既定クラスを使います。")),1)
        all_visible=QPushButton(self.t("表示中の未確認に一括割り当て…"))
        all_visible.clicked.connect(self.assign_visible_pending)
        batch.addWidget(all_visible)
        self.undo_button=QPushButton(self.t("直前の一括操作を取り消す"))
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undo_batch)
        batch.addWidget(self.undo_button)
        layout.addLayout(batch)
        if self.metadata.get("public_gis") or self.metadata.get("transport"):
            public_row=QHBoxLayout()
            text=QLabel(self.t("樹種を優先し、未判明なら解析樹種から提案しています。採用元の属性・樹種・計測年・位置を確認してください。未割り当ての区画は自動採用されません。" if self.metadata.get('forest_gis') else "道路・鉄道の候補です。XMLは向かい合う道路縁の間を推定しています。幅・道路側・種別を写真で確認してください。" if self.metadata.get("transport") else "公共GISの提案です。種別・位置・年度を確認してください。画像の色特徴は計測していません。"))
            text.setWordWrap(True)
            public_row.addWidget(text,1)
            adopt=QPushButton(self.t("表示中の割当済みを採用…"))
            adopt.clicked.connect(self.adopt_visible_assigned)
            public_row.addWidget(adopt)
            layout.addLayout(public_row)
        self.map_note=QLabel()
        self.map_note.hide()
        layout.addWidget(self.map_note)
        split=QSplitter(Qt.Orientation.Vertical)
        self.scene=QGraphicsScene(self)
        self.view=ParcelView(self.scene)
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.on_parcel=self.select_source_row
        split.addWidget(self.view)
        self.table=QTableView()
        self.model=ParcelModel(self.records,self.i18n,self)
        if self.metadata.get("transport") or self.metadata.get('forest_gis'):
            self.model.columns=list(self.model.columns)
            self.model.columns[14]=("source_type","樹種の採用元" if self.metadata.get('forest_gis') else "データ源・種別")
        self.proxy=ParcelProxy(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(Qt.ItemDataRole.EditRole)
        self.table.setModel(self.proxy)
        self.table.setItemDelegate(ReviewDelegate(self.i18n,self.table))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(2,Qt.SortOrder.DescendingOrder)
        self.table.setColumnWidth(0,80)
        self.table.setColumnWidth(1,95)
        self.table.setColumnWidth(10,140)
        self.table.setColumnWidth(11,230)
        self.table.setColumnWidth(12,200)
        self.table.setColumnWidth(13,150)
        self.table.horizontalHeader().moveSection(13,2)
        if self.metadata.get("public_gis") or self.metadata.get("transport"):
            self.table.setColumnWidth(14,150)
            self.table.horizontalHeader().moveSection(14,3)
        else:
            self.table.hideColumn(14)
        if self.metadata.get("transport") or self.metadata.get('forest_gis'):
            for column in (2,6,7,8,9,10,11):
                self.table.hideColumn(column)
        split.addWidget(self.table)
        split.setSizes([400,300])
        layout.addWidget(split,1)
        self.detail=QLabel()
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        bottom=QHBoxLayout()
        self.summary=QLabel()
        bottom.addWidget(self.summary,1)
        cancel=QPushButton(self.t("閉じる"))
        cancel.clicked.connect(self.reject)
        bottom.addWidget(cancel)
        save=QPushButton(self.t("確認結果を名前を付けて保存…"))
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        bottom.addWidget(save)
        layout.addLayout(bottom)
        self.items={}
        self.selected_item=None
        self.build_map()
        if self.metadata.get("background_kind")=="classification":
            self.map_note.setText(self.t("背景は分類図です。航空写真は公共GISの取り込み時に指定できます。"))
            self.map_note.show()
        self.model.dataChanged.connect(self.edited)
        self.filter_box.toggled.connect(self.filter_changed)
        self.table.selectionModel().currentRowChanged.connect(self.selection_changed)
        self.edited(mark_dirty=False)
        self.fit_all()
        QTimer.singleShot(0,self.fit_all)

    def build_map(self):
        info=self.metadata
        preview=Path(info.get("preview",""))
        if not preview.is_absolute():
            preview=self.path.parent/preview
        pixmap=QPixmap(str(preview)) if preview.is_file() else QPixmap()
        display=[]
        for row in self.records:
            geom=row["geometry"]
            if info.get("crs"):
                geom=transform_geom(self.crs,info["crs"],geom)
            display.append(geom)
        if not pixmap.isNull() and info.get("preview_transform"):
            self.scene.addPixmap(pixmap).setZValue(0)
            self.display_inverse=~Affine(*info["preview_transform"][:6])
        else:
            self.map_note.setText(self.t("プレビュー画像なし（区画形状のみ表示）"))
            self.map_note.show()
            bounds=np_bounds(display)
            scale=max(bounds[2]-bounds[0],bounds[3]-bounds[1],1e-9)/1200
            self.display_inverse=~Affine(scale,0,bounds[0],0,-scale,bounds[3])
        for index,geom in enumerate(display):
            path=QPainterPath()
            path.setFillRule(Qt.FillRule.OddEvenFill)
            polygons=[geom["coordinates"]] if geom["type"]=="Polygon" else geom["coordinates"]
            for polygon in polygons:
                for ring in polygon:
                    for i,point in enumerate(ring):
                        x,y=self.display_inverse*(point[0],point[1])
                        path.moveTo(x,y) if i==0 else path.lineTo(x,y)
                    path.closeSubpath()
            item=self.scene.addPath(path)
            item.setData(0,index)
            item.setZValue(1)
            self.items[index]=item
        self.scene.setSceneRect(self.scene.itemsBoundingRect())

    def fit_all(self):
        self.view.fitInView(self.scene.sceneRect(),Qt.AspectRatioMode.KeepAspectRatio)

    def edited(self,*args,mark_dirty=True):
        if mark_dirty:
            self.dirty=True
        counts=[sum(r["properties"]["review"]==code for r in self.records) for code in (0,1,2)]
        self.summary.setText(self.t("未確認 {pending}／採用 {accepted}／不採用 {rejected}",pending=counts[0],accepted=counts[1],rejected=counts[2]))
        for row,item in self.items.items():
            props=self.records[row]["properties"]
            item.setVisible(self.proxy.accepts(props))
            color=QColor("#188645") if props["review"]==1 else QColor("#c44d43") if props["review"]==2 else QColor("#c89317") if props.get("candidate") else QColor("#737e85")
            pen=QPen(color,1)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setData(1,pen)
            color.setAlpha(35)
            item.setBrush(color)
        self.selected_item=None
        self.visible_count.setText(self.t("表示 {visible} / 全 {total} 区画",visible=self.proxy.rowCount(),total=len(self.records)))

    def filter_changed(self,checked):
        self.proxy.only_candidates=checked
        self.proxy.invalidateFilter()
        self.edited(mark_dirty=False)

    def selected_rows(self):
        rows={self.proxy.mapToSource(i).row() for i in self.table.selectionModel().selectedRows()}
        if not rows and self.table.currentIndex().isValid():
            rows={self.proxy.mapToSource(self.table.currentIndex()).row()}
        return rows

    def apply_batch(self,rows,changes):
        rows=sorted(set(rows))
        if not rows:
            return
        previous=[(row,{key:self.records[row]["properties"].get(key,"") for key in changes}) for row in rows]
        self.undo_stack.append(previous)
        self.undo_stack=self.undo_stack[-20:]
        self.undo_button.setEnabled(True)
        for row in rows:
            self.records[row]["properties"].update(changes)
        if rows:
            self.model.dataChanged.emit(self.model.index(min(rows),0),self.model.index(max(rows),self.model.columnCount()-1))

    def set_selected(self,status):
        self.apply_batch(self.selected_rows(),dict(review=status))

    def assign_rows(self,rows):
        name=self.class_box.currentText().strip()
        if not name:
            QMessageBox.warning(self,self.t("割り当て先クラス"),self.t("クラス名を入力してください。"))
            return
        self.apply_batch(rows,dict(review=1,target_class=name))
        if self.class_box.findText(name)<0:
            self.class_box.addItem(name)

    def assign_visible_pending(self):
        rows=[self.proxy.mapToSource(self.proxy.index(row,0)).row() for row in range(self.proxy.rowCount())]
        rows=[row for row in rows if self.records[row]["properties"]["review"]==0]
        name=self.class_box.currentText().strip()
        if not name:
            self.assign_rows([])
            return
        if not rows:
            QMessageBox.information(self,self.t("一括割り当て"),self.t("表示中に未確認の区画がありません。"))
            return
        text=self.t("表示中の未確認 {count} 区画を「{name}」に割り当てて採用します。採用済み・不採用の区画は変更しません。続けますか？",count=len(rows),name=name)
        if QMessageBox.question(self,self.t("一括割り当て"),text,QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes:
            self.assign_rows(rows)

    def adopt_visible_assigned(self):
        rows=[self.proxy.mapToSource(self.proxy.index(row,0)).row() for row in range(self.proxy.rowCount())]
        rows=[row for row in rows if self.records[row]["properties"]["review"]==0 and self.records[row]["properties"].get("target_class","").strip()]
        if not rows:
            QMessageBox.information(self,self.t("採用状態"),self.t("表示中に割り当て済みの未確認区画がありません。"))
            return
        counts={}
        for row in rows:
            name=self.records[row]["properties"]["target_class"]
            counts[name]=counts.get(name,0)+1
        names=", ".join(f"{name}: {count}" for name,count in sorted(counts.items()))
        text=self.t("表示中の割り当て済み {count} 区画を採用します。クラス名は変更しません。写真と照合済みですか？",count=len(rows))+"\n"+names
        if QMessageBox.question(self,self.t("採用状態"),text,QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)==QMessageBox.StandardButton.Yes:
            self.apply_batch(rows,dict(review=1))

    def undo_batch(self):
        if not self.undo_stack:
            return
        previous=self.undo_stack.pop()
        for row,values in previous:
            self.records[row]["properties"].update(values)
        rows=[row for row,_ in previous]
        self.model.dataChanged.emit(self.model.index(min(rows),0),self.model.index(max(rows),self.model.columnCount()-1))
        self.undo_button.setEnabled(bool(self.undo_stack))

    def edit_conditions(self):
        dialog=ParcelConditions(self.proxy.conditions,self.records,self)
        if dialog.exec()==QDialog.DialogCode.Accepted:
            self.set_conditions(dialog.values())

    def set_conditions(self,conditions):
        self.proxy.conditions=dict(conditions)
        self.proxy.invalidateFilter()
        self.conditions_button.setText(self.t("条件で絞り込む…（設定中）" if conditions else "条件で絞り込む…"))
        self.edited(mark_dirty=False)

    def clear_conditions(self):
        self.filter_box.setChecked(False)
        self.set_conditions({})

    def select_source_row(self,row):
        index=self.proxy.mapFromSource(self.model.index(row,0))
        if not index.isValid():
            self.clear_conditions()
            index=self.proxy.mapFromSource(self.model.index(row,0))
        self.table.selectRow(index.row())
        self.table.scrollTo(index)

    def selection_changed(self,current,previous):
        if not current.isValid():
            return
        row=self.proxy.mapToSource(current).row()
        if self.selected_item is not None:
            self.selected_item.setZValue(1)
            self.selected_item.setPen(self.selected_item.data(1))
        item=self.items[row]
        pen=QPen(QColor("#00a6d6"),3)
        pen.setCosmetic(True)
        item.setPen(pen)
        item.setZValue(3)
        self.selected_item=item
        props=self.records[row]["properties"]
        self.detail.setText(f"ID {props['parcel_id']}  |  {reason_text(props.get('reason',''),self.t)}  |  {props.get('main_name','')}")
        if self.metadata.get('forest_gis'):
            try:attributes=json.loads(props.get('source_attr') or '{}')
            except (ValueError,TypeError):attributes={}
            if not isinstance(attributes,dict):attributes={}
            info=self.metadata['forest_gis']
            primary=attributes.get(info.get('species_field')) or '—'
            analysis=attributes.get(info.get('analysis_field')) or '—'
            year=next((attributes[k] for k in ('森林計測年','計測年','調査年') if attributes.get(k)), '—')
            self.detail.setText(f"ID {props['parcel_id']}  |  {self.t('元区画ID')}: {props.get('source_id','')}  |  "
                f"{self.t('樹種')}: {primary}  |  {self.t('解析樹種')}: {analysis}  |  {self.t('森林計測年')}: {year}")
        if self.auto_zoom.isChecked():
            rect=item.boundingRect()
            margin=max(rect.width(),rect.height())*.25+10
            self.view.fitInView(rect.adjusted(-margin,-margin,margin,margin),Qt.AspectRatioMode.KeepAspectRatio)

    def save(self):
        path,_=QFileDialog.getSaveFileName(self,self.t("確認済み区画を保存"),str(self.path.with_stem(self.path.stem+"_reviewed")),
            "GeoPackage (*.gpkg)",options=QFileDialog.Option.DontUseNativeDialog)
        if not path:
            return
        try:
            self.save_to(path)
        except Exception as exc:
            QMessageBox.warning(self,self.t("保存に失敗しました"),str(exc))

    def save_to(self,path):
        """Save the same reviewed model used by the map/table, including test runs."""
        target=Path(path)
        if target.suffix.lower()!=".gpkg":
            target=target.with_suffix(".gpkg")
        save_review(self.path,target,self.records,self.crs,self.schema)
        self.saved_path=target
        self.dirty=False
        self.accept()

    def reject(self):
        if self.dirty and QMessageBox.question(self,self.t("未保存の確認結果"),self.t("確認結果が未保存です。保存せず閉じますか？"),
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:
            return
        super().reject()

    def closeEvent(self,event):
        self.reject()
        event.accept() if not self.isVisible() else event.ignore()


def np_bounds(geometries):
    bounds=[shape(g).bounds for g in geometries]
    return (min(b[0] for b in bounds),min(b[1] for b in bounds),max(b[2] for b in bounds),max(b[3] for b in bounds)) if bounds else (0,0,1,1)
