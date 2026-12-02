"""Window: floor-plan image, detected objects, and a 3D room the user can correct."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .catalog import CORRECTION_CLASSES, WINDOW_CLASSES, canonical, color_for
from .detect import Detector, FloorObject
from .geometry import mesh_for_object, place_on_floor
from .paths import CORRECTIONS

import os

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
import pyqtgraph as pg
import pyqtgraph.opengl as gl


def _draw_order(class_name: str) -> int:
    name = canonical(class_name)
    if name == "zone":
        return 0
    if name in WINDOW_CLASSES:
        return 2
    return 1


def _read_bgr(path: Path) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def _pixmap_from_bgr(image: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    height, width, _ = rgb.shape
    qimage = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())


class PlanView(QGraphicsView):
    def __init__(self, host: "MainWindow") -> None:
        super().__init__()
        self.host = host
        self.setScene(QGraphicsScene(self))
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setBackgroundBrush(QColor("#e7e2d8"))
        self._press_pos = None
        self._rubber: QGraphicsRectItem | None = None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.host.add_mode and self.host.image_bgr is not None:
            self._press_pos = self.mapToScene(event.position().toPoint())
            self._rubber = QGraphicsRectItem()
            self._rubber.setPen(QPen(QColor("#1f4b3a"), 2, Qt.PenStyle.DashLine))
            self.scene().addItem(self._rubber)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            for item in self.items(event.position().toPoint()):
                object_id = item.data(0)
                if object_id:
                    self.host.select_object(int(object_id))
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._press_pos is not None and self._rubber is not None:
            current = self.mapToScene(event.position().toPoint())
            self._rubber.setRect(QRectF(self._press_pos, current).normalized())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._press_pos is not None and self._rubber is not None:
            rect = self._rubber.rect()
            self.scene().removeItem(self._rubber)
            self._rubber = None
            self._press_pos = None
            if rect.width() >= 12 and rect.height() >= 12:
                self.host.add_object(rect.left(), rect.top(), rect.right(), rect.bottom())
            event.accept()
            return
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Floor plan studio")
        self.resize(1280, 820)
        self.detector = Detector()
        self.image_path: Path | None = None
        self.image_bgr: np.ndarray | None = None
        self.objects: list[FloorObject] = []
        self.selected_id: int | None = None
        self.add_mode = False
        self._next_id = 1
        self._build()
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #f4f1ea; color: #1c1b19; font-size: 13px; }
            QPushButton { background: #1f4b3a; color: white; border: 0; padding: 8px 14px; border-radius: 6px; }
            QPushButton:checked { background: #c46b3a; }
            QPushButton:disabled { background: #b7b1a6; }
            QListWidget, QComboBox { background: white; border: 1px solid #d9d3c7; border-radius: 6px; padding: 4px; }
            QLabel#hint { color: #5c574e; }
            """
        )

    def _build(self) -> None:
        self.plan = PlanView(self)
        self.view3d = gl.GLViewWidget()
        self.view3d.setBackgroundColor("#f7f4ee")
        self.view3d.setCameraPosition(distance=800, elevation=28, azimuth=-60)

        open_button = QPushButton("Open floor plan")
        open_button.clicked.connect(self.open_image)
        self.detect_button = QPushButton("Detect")
        self.detect_button.clicked.connect(self.run_detection)
        self.detect_button.setEnabled(False)
        self.add_button = QPushButton("Draw a correction")
        self.add_button.setCheckable(True)
        self.add_button.toggled.connect(self._set_add_mode)
        self.add_button.setEnabled(False)
        save_button = QPushButton("Save corrections")
        save_button.clicked.connect(self.save_corrections)
        top_button = QPushButton("Top view")
        top_button.clicked.connect(self._top_view)

        self.confidence = QSlider(Qt.Orientation.Horizontal)
        self.confidence.setRange(5, 80)
        self.confidence.setValue(25)
        self.confidence_label = QLabel("Confidence 0.25")
        self.confidence.valueChanged.connect(
            lambda value: self.confidence_label.setText(f"Confidence {value / 100:.2f}")
        )

        toolbar = QHBoxLayout()
        for widget in (
            open_button,
            self.detect_button,
            self.add_button,
            save_button,
            top_button,
            self.confidence_label,
            self.confidence,
        ):
            toolbar.addWidget(widget)
        toolbar.addStretch(1)

        splitter = QSplitter()
        splitter.addWidget(self.plan)
        splitter.addWidget(self.view3d)
        splitter.setSizes([640, 640])

        self.object_list = QListWidget()
        self.object_list.currentItemChanged.connect(self._list_selected)
        self.class_combo = QComboBox()
        self.class_combo.addItems(CORRECTION_CLASSES)
        apply_button = QPushButton("Change class")
        apply_button.clicked.connect(self.apply_class)
        remove_button = QPushButton("Remove")
        remove_button.clicked.connect(self.remove_selected)
        self.hint = QLabel("Open a floor-plan image. Detect finds objects. Draw a correction when the model is wrong.")
        self.hint.setObjectName("hint")
        self.hint.setWordWrap(True)

        side = QVBoxLayout()
        side.addWidget(QLabel("Objects"))
        side.addWidget(self.object_list, 1)
        side.addWidget(QLabel("Correct class"))
        side.addWidget(self.class_combo)
        row = QHBoxLayout()
        row.addWidget(apply_button)
        row.addWidget(remove_button)
        side.addLayout(row)
        side.addWidget(self.hint)
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setMinimumWidth(280)

        body = QHBoxLayout()
        body.addWidget(splitter, 1)
        body.addWidget(side_widget)

        root = QVBoxLayout()
        root.addLayout(toolbar)
        root.addLayout(body, 1)
        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)
        self._show_empty_scene()

    def _set_add_mode(self, enabled: bool) -> None:
        self.add_mode = enabled
        self.hint.setText(
            "Drag a rectangle on the plan for the object the model missed."
            if enabled
            else "Select an object, then change its class or remove it."
        )

    def _top_view(self) -> None:
        if self.image_bgr is None:
            return
        height, width = self.image_bgr.shape[:2]
        center = pg.Vector(width / 2.0, height / 2.0, 0.0)
        self.view3d.setCameraPosition(pos=center, distance=max(width, height), elevation=90, azimuth=-90)

    def open_image(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Open floor plan",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if not chosen:
            return
        path = Path(chosen)
        try:
            image = _read_bgr(path)
        except ValueError as exc:
            QMessageBox.warning(self, "Floor plan studio", str(exc))
            return
        self.image_path = path
        self.image_bgr = image
        self.objects = []
        self.selected_id = None
        self._next_id = 1
        self.detect_button.setEnabled(True)
        self.add_button.setEnabled(True)
        self._draw_plan(fit=True)
        self._refresh_list()
        self._rebuild_scene(frame=True)
        self._load_saved_corrections()
        self.hint.setText(f"Loaded {path.name}. Run detection, or draw an object the plan should contain.")

    def _draw_plan(self, fit: bool = False) -> None:
        scene = self.plan.scene()
        scene.clear()
        if self.image_bgr is None:
            return
        pixmap = _pixmap_from_bgr(self.image_bgr)
        scene.addItem(QGraphicsPixmapItem(pixmap))
        for item in self.objects:
            color = QColor(*color_for(item.class_name))
            rect = QGraphicsRectItem(item.x1, item.y1, item.width, item.depth)
            rect.setData(0, item.id)
            pen_width = 4 if item.id == self.selected_id else 2
            rect.setPen(QPen(color, pen_width))
            fill = QColor(color)
            fill.setAlpha(50 if item.id != self.selected_id else 90)
            rect.setBrush(QBrush(fill))
            scene.addItem(rect)
        if fit:
            self.plan.fitInView(scene.itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _refresh_list(self) -> None:
        self.object_list.blockSignals(True)
        self.object_list.clear()
        chosen = None
        for item in self.objects:
            label = f"{item.class_name}   {item.confidence:.2f}"
            if item.corrected or item.source == "user":
                label += "   corrected"
            row = QListWidgetItem(label)
            row.setData(Qt.ItemDataRole.UserRole, item.id)
            self.object_list.addItem(row)
            if item.id == self.selected_id:
                chosen = row
        if chosen is not None:
            self.object_list.setCurrentItem(chosen)
        self.object_list.blockSignals(False)

    def _list_selected(self, current: QListWidgetItem | None) -> None:
        if current is None:
            return
        self.select_object(int(current.data(Qt.ItemDataRole.UserRole)))

    def select_object(self, object_id: int) -> None:
        self.selected_id = object_id
        match = next((item for item in self.objects if item.id == object_id), None)
        if match is not None:
            index = self.class_combo.findText(match.class_name)
            if index >= 0:
                self.class_combo.setCurrentIndex(index)
        self._draw_plan()
        self._refresh_list()
        self._rebuild_scene()

    def add_object(self, x1: float, y1: float, x2: float, y2: float) -> None:
        if self.image_bgr is None:
            return
        height, width = self.image_bgr.shape[:2]
        x1, x2 = sorted((max(0.0, x1), min(float(width), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(height), y2)))
        created = FloorObject(
            id=self._next_id,
            class_name=self.class_combo.currentText(),
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=1.0,
            source="user",
            corrected=True,
        )
        self._next_id += 1
        self.objects.append(created)
        self.add_button.setChecked(False)
        self.select_object(created.id)
        self.hint.setText("Added your object. Change the class if the rectangle should be something else.")

    def apply_class(self) -> None:
        match = next((item for item in self.objects if item.id == self.selected_id), None)
        if match is None:
            self.hint.setText("Select an object first.")
            return
        match.class_name = self.class_combo.currentText()
        match.corrected = True
        self.select_object(match.id)
        self.hint.setText(f"Marked as {match.class_name}. The 3D model uses that class.")

    def remove_selected(self) -> None:
        if self.selected_id is None:
            return
        self.objects = [item for item in self.objects if item.id != self.selected_id]
        self.selected_id = None
        self._draw_plan()
        self._refresh_list()
        self._rebuild_scene()
        self.hint.setText("Removed the object from the plan and the 3D model.")

    def run_detection(self) -> None:
        if self.image_bgr is None:
            return
        user_drawn = [item for item in self.objects if item.source == "user"]
        try:
            detected, note = self.detector.detect(
                self.image_bgr,
                self.confidence.value() / 100.0,
                self.image_path,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Floor plan studio", f"Detection failed.\n{exc}")
            return
        self._next_id = max([item.id for item in detected + user_drawn] or [0]) + 1
        self.objects = detected + user_drawn
        self.selected_id = self.objects[0].id if self.objects else None
        self._draw_plan(fit=True)
        self._refresh_list()
        self._rebuild_scene(frame=True)
        self.hint.setText(
            f"{note} {len(self.objects)} shown. Select a wrong one and change its class, or draw anything that was missed."
        )

    def _show_empty_scene(self) -> None:
        self.view3d.clear()
        grid = gl.GLGridItem()
        grid.setSize(600, 600)
        grid.setSpacing(40, 40)
        self.view3d.addItem(grid)

    def _rebuild_scene(self, frame: bool = False) -> None:
        self.view3d.clear()
        if self.image_bgr is None:
            self._show_empty_scene()
            return
        self._add_floor()
        height = self.image_bgr.shape[0]
        span = float(max(self.image_bgr.shape[:2]))
        # Zones lie on the floor. Windows are glass, so they are drawn after the solid objects.
        ordered = sorted(self.objects, key=lambda item: _draw_order(item.class_name))
        for item in ordered:
            built = mesh_for_object(item.class_name, item.width, item.depth, span)
            if built is None:
                continue
            vertices, faces = built
            center_x, center_y = item.center
            # Image y grows downward. World y grows toward the far edge, which is the top of the plan.
            placed = place_on_floor(vertices, center_x, height - center_y)
            color = color_for(item.class_name)
            if item.id == self.selected_id:
                color = (224, 164, 64)
            name = canonical(item.class_name)
            mesh_height = float(placed[:, 2].max() - placed[:, 2].min())
            if name == "zone" or mesh_height < 10.0:
                alpha, options = 0.18, "translucent"
            elif name in WINDOW_CLASSES:
                alpha, options = 0.62, "translucent"
            else:
                alpha, options = 1.0, "opaque"
            rgba = (*[channel / 255.0 for channel in color], alpha)
            edge = (*[channel / 255.0 * 0.45 for channel in color], 1.0)
            mesh = gl.GLMeshItem(
                vertexes=placed.astype(np.float32),
                faces=faces,
                smooth=False,
                drawFaces=True,
                drawEdges=False,
                color=rgba,
                edgeColor=edge,
                shader=None,
                glOptions=options,
            )
            self.view3d.addItem(mesh)
        if frame:
            self._frame_camera()

    def _frame_camera(self) -> None:
        assert self.image_bgr is not None
        height, width = self.image_bgr.shape[:2]
        center = pg.Vector(width / 2.0, height / 2.0, 0.0)
        self.view3d.setCameraPosition(pos=center, distance=max(width, height) * 1.5, elevation=38, azimuth=-90)

    def _add_floor(self) -> None:
        assert self.image_bgr is not None
        height, width = self.image_bgr.shape[:2]
        scale = max(height, width) / 1024.0
        if scale > 1:
            preview = cv2.resize(
                self.image_bgr,
                (max(1, int(width / scale)), max(1, int(height / scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            preview = self.image_bgr
        rgb = np.ascontiguousarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)[::-1])
        alpha = np.full(rgb.shape[:2] + (1,), 255, dtype=np.uint8)
        # GLImageItem treats axis 0 as x and axis 1 as y, then we tip that plane onto the floor.
        image = np.ascontiguousarray(np.concatenate([rgb, alpha], axis=2).transpose(1, 0, 2))
        texture = gl.GLImageItem(image, smooth=True)
        texture.scale(width / image.shape[0], height / image.shape[1], 1.0, local=True)
        self.view3d.addItem(texture)

    def _correction_path(self) -> Path | None:
        if self.image_path is None:
            return None
        CORRECTIONS.mkdir(parents=True, exist_ok=True)
        return CORRECTIONS / f"{self.image_path.stem}.json"

    def save_corrections(self) -> None:
        path = self._correction_path()
        if path is None:
            self.hint.setText("Open a floor plan before saving corrections.")
            return
        payload = {
            "image": str(self.image_path),
            "objects": [item.to_dict() for item in self.objects],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.hint.setText(f"Saved {len(self.objects)} objects to {path.name}.")

    def _load_saved_corrections(self) -> None:
        path = self._correction_path()
        if path is None or not path.exists():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.objects = [FloorObject(**row) for row in payload.get("objects", [])]
        self._next_id = max([item.id for item in self.objects] or [0]) + 1
        self.selected_id = self.objects[0].id if self.objects else None
        self._draw_plan()
        self._refresh_list()
        self._rebuild_scene()
        self.hint.setText(f"Restored saved corrections from {path.name}.")
