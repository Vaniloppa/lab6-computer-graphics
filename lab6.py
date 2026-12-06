import sys
import math
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QGridLayout, QMessageBox,
    QFileDialog
)
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtCore import Qt

# Масштаб нелинейного преобразования: S = ширина / NL_DIV.
# Координаты пикселей нормируются на S, чтобы sinh(x') не уходил в бесконечность.
NL_DIV = 4.0


def numpy_to_qpixmap(arr):
    arr = np.ascontiguousarray(arr.astype(np.uint8))
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


def load_image(path):
    qimg = QImage(path)
    if qimg.isNull():
        raise ValueError(f"Не удалось загрузить: {path}")
    qimg = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w = qimg.width()
    h = qimg.height()
    ptr = qimg.bits()
    ptr.setsize(qimg.sizeInBytes())
    # Строки QImage выровнены по 4 байта, поэтому bytesPerLine может быть
    # больше 3 * w. Читаем строки целиком и отбрасываем байты выравнивания.
    rows = np.frombuffer(ptr, dtype=np.uint8).reshape(h, qimg.bytesPerLine())
    return rows[:, :w * 3].reshape(h, w, 3).copy()


def sample(src, i1, j1):
    # Для каждого пикселя результата берём пиксель исходного изображения
    # с координатами (i1, j1). Если координаты вне изображения - белый цвет.
    h, w = src.shape[:2]
    res = np.full(src.shape, 255, dtype=np.uint8)

    xi = np.round(i1).astype(np.int64)
    yi = np.round(j1).astype(np.int64)

    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    res[ok] = src[yi[ok], xi[ok]]
    return res


def grid(img):
    # Координаты i (столбец) и j (строка) всех пикселей результата.
    h, w = img.shape[:2]
    j, i = np.mgrid[0:h, 0:w]
    return i.astype(np.float64), j.astype(np.float64)


def affine_forward(src, phi, k):
    # Прямое аффинное преобразование: поворот на угол phi относительно центра
    # и масштабирование в k раз, результат записывается в центр.
    # Прямое преобразование: p' = k * R(phi) * (p - c) + c.
    # Чтобы не было пропусков, для каждого пикселя результата
    # вычисляем координаты в исходном изображении по обратной функции:
    # p = R(-phi) * (p' - c) / k + c.
    h, w = src.shape[:2]
    cx = w / 2
    cy = h / 2
    i, j = grid(src)

    di = i - cx
    dj = j - cy

    i1 = (di * math.cos(phi) + dj * math.sin(phi)) / k + cx
    j1 = (-di * math.sin(phi) + dj * math.cos(phi)) / k + cy

    return sample(src, i1, j1)


def affine_inverse(src, phi, k):
    # Обратное аффинное преобразование: поворот на угол -phi и масштабирование
    # в 1/k раз. Для каждого пикселя результата берём пиксель
    # преобразованного изображения по прямой функции:
    # p' = k * R(phi) * (p - c) + c.
    h, w = src.shape[:2]
    cx = w / 2
    cy = h / 2
    i, j = grid(src)

    di = i - cx
    dj = j - cy

    i1 = k * (di * math.cos(phi) - dj * math.sin(phi)) + cx
    j1 = k * (di * math.sin(phi) + dj * math.cos(phi)) + cy

    return sample(src, i1, j1)


def sinh_transform(src):
    # Функциональное преобразование координат: i = sinh(x'), j = y'.
    # Обратная функция: x' = asinh(i), y' = j.
    # Координата x отсчитывается от центра и нормируется на S.
    h, w = src.shape[:2]
    cx = w / 2
    s = w / NL_DIV
    i, j = grid(src)

    i1 = np.arcsinh((i - cx) / s) * s + cx
    j1 = j

    return sample(src, i1, j1)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ЛР №6 — Геометрические преобразования (вариант 5)")
        self.resize(1300, 850)

        self.image = None
        self.res_affine = None
        self.res_restore = None
        self.res_func = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        params = QGridLayout()
        params.setHorizontalSpacing(6)
        params.setVerticalSpacing(8)

        self.btn_open = QPushButton("Открыть")
        params.addWidget(self.btn_open, 0, 0)

        params.addWidget(QLabel("Угол, град:"), 0, 1)
        self.edit_phi = QLineEdit("30")
        self.edit_phi.setFixedWidth(50)
        params.addWidget(self.edit_phi, 0, 2)

        params.addWidget(QLabel("Масштаб:"), 0, 3)
        self.edit_k = QLineEdit("0.5")
        self.edit_k.setFixedWidth(50)
        params.addWidget(self.edit_k, 0, 4)

        self.btn_affine = QPushButton("Аффинное")
        params.addWidget(self.btn_affine, 0, 5)

        self.btn_restore = QPushButton("Обратное аффинное")
        params.addWidget(self.btn_restore, 0, 6)

        self.btn_func = QPushButton("sinh(x)")
        params.addWidget(self.btn_func, 0, 7)

        self.btn_save_affine = QPushButton("Сохранить аффинное")
        params.addWidget(self.btn_save_affine, 1, 5)

        self.btn_save_restore = QPushButton("Сохранить восстановленное")
        params.addWidget(self.btn_save_restore, 1, 6)

        self.btn_save_func = QPushButton("Сохранить sinh(x)")
        params.addWidget(self.btn_save_func, 1, 7)

        self.lbl_size = QLabel("Размер: -")
        params.addWidget(self.lbl_size, 1, 0, 1, 5)

        root.addLayout(params)

        grid_l = QGridLayout()

        self.lb_src = self.make_label("Исходное изображение")
        self.lb_affine = self.make_label("Аффинное преобразование")
        self.lb_restore = self.make_label("Восстановленное изображение")
        self.lb_func = self.make_label("Функциональное преобразование")

        grid_l.addWidget(self.lb_src, 0, 0)
        grid_l.addWidget(self.lb_affine, 0, 1)
        grid_l.addWidget(self.lb_restore, 1, 0)
        grid_l.addWidget(self.lb_func, 1, 1)
        root.addLayout(grid_l, 1)

        self.btn_open.clicked.connect(self.on_open)
        self.btn_affine.clicked.connect(self.on_affine)
        self.btn_restore.clicked.connect(self.on_restore)
        self.btn_func.clicked.connect(self.on_func)
        self.btn_save_affine.clicked.connect(self.on_save_affine)
        self.btn_save_restore.clicked.connect(self.on_save_restore)
        self.btn_save_func.clicked.connect(self.on_save_func)

    def make_label(self, text):
        lb = QLabel(text)
        lb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lb.setMinimumSize(300, 300)
        lb.setStyleSheet("QLabel { border: 1px solid #888; }")
        return lb

    def show_image(self, label, arr):
        if arr is None:
            return
        pix = numpy_to_qpixmap(arr)
        label.setPixmap(
            pix.scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
        )

    def read_params(self):
        try:
            phi = float(self.edit_phi.text().replace(",", "."))
            k = float(self.edit_k.text().replace(",", "."))
        except ValueError:
            QMessageBox.warning(self, "Ошибка",
                                "Угол и масштаб должны быть числами")
            return None
        if k <= 0:
            QMessageBox.warning(self, "Ошибка",
                                "Масштаб должен быть больше нуля")
            return None
        return math.radians(phi), k

    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть изображение", "",
            "Изображение (*.png *.jpg *.jpeg *.bmp *.ppm *.pgm *.tif *.tiff)"
        )
        if not path:
            return
        try:
            self.image = load_image(path)
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", str(e))
            return

        self.res_affine = None
        self.res_restore = None
        self.res_func = None
        for lb, text in ((self.lb_affine, "Аффинное преобразование"),
                         (self.lb_restore, "Восстановленное изображение"),
                         (self.lb_func, "Функциональное преобразование")):
            lb.clear()
            lb.setText(text)

        h, w = self.image.shape[:2]
        self.lbl_size.setText(f"Размер: {w} x {h}")
        self.show_image(self.lb_src, self.image)

    def on_affine(self):
        if self.image is None:
            QMessageBox.warning(self, "Внимание", "Сначала откройте изображение")
            return
        params = self.read_params()
        if params is None:
            return
        phi, k = params

        self.res_affine = affine_forward(self.image, phi, k)
        self.show_image(self.lb_affine, self.res_affine)

    def on_restore(self):
        if self.res_affine is None:
            QMessageBox.warning(self, "Внимание",
                                "Сначала выполните аффинное преобразование")
            return
        params = self.read_params()
        if params is None:
            return
        phi, k = params

        self.res_restore = affine_inverse(self.res_affine, phi, k)
        self.show_image(self.lb_restore, self.res_restore)

    def on_func(self):
        if self.image is None:
            QMessageBox.warning(self, "Внимание", "Сначала откройте изображение")
            return

        self.res_func = sinh_transform(self.image)
        self.show_image(self.lb_func, self.res_func)

    def save_result(self, arr, default_name):
        if arr is None:
            QMessageBox.warning(self, "Внимание", "Нечего сохранять")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", default_name,
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)"
        )
        if path:
            numpy_to_qpixmap(arr).save(path)

    def on_save_affine(self):
        self.save_result(self.res_affine, "result_affine.png")

    def on_save_restore(self):
        self.save_result(self.res_restore, "result_restore.png")

    def on_save_func(self):
        self.save_result(self.res_func, "result_sinh.png")


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
