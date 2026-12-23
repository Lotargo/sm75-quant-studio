"""SM75 Quant Studio, local desktop UI."""

import sys

if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    from convert import worker

    sys.exit(worker(sys.argv[2]))

import json
import re
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from catalog import MODES, ROOT, inspect
from convert import validate_output
from engines import dense
from ui.art import STYLE, icon


def box(host=None, row=False, gap=10, pad=0):
    b = (QHBoxLayout if row else QVBoxLayout)(host)
    b.setContentsMargins(pad, pad, pad, pad)
    b.setSpacing(gap)
    return b


def label(text="", style="", wrap=False):
    a = QLabel(text)
    a.setTextFormat(Qt.PlainText)
    a.setObjectName(style)
    a.setWordWrap(wrap)
    return a


def btn(title, action, pic="", style="", color="#d9dbef"):
    b = QPushButton(title)
    b.setObjectName(style)
    if pic:
        b.setIcon(icon(pic, color))
        b.setIconSize(QSize(18, 18))
    b.clicked.connect(action)
    b.setCursor(Qt.PointingHandCursor)
    return b


def frame(kind="card"):
    f = QFrame()
    f.setObjectName(kind)
    return f


def prop(w, k, v):
    w.setProperty(k, v)
    w.style().unpolish(w)
    w.style().polish(w)
    w.update()


def gib(n):
    return (
        f"{n / 1024**3:.2f} ГиБ".replace(".", ",")
        if n >= 1024**3
        else f"{n / 1024**2:.1f} МиБ".replace(".", ",")
    )


def pathrow(field, slot, tip):
    b = box(row=True, gap=8)
    b.addWidget(field, 1)
    choose = btn("", slot, "folder")
    choose.setToolTip(tip)
    choose.setAccessibleName(tip)
    choose.setFixedSize(44, 43)
    b.addWidget(choose)
    return b


class Scan(QThread):
    done = Signal(object, str)

    def __init__(self, path, parent):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            self.done.emit(inspect(self.path), "")
        except Exception as e:
            self.done.emit(None, str(e) or type(e).__name__)


class Options(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Настройки")
        self.resize(610, 325)
        c = box(self, gap=12, pad=24)
        c.addWidget(label("Настройки", "h"))
        c.addWidget(label("Папка среды конвертации", "value"))
        self.home = QLineEdit(str(parent.home))
        c.addLayout(pathrow(self.home, self.pickhome, "Выбрать папку с work и vendor"))
        c.addWidget(
            label(
                "Для CUDA, энкодера, Q8_CR и импорта через llama.cpp. Выберите папку проекта после установки среды.",
                "muted",
                True,
            )
        )
        c.addWidget(label("Профиль Dense Mixed", "value"))
        self.profile = QLineEdit(str(parent.profile))
        c.addLayout(pathrow(self.profile, self.pickprofile, "Выбрать профиль JSON"))
        r = box(row=True)
        r.addWidget(label("Потоки CPU для GGUF", "value"))
        self.cpu = QSpinBox()
        self.cpu.setRange(1, 32)
        self.cpu.setValue(parent.threads)
        r.addStretch()
        r.addWidget(self.cpu)
        c.addLayout(r)
        r = box(row=True)
        r.addWidget(btn("По умолчанию", self.reset, style="ghost"))
        r.addStretch()
        r.addWidget(btn("Отмена", self.reject))
        r.addWidget(btn("Сохранить", self.accept, style="primary"))
        c.addLayout(r)

    def pickhome(self):
        path = QFileDialog.getExistingDirectory(self, "Корень среды", self.home.text())
        if path:
            self.home.setText(path)

    def pickprofile(self):
        path = QFileDialog.getOpenFileName(
            self, "Профиль Dense", self.profile.text(), "JSON (*.json)"
        )[0]
        if path:
            self.profile.setText(path)

    def reset(self):
        self.home.setText(str(ROOT))
        self.profile.setText(str(dense.PROFILE))
        self.cpu.setValue(4)

    def accept(self):
        try:
            if (
                not Path(self.home.text()).is_dir()
                or dense.load(Path(self.profile.text()))["architecture"] != "qwen3"
            ):
                raise ValueError("Проверьте папку среды и профиль Qwen3.")
        except Exception as e:
            QMessageBox.warning(self, "Настройки", str(e))
            return
        super().accept()


class Studio(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("main")
        self.setWindowTitle("SM75 Quant Studio")
        self.setWindowIcon(icon("logo", size=64))
        self.setAcceptDrops(True)
        self.resize(990, 665)
        self.setMinimumSize(852, 610)
        self.settings = QSettings("Lotargo", "SM75 Quant Studio")
        self.home = Path(self.settings.value("home", str(ROOT)))
        self.profile = Path(self.settings.value("profile", str(dense.PROFILE)))
        self.threads = int(self.settings.value("threads", 4))
        self.model = self.proc = self.scan = self.folder = None
        self.log = ""
        self.busy = False
        self.clock = QTimer(self)
        self.clock.setInterval(350)
        self.clock.timeout.connect(self.poll)
        main = box(self, gap=18, pad=26)
        bar = box(row=True)
        mark = label()
        mark.setPixmap(icon("logo", size=34).pixmap(34, 34))
        bar.addWidget(mark)
        bar.addWidget(label("SM75 Quant Studio", "brand"))
        bar.addStretch()
        bar.addWidget(label("Локально", "accent"))
        self.gear = btn("Настройки", self.options, "settings", "ghost")
        bar.addWidget(self.gear)
        main.addLayout(bar)
        self.tray = frame("tray")
        tr = box(self.tray, True, 18, 22)
        self.badge = label()
        self.badge.setPixmap(icon("upload", "#bcb0ff", 30).pixmap(30, 30))
        tr.addWidget(self.badge)
        names = box(gap=5)
        self.name = label("Перетащите модель сюда", "h")
        self.caption = label("Файл GGUF, safetensors или папка Hugging Face", "muted")
        for l in (self.name, self.caption):
            l.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            names.addWidget(l)
        tr.addLayout(names, 1)
        tr.addWidget(btn("Файл", self.pickfile, "file"))
        tr.addWidget(btn("Папка", self.pickdir, "folder"))
        main.addWidget(self.tray)
        mid = box(row=True, gap=16)
        self.left = frame()
        c = box(self.left, gap=10, pad=20)
        c.addWidget(label("Параметры конвертации", "h"))
        c.addSpacing(5)
        c.addWidget(label("Метод", "muted"))
        self.combo = QComboBox()
        self.combo.setEnabled(False)
        self.combo.addItem("Сначала выберите модель")
        self.combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.arrow = label()
        self.arrow.setPixmap(icon("down", "#aaaec3", 16).pixmap(16, 16))
        self.arrow.setParent(self.combo)
        self.arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.combo.currentIndexChanged.connect(self.mode)
        c.addWidget(self.combo)
        self.desc = label(
            "Совместимые методы появятся после проверки весов.", "muted", True
        )
        self.desc.setMinimumHeight(37)
        c.addWidget(self.desc)
        c.addStretch(1)
        c.addWidget(label("Выходной файл", "muted"))
        self.out = QLineEdit()
        self.out.setPlaceholderText("Рядом с исходной моделью")
        self.out.textChanged.connect(self.ready)
        self.target = QWidget()
        self.target.setLayout(pathrow(self.out, self.pickout, "Сохранить как"))
        self.target.setEnabled(False)
        c.addWidget(self.target)
        c.addWidget(
            label("Рядом сохранится отчёт JSON с контрольной суммой.", "muted", True)
        )
        mid.addWidget(self.left, 6)
        right = frame()
        r = box(right, gap=13, pad=20)
        t = box(row=True)
        self.heading = label("Поддержка", "h")
        t.addWidget(self.heading)
        t.addStretch()
        self.tag = label("Автоопределение", "tag")
        t.addWidget(self.tag)
        r.addLayout(t)
        r.addWidget(frame("rule"))
        self.row_names = []
        self.values = []
        self.fields = [
            "Источник",
            "Тензоры",
            "Размер весов",
            "Результат",
            "Вычисления",
            "Размер на выходе",
        ]
        hints = iter(
            ["Dense · CR · TQ", "GGUF", "INT8 · W4A4", "INT8", "INT8", "Перепаковка"]
        )
        for title in [
            "Qwen3",
            "Gemma 4",
            "Krea 2",
            "WAN 2.2 5B",
            "Qwen3-VL 4B",
            "Comfy Q8_CR",
        ]:
            row = box(row=True)
            self.row_names.append(label(title, "muted"))
            row.addWidget(self.row_names[-1])
            row.addStretch()
            value = label(next(hints), "value")
            self.values.append(value)
            row.addWidget(value)
            r.addLayout(row)
        r.addStretch(1)
        self.reduction = label("", "accent")
        self.reduction.hide()
        r.addWidget(self.reduction)
        mid.addWidget(right, 4)
        main.addLayout(mid, 1)
        bottom = frame()
        footer = box(bottom, True, 17, 17)
        run = box(gap=10)
        state = box(row=True)
        self.status = label("Ожидание модели", "value")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.elapsed = label("", "muted")
        state.addWidget(self.status, 1)
        state.addWidget(self.elapsed)
        run.addLayout(state)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setValue(0)
        run.addWidget(self.progress)
        footer.addLayout(run, 1)
        self.journal = btn("Журнал", self.logs, "log", "ghost")
        footer.addWidget(self.journal)
        self.action = btn("Конвертировать", self.act, "start", "primary", "#18220d")
        self.action.setMinimumWidth(204)
        self.action.setEnabled(False)
        footer.addWidget(self.action)
        main.addWidget(bottom)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        QTimer.singleShot(0, self.adjust)

    def adjust(self):
        self.arrow.move(self.combo.width() - 28, (self.combo.height() - 16) // 2)
        for obj in [self.caption, self.name, self.status]:
            if obj.toolTip():
                obj.setText(
                    obj.fontMetrics().elidedText(
                        obj.toolTip(), Qt.ElideMiddle, obj.width() - 2
                    )
                )

    def say(self, msg):
        self.status.setToolTip(msg)
        self.status.setText(msg)
        self.adjust()

    def options(self):
        dialog = Options(self)
        if dialog.exec():
            self.home = Path(dialog.home.text()).resolve()
            self.profile = Path(dialog.profile.text()).resolve()
            self.threads = dialog.cpu.value()
            for k, v in [
                ("home", str(self.home)),
                ("threads", self.threads),
                ("profile", str(self.profile)),
            ]:
                self.settings.setValue(k, v)
            self.ready()

    def dragEnterEvent(self, e):
        urls = e.mimeData().urls()
        if not self.busy and len(urls) == 1 and urls[0].isLocalFile():
            e.acceptProposedAction()
            prop(self.tray, "hover", True)

    def dragLeaveEvent(self, e):
        prop(self.tray, "hover", False)

    def dropEvent(self, e):
        prop(self.tray, "hover", False)
        if not self.busy:
            self.load(e.mimeData().urls()[0].toLocalFile())
            e.acceptProposedAction()

    def pickfile(self):
        self.load(
            QFileDialog.getOpenFileName(
                self,
                "Выберите модель",
                self.last(),
                "Веса (*.gguf *.safetensors model.safetensors.index.json config.json)",
            )[0]
        )

    def pickdir(self):
        self.load(QFileDialog.getExistingDirectory(self, "Папка модели", self.last()))

    def last(self):
        return self.settings.value("last", "")

    def pickout(self):
        ext = MODES[self.key()].ext
        p = QFileDialog.getSaveFileName(
            self, "Выходной файл", self.out.text(), f"{ext} (*.{ext})"
        )[0]
        if p:
            self.out.setText(p)

    def lock(self, state):
        self.busy = state
        for w in (self.left, self.gear, self.tray):
            w.setDisabled(state)

    def load(self, p):
        if not p or self.busy:
            return
        self.lock(True)
        self.model = None
        self.folder = None
        self.action.setEnabled(False)
        self.action.setText("Конвертировать")
        self.action.setIcon(icon("start", "#18220d"))
        self.settings.setValue("last", str(Path(p).parent))
        self.name.setToolTip("")
        self.name.setText("Анализ модели…")
        self.caption.setToolTip(str(p))
        self.say("Проверяю заголовки и архитектуру…")
        self.progress.setRange(0, 0)
        self.elapsed.clear()
        self.log = str(p) + "\n"
        self.scan = Scan(p, self)
        self.scan.done.connect(self.loaded)
        self.scan.finished.connect(self.scan.deleteLater)
        self.scan.start()

    def loaded(self, m, error):
        self.model = m
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.lock(False)
        self.combo.blockSignals(True)
        self.combo.clear()
        prop(self.tray, "loaded", bool(m))
        self.name.setToolTip(m.title if m else "Файл не распознан")
        self.caption.setToolTip(str(m.path) if m else error)
        self.badge.setPixmap(
            icon("cube" if m else "upload", "#c6ff8c" if m else "#bcb0ff", 30).pixmap(
                30, 30
            )
        )
        self.heading.setText("Сводка")
        self.reduction.hide()
        for v, title in zip(self.row_names, self.fields):
            v.setText(title)
        for v in self.values:
            v.setText("·")
        if m:
            for v, s in zip(self.values, [m.kind, str(m.count), gib(m.size)]):
                v.setText(s)
            for k in m.modes:
                mode = MODES[k]
                self.combo.addItem(
                    mode.title + ("   ·   Эксперимент" if mode.experimental else ""), k
                )
        can = bool(m and m.modes)
        if not can:
            self.combo.addItem("Нет совместимых методов")
        self.target.setEnabled(can)
        self.combo.setEnabled(can)
        self.combo.blockSignals(False)
        self.tag.setText("Распознано" if can else "Недоступно")
        self.log += (m.title + "  " + ", ".join(m.modes) if m else error) + "\n"
        self.mode()

    def key(self):
        return self.combo.currentData()

    def mode(self):
        k = self.key()
        m = self.model
        if not k:
            self.out.clear()
            msg = m.note if m else self.caption.toolTip()
            self.desc.setText(msg[:170])
            self.log += msg + "\n"
            self.say("Выберите другой источник")
            self.action.setEnabled(False)
            return
        md = MODES[k]
        self.reduction.hide()
        self.tag.setText("Эксперимент" if md.experimental else "Распознано")
        self.desc.setText(md.hint)
        self.values[3].setText("GGUF" if md.ext == "gguf" else "Safetensors")
        self.values[4].setText(md.runtime)
        self.values[5].setText(
            gib(m.exact)
            if k == "q4dense" or (k == "dense" and self.profile == dense.PROFILE)
            else "После записи"
        )
        self.out.setText(str(m.output(k)))
        self.ready()

    def ready(self):
        if self.busy or not self.model or not self.key():
            return
        self.folder = None
        self.action.setIcon(icon("start", "#18220d"))
        self.action.setText("Конвертировать")
        self.action.setEnabled(False)
        self.progress.setValue(0)
        self.elapsed.clear()
        self.out.setToolTip(self.out.text())
        k = self.key()
        if k == "dense" and self.profile != dense.PROFILE:
            self.desc.setText("Профиль из настроек · " + self.profile.name)
            self.values[5].setText("После записи")
        elif k == "dense":
            self.desc.setText(MODES[k].hint)
            self.values[5].setText(gib(self.model.exact))
        self.saving(
            self.model.exact if k == "dense" and self.profile == dense.PROFILE else 0
        )
        try:
            validate_output(self.model, k, Path(self.out.text()).absolute(), self.home)
        except Exception as e:
            self.say(str(e))
            return
        msg = "Готово к конвертации"
        if k == "q4dense":
            msg = "Дополнительный GGUF для Strata · требуется основной файл модели"
        if k == "w4a4" and self.model.arch == "qwen3":
            msg = "W4A4 на Qwen3 прошёл только 1 из 12 тестов"
        if k in ("q8_0", "q5_k_m") and self.model.path.is_dir():
            msg = "Потребуется временный BF16 GGUF"
        self.say(msg)
        self.action.setEnabled(True)

    def saving(self, size):
        if self.key() == "q4dense":
            self.reduction.hide()
            return
        self.reduction.setVisible(0 < size < self.model.size)
        if size:
            self.reduction.setText(
                f"Экономия {gib(self.model.size - size)}   /   {1 - size / self.model.size:.0%}"
            )

    def act(self):
        if self.proc:
            if (
                QMessageBox.question(
                    self,
                    "Остановка",
                    "Остановить конвертацию и убрать временные файлы?",
                )
                == QMessageBox.Yes
                and self.proc
            ):
                self.stopping = True
                self.proc.kill()
            return
        if self.folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder)))
            return
        try:
            self.dest = Path(self.out.text()).absolute()
            validate_output(self.model, self.key(), self.dest, self.home)
            self.scratch = tempfile.TemporaryDirectory(
                dir=self.dest.parent, prefix=".sm75-", ignore_cleanup_errors=True
            )
            self.tmp = Path(self.scratch.name)
            job = self.tmp / "job.json"
            job.write_text(
                json.dumps(
                    dict(
                        source=str(self.model.path),
                        dest=str(self.dest),
                        key=self.key(),
                        threads=self.threads,
                        home=str(self.home),
                        profile=str(self.profile),
                    )
                ),
                encoding="utf-8",
            )
        except Exception as e:
            self.say(str(e))
            return
        self.lock(True)
        self.stopping = False
        self.action.setText("Остановить")
        self.action.setIcon(icon("stop", "#ffb9c3"))
        self.action.setObjectName("stop")
        prop(self.action, "run", True)
        self.say("Подготовка конвертера…")
        self.progress.setRange(0, 0)
        self.start = time.monotonic()
        self.log = ""
        self.proc = QProcess(self)
        self.proc.finished.connect(self.finish)
        self.proc.errorOccurred.connect(self.process_error)
        args = [] if getattr(sys, "frozen", False) else [str(Path(__file__).resolve())]
        self.proc.start(sys.executable, args + ["--worker", str(job)])
        self.clock.start()

    def process_error(self, code):
        if code == QProcess.FailedToStart:
            self.finish(1)

    def poll(self):
        if not self.proc:
            return
        dur = int(time.monotonic() - self.start)
        self.elapsed.setText(f"{dur // 60:02}:{dur % 60:02}")
        path = self.tmp / "worker.log"
        if not path.exists():
            return
        self.log = path.read_text(encoding="utf-8", errors="replace")[-250000:]
        if not self.log.strip():
            return
        line = self.log.strip().splitlines()[-1]
        hits = re.findall(r"(?m)^\s*\[?\s*(\d+)\s*(?:/|of)\s*(\d+)", self.log)
        if hits:
            n, total = map(int, hits[-1])
            self.progress.setRange(0, 100)
            self.progress.setValue(min(99, 100 * n // max(total, 1)))
        if line.startswith("[") and hits:
            self.say(f"Квантование тензоров   {n} / {total}")
        else:
            self.say(line[:120])

    def finish(self, code, *_):
        if not self.proc:
            return
        self.clock.stop()
        self.poll()
        self.proc.deleteLater()
        self.proc = None
        self.lock(False)
        self.progress.setRange(0, 100)
        self.action.setObjectName("primary")
        prop(self.action, "run", False)
        self.action.setEnabled(True)
        if code == 0 and self.dest.exists():
            self.progress.setValue(100)
            self.values[5].setText(gib(self.dest.stat().st_size))
            self.saving(self.dest.stat().st_size)
            self.folder = self.dest.parent
            self.say(
                "Дополнение Strata и отчёт сохранены"
                if self.key() == "q4dense"
                else "Модель и отчёт сохранены"
            )
            self.action.setText("Открыть папку")
            self.action.setIcon(icon("folder", "#18220d"))
        else:
            self.progress.setValue(0)
            self.action.setText("Повторить")
            self.action.setIcon(icon("start", "#18220d"))
            err = self.tmp / "error.txt"
            msg = (
                err.read_text(encoding="utf-8")
                if err.exists()
                else "Ошибка конвертации. Откройте журнал."
            )
            self.say("Конвертация остановлена" if self.stopping else msg)
        self.scratch.cleanup()

    def logs(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Журнал конвертации")
        dialog.resize(780, 480)
        c = box(dialog, pad=18)
        view = QPlainTextEdit()
        view.setReadOnly(True)

        def refresh():
            if view.toPlainText() != (self.log or "Пока нет записей"):
                view.setPlainText(self.log or "Пока нет записей")
                view.verticalScrollBar().setValue(view.verticalScrollBar().maximum())

        refresh()
        timer = QTimer(dialog)
        timer.timeout.connect(refresh)
        timer.start(900)
        c.addWidget(view)
        r = box(row=True)
        r.addWidget(
            btn(
                "Копировать", lambda: QApplication.clipboard().setText(self.log), "copy"
            )
        )
        r.addStretch()
        r.addWidget(btn("Закрыть", dialog.accept))
        c.addLayout(r)
        dialog.exec()
        timer.stop()
        dialog.deleteLater()

    def closeEvent(self, event):
        if self.busy:
            event.ignore()
            if self.proc:
                self.act()
            return
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    win = Studio()
    win.show()
    if len(sys.argv) > 1:
        win.load(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
