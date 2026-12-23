"""Run with python -m tests.gui_smoke. The window stays off screen."""

import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from studio import STYLE, Studio
from tests.test_dense import tiny


def wait(test, timeout=45):
    start = time.monotonic()
    while not test():
        app.processEvents()
        if time.monotonic() - start > timeout:
            raise TimeoutError(w.log)
        time.sleep(0.025)
    app.processEvents()


if __name__ == "__main__":
    app = QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        cfg = QSettings(str(base / "test.ini"), QSettings.IniFormat)
        with patch("studio.QSettings", return_value=cfg):
            w = Studio()
        w.setAttribute(Qt.WA_DontShowOnScreen)
        w.show()
        source = base / "Тест пробел.gguf"
        tiny(source)
        w.load(str(source))
        wait(lambda: not w.busy)
        assert w.action.isEnabled() and w.key() == "dense"
        w.action.click()
        wait(lambda: not w.busy)
        assert w.folder == base and w.progress.value() == 100, w.log
        print("GUI conversion OK")
        w.out.setText(str(base / "new.gguf"))
        w.action.click()
        wait(lambda: w.proc is not None and w.proc.processId() != 0)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            w.action.click()
        wait(lambda: not w.busy)
        assert not list(base.glob(".sm75-*")) and not (base / "new.gguf").exists()
        print("Cancel OK")
        w.close()
