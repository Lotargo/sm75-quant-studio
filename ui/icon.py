from pathlib import Path

from art import icon
from PIL import Image
from PySide6.QtWidgets import QApplication

app = QApplication([])
path = Path("work/icon.png")
icon("logo", size=256).pixmap(256, 256).save(str(path))
Image.open(path).save(
    "work/studio.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)]
)
