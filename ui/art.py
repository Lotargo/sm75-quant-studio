from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

SHAPES = {
    "logo": '<path fill="#7760ed" d="M1 14 12 20 23 14V18L12 24 1 18Z"/><path fill="#aaa0ff" d="M1 8 12 14 23 8V12L12 18 1 12Z"/><path fill="#c6ff8c" d="M1 6 12 0 23 6 12 12Z"/>',
    "upload": '<path d="M3 15v4a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-4M12 16V3m-6 6 6-6 6 6"/>',
    "folder": '<path d="M3 19V5q0-1 1-1h5l3 3h8q1 0 1 1v11q0 1-1 1H4q-1 0-1-1ZM3 10H21"/>',
    "file": '<path d="M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h6"/>',
    "settings": '<path d="M3 6h4m4 0h10M3 12h10m4 0h4M3 18h3m4 0h11"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="8" cy="18" r="2"/>',
    "start": '<path d="M5 12h14m-6-6 6 6-6 6"/>',
    "check": '<path d="m4 12 5 5L20 6"/>',
    "log": '<path d="M3 5h18v14H3zM6 9l3 3-3 3m6 0h5"/>',
    "down": '<path d="m6 9 6 6 6-6"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2"/>',
    "cube": '<path d="m12 2 10 5v10l-10 5-10-5V7L12 2ZM2 7l10 5 10-5m-10 5v10"/>',
    "copy": '<rect x="8" y="8" width="12" height="13" rx="2"/><path d="M5 16H3V3h12v2"/>',
}


def icon(name, color="#e7e8f4", size=20):
    stroke = "none" if name == "logo" else color
    raw = f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="{stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{SHAPES[name]}</svg>'
    p = QPixmap(size * 2, size * 2)
    p.fill(Qt.transparent)
    paint = QPainter(p)
    QSvgRenderer(raw.encode()).render(paint)
    paint.end()
    p.setDevicePixelRatio(2)
    return QIcon(p)


STYLE = """
QWidget{background:transparent;color:#f0f1f7;font:14px 'Segoe UI';}
QWidget#main,QDialog,QMessageBox{background:#101116;}
QFrame#card{background:#191b23;border:1px solid #2d303c;border-radius:16px;}
QFrame#tray{background:#191b24;border:1px dashed #5e5a80;border-radius:14px;}
QFrame#tray[hover="true"]{background:#222438;border:1px dashed #bcafff;}
QFrame#tray[loaded="true"]{background:#1b1d27;border:1px solid #383b4d;}
QLabel#brand{font-size:21px;font-weight:650;}
QLabel#h{font-size:18px;font-weight:600;}
QLabel#muted{color:#a7abbe;font-size:13px;}
QLabel#tag{font-size:12px;font-weight:600;color:#c0b9ff;background:#2c2947;border-radius:6px;padding:4px 9px;}
QLabel#small{font-size:12px;color:#a6acbf;font-weight:600;letter-spacing:1px;}
QLabel#value{font-size:14px;font-weight:600;}
QLabel#accent{color:#c6ff8c;font-weight:600;}
QLabel#notice{color:#e8c887;font-size:13px;}
QFrame#rule{background:#30323f;max-height:1px;min-height:1px;}
QPushButton{background:#262935;border:1px solid #3b3e50;border-radius:9px;padding:8px 13px;font-weight:500;min-height:20px;}
QPushButton:hover{background:#323548;border:1px solid #6d708e;}
QPushButton:pressed{background:#1e2030;}
QPushButton:disabled{background:#21232e;color:#72788e;border-color:#323644;}
QPushButton#primary{background:#c6ff8c;color:#15230e;font-size:15px;font-weight:650;border:0;padding:13px;}
QPushButton#primary:hover{background:#dbffad;}
QPushButton#primary:disabled{background:#30343e;color:#888fa3;}
QPushButton#stop{background:#482a32;color:#ffacb5;padding:12px;}
QPushButton#ghost{background:transparent;color:#c3c6d6;border:1px solid transparent;}
QPushButton#ghost:hover{background:#262938;}
QComboBox,QLineEdit,QSpinBox,QPlainTextEdit{border:1px solid #383b4b;border-radius:9px;padding:10px 12px;background:#11131a;min-height:21px;selection-background-color:#6651cc;}
QComboBox{font-size:15px;font-weight:600;padding-right:24px;}
QComboBox:disabled,QLineEdit:disabled{color:#82889d;background:#171922;}
QComboBox:focus,QLineEdit:focus,QSpinBox:focus{border:1px solid #a798ff;}
QComboBox::drop-down{border:none;width:36px;}
QComboBox QAbstractItemView{background:#242632;selection-background-color:#453e72;color:#f0f0f7;border:1px solid #414354;padding:4px;outline:0;}
QPlainTextEdit{font:13px 'Consolas';}
QProgressBar{border:0;border-radius:3px;background:#303342;min-height:6px;max-height:6px;}
QProgressBar::chunk{background:#bdaeff;border-radius:3px;}
QToolTip{color:white;background:#2e3140;padding:5px;border:1px solid #434759;}
"""
