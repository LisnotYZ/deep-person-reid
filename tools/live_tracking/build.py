"""Build a portable Windows folder from the current checkout."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtGui import QColor, QImage, QPainter, QPen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = ROOT / 'dist' / 'ReIDViewer'


def make_icon(path):
    image = QImage(128, 128, QImage.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor('#007769'), 1))
    painter.setBrush(QColor('#007769'))
    painter.drawRoundedRect(4, 4, 120, 120, 26, 26)
    painter.setPen(QPen(QColor('#d5fff4'), 6))
    for x, dx in ((28, 16), (100, -16)):
        for y, dy in ((28, 16), (100, -16)):
            painter.drawLine(x, y, x + dx, y)
            painter.drawLine(x, y, x, y + dy)
    painter.setBrush(QColor('#d5fff4'))
    painter.drawEllipse(54, 43, 20, 20)
    painter.drawRoundedRect(46, 73, 36, 12, 6, 6)
    painter.end()
    if not image.save(str(path)):
        raise RuntimeError('Cannot generate Windows icon')


def build():
    subprocess.run([sys.executable, '-m', 'compileall', '-q', str(HERE)],
                   check=True)
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s',
                    str(HERE), '-v'], check=True)
    work = ROOT / 'build'
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        icon = Path(tmp) / 'viewer.ico'
        make_icon(icon)
        args = [sys.executable, '-m', 'PyInstaller', '--noconfirm',
                '--onedir', '--windowed', '--name', 'ReIDViewer',
                '--exclude-module', 'pkg_resources',
                '--exclude-module', 'setuptools',
                '--icon', str(icon), '--specpath', tmp, '--workpath', tmp,
                '--distpath', str(DEST.parent), '--log-level', 'WARN']
        for name in ('worker.py', 'protocol.py'):
            args += ['--add-data', f'{HERE / name};remote']
        offline = HERE.parent / 'video_tracking'
        for name in ('inference.py', 'tracker.py', 'main.py', 'config.yaml'):
            args += ['--add-data', f'{offline / name};remote']
        subprocess.run(args + [str(HERE / 'viewer.py')], cwd=ROOT, check=True)
    shutil.copy2(HERE / 'config.yaml', DEST)
    shutil.copy2(HERE / 'README.md', DEST / '使用说明.md')
    print(DEST / 'ReIDViewer.exe')


if __name__ == '__main__':
    build()
