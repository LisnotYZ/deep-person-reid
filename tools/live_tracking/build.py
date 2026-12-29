"""Build a portable Windows folder from the current checkout."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtGui import QColor, QImage, QPainter, QPen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEST = ROOT / 'dist' / 'ReIDViewer'
TRACKING = ROOT / 'tools' / 'video_tracking'
RESOURCES = {
    'config.yaml': HERE / 'config.yaml',
    '使用说明.md': HERE / 'README.md',
    'model/best.onnx': ROOT / 'model' / 'best.onnx',
    'model/osnet_x0_25_msmt17.onnx': ROOT / 'model' / 'osnet_x0_25_msmt17.onnx',
    'tools/video_tracking/config.yaml': TRACKING / 'config.yaml',
}


def make_icon(path):
    image = QImage(128, 128, QImage.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(QColor('#C96442'), 1))
    painter.setBrush(QColor('#C96442'))
    painter.drawRoundedRect(4, 4, 120, 120, 26, 26)
    painter.setPen(QPen(QColor('#FAF9F5'), 6))
    for x, dx in ((28, 16), (100, -16)):
        for y, dy in ((28, 16), (100, -16)):
            painter.drawLine(x, y, x + dx, y)
            painter.drawLine(x, y, x, y + dy)
    painter.setBrush(QColor('#FAF9F5'))
    painter.drawEllipse(54, 43, 20, 20)
    painter.drawRoundedRect(46, 73, 36, 12, 6, 6)
    painter.end()
    if not image.save(str(path)):
        raise RuntimeError('Cannot generate Windows icon')


def check_sources(env):
    python = [sys.executable, '-B', '-m']
    subprocess.run(python + ['compileall', '-q', str(HERE), str(TRACKING)],
                   cwd=ROOT, env=env, check=True)
    subprocess.run(python + ['unittest', 'discover', '-s', str(HERE), '-v'],
                   cwd=ROOT, env=dict(env, QT_QPA_PLATFORM='offscreen'),
                   check=True)
    subprocess.run(python + ['unittest', '-v', 'test_tracker',
                             'test_inference_ov', 'test_oc_sort'],
                   cwd=TRACKING, env=env, check=True)


def freeze(work, env):
    icon = work / 'viewer.ico'
    make_icon(icon)
    args = [sys.executable, '-B', '-m', 'PyInstaller', '--noconfirm',
            '--onedir', '--windowed', '--name', DEST.name,
            '--icon', str(icon), '--specpath', str(work),
            '--workpath', str(work / 'pyinstaller'),
            '--distpath', str(work / 'dist'), '--log-level', 'WARN',
            '--paths', str(HERE), '--paths', str(TRACKING),
            '--collect-binaries', 'openvino']
    for module in ('worker', 'config_loader', 'inference_ov', 'tracker',
                   'oc_sort_tracker'):
        args.extend(('--hidden-import', module))
    for module in ('torch', 'torchvision', 'ultralytics', 'av', 'matplotlib',
                   'pandas', 'setuptools', 'pkg_resources'):
        args.extend(('--exclude-module', module))

    ov_dir = Path(importlib.util.find_spec('openvino').origin).parent
    # Some OpenVINO installations supply an external plugin registry.
    for registry in sorted(ov_dir.rglob('plugins.xml')):
        target = Path('openvino') / registry.relative_to(ov_dir).parent
        args.extend(('--add-data', f'{registry}:{target}'))
    subprocess.run(args + [str(HERE / 'viewer.py')], cwd=ROOT, env=env,
                   check=True)

    bundle = work / 'dist' / DEST.name
    libs = bundle / '_internal' / 'openvino' / 'libs'
    # The portable viewer supports CPU, GPU and AUTO, without an NPU backend.
    for library in sorted(libs.glob('openvino_intel_npu_*.dll')):
        library.unlink()
    for name in ('openvino.dll', 'openvino_intel_cpu_plugin.dll',
                 'openvino_intel_gpu_plugin.dll', 'openvino_auto_plugin.dll',
                 'openvino_onnx_frontend.dll', 'tbb12.dll'):
        if not (libs / name).is_file():
            raise FileNotFoundError(f'打包缺少 OpenVINO 运行库：{name}')
    for target, source in RESOURCES.items():
        dest = bundle / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    return bundle


def replace_bundle_contents(bundle, previous):
    """Replace the bundle when Windows denies renaming its root directory."""
    exe = DEST.name + '.exe'
    old_items = sorted(DEST.iterdir(), key=lambda item: item.name != exe)
    new_items = sorted(bundle.iterdir(), key=lambda item: item.name == exe)
    if any(item.resolve() != item for item in old_items + new_items):
        raise ValueError('便携包发布目录不能包含重定向的顶层路径')
    previous.mkdir()
    moves = []
    try:
        for items, target in ((old_items, previous), (new_items, DEST)):
            for item in items:
                dest = target / item.name
                item.rename(dest)
                moves.append((dest, item))
    except OSError:
        for dest, original in reversed(moves):
            dest.rename(original)
        raise


def build():
    for source in RESOURCES.values():
        if not source.is_file():
            raise FileNotFoundError(f'缺少便携包资源：{source}')
    work = ROOT / 'build'
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        temp = Path(temp)
        env = dict(os.environ, PYTHONPYCACHEPREFIX=str(temp / 'bytecode'),
                   PYINSTALLER_CONFIG_DIR=str(temp / 'cache'))
        library = Path(sys.prefix) / 'Library' / 'bin'
        env['PATH'] = str(library) + os.pathsep + env.get('PATH', '')
        check_sources(env)
        bundle = freeze(temp, env)
        # Publish the complete new folder and keep the previous one on failure.
        DEST.parent.mkdir(exist_ok=True)
        previous = temp / 'previous'
        if (DEST.resolve() != DEST or bundle.resolve() != bundle
                or previous.resolve() != previous
                or not bundle.is_relative_to(work)
                or not previous.is_relative_to(work)):
            raise ValueError('便携包目录必须位于当前仓库的 dist 和 build 下')
        if DEST.exists():
            try:
                DEST.rename(previous)
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) != 5:
                    raise
                replace_bundle_contents(bundle, previous)
                print(DEST / 'ReIDViewer.exe')
                return
        try:
            bundle.rename(DEST)
        except OSError:
            if previous.exists():
                previous.rename(DEST)
            raise
    print(DEST / 'ReIDViewer.exe')


if __name__ == '__main__':
    build()
