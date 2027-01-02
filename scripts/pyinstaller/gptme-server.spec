# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

# Add the current directory to the path (should be project root)
project_root = Path.cwd()
sys.path.insert(0, str(project_root))

# Include build-time vendored packages (e.g. gptme_sessions from gptme-contrib)
vendor_dir = project_root / 'build' / 'vendor'
pathex = []
if vendor_dir.is_dir():
    sys.path.insert(0, str(vendor_dir))
    pathex.append(str(vendor_dir))

# Define data files to include. Standalone executables serve the modern web UI,
# while the Tauri host already bundles it via frontendDist.
datas = [
    # Standalone VNC view served at /computer when no modern build provides one
    (str(project_root / 'gptme/server/computer_view'), 'gptme/server/computer_view'),
    # Templates for the self-contained HTML conversation export
    (str(project_root / 'gptme/util/export_templates'), 'gptme/util/export_templates'),
    # Include the logo if needed
    (str(project_root / 'media/logo.png'), 'media'),
    # libheif and libde265 (from pi-heif) are LGPLv3: their licence goes with them
    (str(project_root / 'scripts/pyinstaller/licenses'), 'licenses'),
]
if os.environ.get('GPTME_PYINSTALLER_EXCLUDE_WEBUI') != '1':
    datas.insert(
        0,
        (str(project_root / 'gptme/server/webui-dist'), 'gptme/server/webui-dist'),
    )

# Hidden imports - modules that PyInstaller might miss
hiddenimports = [
    # Built-in modules that PyInstaller sometimes misses
    '_struct',
    'struct',
    '_socket',
    '_ssl',
    '_hashlib',
    '_json',
    # CA bundle used when the machine has no system store (gptme/gptme#7198)
    'certifi',
    # gptme modules
    'gptme.server.cli',
    'gptme.server.api_v2',
    'gptme.server.workspace_api',
    'gptme.tools',
    'gptme.tools.shell',
    'gptme.tools.python',
    'gptme.tools.patch',
    'gptme.tools.save',
    'gptme.tools.read',
    'gptme.tools.browser',
    'gptme.tools.vision',
    'gptme.tools.screenshot',
    'gptme.tools.computer',
    'gptme.tools.gh',
    'gptme.tools.tmux',
    'gptme.tools.chats',
    'gptme.tools.rag',
    'gptme.tools.subagent',
    'gptme.llm.llm_openai',
    'gptme.llm.llm_anthropic',
    'gptme.llm.models',
    'gptme.mcp.client',
    # Flask and dependencies
    'flask',
    'flask_cors',
    'werkzeug',
    'jinja2',
    'markupsafe',
    'itsdangerous',
    'click',
    'blinker',
    'importlib_metadata',
    'platformdirs',
    # tiktoken
    'tiktoken_ext.openai_public',
    'tiktoken_ext',
]

# Hooks and context providers are loaded by name via importlib (see
# gptme/hooks/__init__.py, plugin entrypoints), so PyInstaller's static analysis
# never sees them. Without this the frozen server starts with most hooks missing
# ("No module named 'gptme.hooks.cwd_changed'", ...).
hiddenimports += [
    m
    for m in collect_submodules('gptme.hooks') + collect_submodules('gptme.context')
    if '.tests' not in m
]

# External-session discovery (gptme_sessions, vendored at build time from
# gptme-contrib) is imported lazily inside gptme/server/external_sessions.py,
# so PyInstaller's static analysis won't bundle it unless collected here.
if (vendor_dir / 'gptme_sessions').is_dir():
    hiddenimports += [
        m for m in collect_submodules('gptme_sessions') if '.tests' not in m
    ]

# Exclude modules that might cause issues or aren't needed
excludes = [
    'matplotlib',
    'tkinter',
    'IPython.kernel',
    'jupyter',
    'notebook',
    'pytest',
    'sphinx',
    'scipy',  # TTS functionality not needed for server
    'sounddevice',  # TTS functionality not needed for server
    'numpy',  # TTS functionality not needed for server
]

a = Analysis(
    [str(project_root / 'gptme/server/__main__.py')],
    pathex=pathex,
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='gptme-server',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    # macOS release builds sign every collected library with the Developer ID
    # before packing it; signing only the onefile executable leaves them ad-hoc,
    # and the hardened runtime then refuses to load them (gptme/gptme#7213).
    codesign_identity=os.environ.get('GPTME_CODESIGN_IDENTITY') or None,
    entitlements_file=os.environ.get('GPTME_CODESIGN_ENTITLEMENTS') or None,
)
