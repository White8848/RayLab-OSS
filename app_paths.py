"""Keep runtime state outside the application bundle on macOS."""
import os
from pathlib import Path
import sys


APP_VERSION = '0.1.0-beta.8'
APP_DIR = Path(__file__).resolve().parent


def _user_dir():
    setting = os.environ.get('RAYLAB_USER_DIR')
    if setting:
        configured = Path(setting).expanduser()
        if configured.is_absolute():
            return configured
    if sys.platform == 'darwin':
        return Path.home() / 'Library' / 'Application Support' / 'RayLab'
    return APP_DIR


USER_DIR = _user_dir()
WORK_DIR = USER_DIR / 'work'
# Do not start file pickers inside the hidden Library directory.
DIALOG_DIR = Path.home() if sys.platform == 'darwin' else USER_DIR
