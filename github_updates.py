"""Read RayLab releases and stage verified installers. Never execute downloaded files."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import platform
import re
import ssl
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


RELEASES_URL = 'https://github.com/White8848/RayLab-OSS/releases'
_API = 'https://api.github.com/repos/White8848/RayLab-OSS/releases?per_page=100'
_VERSION = re.compile(r'([0-9]+)\.([0-9]+)\.([0-9]+)(?:-(beta|rc)\.([0-9]+))?')
_SHA256 = re.compile(r'[a-f0-9]{64}')
_CHUNK = 256 * 1024


class UpdateError(Exception):
    """A message suitable for display in the workbench."""


class UpdateCancelled(UpdateError):
    pass


@dataclass(frozen=True)
class Release:
    version: str
    page_url: str
    filename: str = ''
    download_url: str = ''
    sha256: str = ''
    size: int = 0


def _version_key(version):
    if not isinstance(version, str) or len(version) > 64:
        return None
    match = _VERSION.fullmatch(version)
    if not match:
        return None
    major, minor, patch, channel, serial = match.groups()
    return (int(major), int(minor), int(patch), {'beta': 0, 'rc': 1, None: 2}[channel], int(serial or 0))


def _installer_name(version):
    system, machine = platform.system(), platform.machine().lower()
    if system == 'Darwin' and machine in ('arm64', 'aarch64'):
        return f'RayLab-{version}-macOS-arm64.dmg'
    if system == 'Windows' and machine in ('amd64', 'x86_64'):
        return f'RayLab-{version}-windows-x64-setup.exe'
    return ''


def _trusted_installer(release):
    return (_version_key(release.version) is not None and release.filename
            and release.filename == _installer_name(release.version)
            and release.download_url == f'{RELEASES_URL}/download/v{release.version}/{release.filename}'
            and isinstance(release.sha256, str) and _SHA256.fullmatch(release.sha256)
            and type(release.size) is int and 0 < release.size <= 2**31)


def select_release(rows, current: str) -> Release | None:
    """Choose by version precedence, independent of GitHub publication order."""
    best = _version_key(current)
    if best is None:
        raise UpdateError('无法识别当前版本，请前往 GitHub 发布页查看。')
    if not isinstance(rows, list):
        raise UpdateError('GitHub 返回的版本列表无效，请稍后重试。')
    stable = '-' not in current
    selected = None
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('tag_name'), str):
            raise UpdateError('GitHub 返回的版本信息不完整，请稍后重试。')
        tag = row['tag_name']
        if not tag.startswith('v') or row.get('draft') or (stable and row.get('prerelease')):
            continue
        version = tag[1:]
        key = _version_key(version)
        if not key or key <= best or (stable and '-' in version):
            continue
        selected, best = row, key
    if selected is None:
        return None

    version = selected['tag_name'][1:]
    page = f'{RELEASES_URL}/tag/v{version}'
    name = _installer_name(version)
    assets = selected.get('assets')
    if not name or not isinstance(assets, list):
        return Release(version, page)
    for asset in assets:
        if not isinstance(asset, dict) or asset.get('name') != name or asset.get('state') != 'uploaded':
            continue
        digest = asset.get('digest')
        if isinstance(digest, str) and digest.startswith('sha256:'):
            release = Release(version, page, name, asset.get('browser_download_url'), digest[7:], asset.get('size'))
            if _trusted_installer(release):
                return release
    # A new version may be published before a matching binary or checksum exists.
    return Release(version, page)


class _AssetRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != 'https' or target.netloc not in (
                'release-assets.githubusercontent.com', 'objects.githubusercontent.com',
                'github-releases.githubusercontent.com'):
            raise UpdateError('更新地址异常，已停止访问。请前往 GitHub 发布页核对。')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@contextmanager
def _request(url):
    req = Request(url, headers={'User-Agent': 'RayLab-Update',
                                'Accept': 'application/vnd.github+json' if url == _API else 'application/octet-stream'})
    try:
        # The default HTTPS handler validates the certificate and hostname.
        with build_opener(_AssetRedirect).open(req, timeout=20) as response:
            if response.status != 200:
                raise UpdateError('GitHub 返回了不完整的数据，请稍后重试。')
            yield response
    except HTTPError as exc:
        exc.close()
        if exc.code in (403, 429):
            raise UpdateError('GitHub 暂时限制了访问，请稍后重试。') from exc
        raise UpdateError(f'GitHub 请求失败（HTTP {exc.code}），请稍后重试。') from exc
    except (URLError, TimeoutError, ConnectionError, ssl.SSLError, HTTPException) as exc:
        raise UpdateError('无法连接 GitHub，请检查网络连接后重试。') from exc


def check_update(current: str) -> Release | None:
    """Blocking call for the update worker. Use the releases list to include betas."""
    try:
        with _request(_API) as response:
            limit = 4 * 1024 * 1024
            data = response.read(limit + 1)
        if len(data) > limit:
            raise UpdateError('GitHub 版本列表过大，请前往发布页查看。')
        return select_release(json.loads(data), current)
    except (ValueError, RecursionError) as exc:
        raise UpdateError('无法读取 GitHub 版本信息，请稍后重试。') from exc
    except OSError as exc:
        raise UpdateError('无法读取 GitHub 版本信息，请检查网络连接。') from exc


def _verify(stream, release, progress, cancelled, output=None):
    digest = hashlib.sha256()
    total = 0
    while True:
        if cancelled():
            raise UpdateCancelled('下载已取消。')
        block = stream.read(_CHUNK)
        if not block:
            break
        total += len(block)
        if total > release.size:
            raise UpdateError('安装包大小与发布信息不符。')
        digest.update(block)
        if output is not None:
            output.write(block)
        progress(total, release.size)
    if total != release.size or digest.hexdigest() != release.sha256:
        if output is None:
            raise FileExistsError
        raise UpdateError('安装包未通过 SHA-256 校验，请重新下载。')


def download_update(release: Release, directory: Path, progress, cancelled) -> Path:
    """Keep partial data private until the exact expected size and SHA-256 match."""
    if not _trusted_installer(release):
        raise UpdateError('没有适用于本机且可校验的安装包，请查看 GitHub 发布页。')
    if cancelled():
        raise UpdateCancelled('下载已取消。')
    directory = Path(directory)
    destination = directory / release.filename
    temporary = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink():
            raise FileExistsError
        if destination.exists():
            if not destination.is_file() or destination.stat().st_size != release.size:
                raise FileExistsError
            with destination.open('rb') as existing:
                _verify(existing, release, progress, cancelled)
            return destination
        with _request(release.download_url) as response:
            with NamedTemporaryFile(dir=directory, prefix='RayLab-', suffix='.part', delete=False) as output:
                temporary = Path(output.name)
                _verify(response, release, progress, cancelled, output)
        if cancelled():
            raise UpdateCancelled('下载已取消。')
        # Do not replace an unrelated file created while this download was in progress.
        if os.name == 'nt':
            os.rename(temporary, destination)  # Windows refuses to overwrite the destination.
        else:
            os.link(temporary, destination)
        return destination
    except FileExistsError as exc:
        raise UpdateError('下载目录已有同名文件，无法确认其完整性。已保留原文件，请移走后重试。') from exc
    except OSError as exc:
        raise UpdateError('无法保存安装包，请检查下载目录的权限和剩余空间。') from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
