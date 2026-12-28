"""Release matching and verified download tests, independent of network or host OS."""
from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request

import github_updates as updates


def release_row(version, **options):
    row = dict(tag_name=f'v{version}', draft=False, prerelease='-' in version, assets=[])
    row.update(options)
    return row


class GitHubUpdateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(updates.platform, 'system', return_value='Darwin'))
        self.enterContext(patch.object(updates.platform, 'machine', return_value='arm64'))
        self.data = b'sample installer'
        self.asset = dict(name='RayLab-1.0.0-macOS-arm64.dmg', state='uploaded', size=len(self.data),
                          browser_download_url=updates.RELEASES_URL + '/download/v1.0.0/RayLab-1.0.0-macOS-arm64.dmg',
                          digest='sha256:' + hashlib.sha256(self.data).hexdigest())
        self.row = release_row('1.0.0', assets=[self.asset])
        self.release = updates.select_release([self.row], '0.9.0')
        self.directory = Path(self.enterContext(TemporaryDirectory())) / '包'
        self.destination = self.directory / self.asset['name']

    def test_version_order_and_channels(self):
        rows = [release_row('1.0.0-beta.10'), release_row('1.0.0-beta.9'),
                release_row('2.0.0', draft=True), release_row('1.1.0-alpha.1')]
        self.assertEqual(updates.select_release(rows, '1.0.0-beta.8').version, '1.0.0-beta.10')
        self.assertIsNone(updates.select_release(rows, '0.9.0'))
        self.assertIsNone(updates.select_release(rows, '1.0.0-beta.10'))
        rows.append(release_row('1.0.0-rc.1'))
        self.assertEqual(updates.select_release(rows, '1.0.0-beta.11').version, '1.0.0-rc.1')
        rows.extend([self.row, release_row('2.0.0', prerelease=True)])
        self.assertEqual(updates.select_release(rows, '0.9.0').version, '1.0.0')
        self.assertEqual(updates.select_release([self.row], '1.0.0-rc.5').version, '1.0.0')
        self.assertIsNone(updates.select_release(rows, '1.0.0'))
        self.assertIsNone(updates.select_release([], '1.0.0'))

    def test_download_links_are_pinned_to_repo_tag_and_platform(self):
        self.row['html_url'] = 'https://example.net/'
        windows = dict(self.asset, name='RayLab-1.0.0-windows-x64-setup.exe',
                       browser_download_url=updates.RELEASES_URL + '/download/v1.0.0/RayLab-1.0.0-windows-x64-setup.exe')
        self.row['assets'].insert(0, windows)
        with patch.object(updates, '_request', return_value=BytesIO(json.dumps([self.row]).encode())) as get:
            found = updates.check_update('0.2.0')
            get.assert_called_once_with('https://api.github.com/repos/White8848/RayLab-OSS/releases?per_page=100')
        self.assertEqual(found.page_url, updates.RELEASES_URL + '/tag/v1.0.0')
        self.assertEqual(found.filename, self.asset['name'])
        with patch.object(updates.platform, 'system', return_value='Windows'), \
                patch.object(updates.platform, 'machine', return_value='AMD64'):
            self.assertEqual(updates.select_release([self.row], '0.2.0').filename, windows['name'])
        with patch.object(updates.platform, 'machine', return_value='x86_64'):
            self.assertFalse(updates.select_release([self.row], '0.2.0').download_url)

    def test_unverified_assets_only_offer_release_page(self):
        for change in (dict(digest=None), dict(digest='sha256:invalid'), dict(size=-1),
                       dict(state='starter'), dict(name='../other.dmg'),
                       dict(browser_download_url='https://example.org/files/setup.exe')):
            with self.subTest(change=change):
                item = release_row('1.0.0', assets=[dict(self.asset, **change)])
                result = updates.select_release([item], '0.9.0')
                self.assertEqual(result, updates.Release('1.0.0', updates.RELEASES_URL + '/tag/v1.0.0'))
        with patch.object(updates, '_request') as get:
            for change in (dict(download_url='http://github.com'), dict(filename='../a.dmg')):
                with self.assertRaises(updates.UpdateError):
                    updates.download_update(replace(self.release, **change), self.directory, Mock(), lambda: False)
            get.assert_not_called()

    def test_redirect_rejects_downgrade_and_other_hosts(self):
        redirect = updates._AssetRedirect()
        req = Request(self.release.download_url)
        for url in ('http://release-assets.githubusercontent.com/asset', 'https://example.com/',
                    'https://objects.githubusercontent.com@example.org/'):
            with self.assertRaises(updates.UpdateError):
                redirect.redirect_request(req, None, 302, 'Found', {}, url)
        link = 'https://release-assets.githubusercontent.com/abc'
        self.assertEqual(redirect.redirect_request(req, None, 302, 'Found', {}, link).full_url, link)

    def test_malformed_or_unavailable_metadata(self):
        for data in (b'bad json', b'{"message":"api error"}', b'[{}]'):
            with patch.object(updates, '_request', return_value=BytesIO(data)), self.assertRaises(updates.UpdateError):
                updates.check_update('0.1.0')
        with patch.object(updates, 'build_opener') as opener:
            opener.return_value.open.side_effect = HTTPError('https://api.github.com', 429, 'Limit', {}, None)
            with self.assertRaisesRegex(updates.UpdateError, '限制'):
                updates.check_update('0.1.0')
            opener.return_value.open.side_effect = TimeoutError()
            with self.assertRaisesRegex(updates.UpdateError, '网络'):
                updates.check_update('0.1.0')

    def download(self, data, progress=None, cancelled=lambda: False):
        with patch.object(updates, '_request', return_value=BytesIO(data)):
            return updates.download_update(self.release, self.directory, progress or Mock(), cancelled)

    def test_download_commits_only_verified_file_and_reuses_it(self):
        progress = Mock()
        path = self.download(self.data, progress)
        self.assertEqual(path, self.destination)
        self.assertEqual(path.read_bytes(), self.data)
        self.assertEqual(list(self.directory.iterdir()), [path])
        progress.assert_called_with(len(self.data), len(self.data))
        with patch.object(updates, '_request') as get:
            self.assertEqual(updates.download_update(self.release, self.directory, Mock(), lambda: False), path)
            get.assert_not_called()

    def test_cancellation_corruption_and_overrun_remove_partial_files(self):
        for data in (self.data[:5], self.data + b'abc', b'X' * len(self.data)):
            with self.assertRaises(updates.UpdateError):
                self.download(data)
            self.assertEqual(list(self.directory.iterdir()), [])
        progress = Mock()
        with self.assertRaises(updates.UpdateCancelled):
            self.download(self.data, progress, lambda: progress.called)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_existing_files_are_never_replaced(self):
        def competing_writer(*_):
            self.destination.write_bytes(b'keep')
        with self.assertRaises(updates.UpdateError):
            self.download(self.data, competing_writer)
        with self.assertRaises(updates.UpdateError):
            self.download(self.data)
        self.assertEqual(list(self.directory.iterdir()), [self.destination])
        self.assertEqual(self.destination.read_bytes(), b'keep')
        # A previous, corrupt binary can have exactly the expected size.
        self.destination.write_bytes(b'X' * len(self.data))
        with self.assertRaisesRegex(updates.UpdateError, '同名文件.*移走'):
            self.download(self.data)
        self.assertEqual(self.destination.read_bytes(), b'X' * len(self.data))
