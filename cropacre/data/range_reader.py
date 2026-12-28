"""Seekable public COG reader that resumes incomplete HTTP ranges."""
import io
import time

import requests


class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.session = requests.Session()
        self.pos = 0
        self.size = None
        self.etag = None
        self.start = 0
        self.block = self._fetch(0, 32768)

    def close(self):
        self.session.close()
        super().close()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise ValueError("negative position")
        self.pos = pos
        return pos

    def _fetch(self, start, length):
        data = bytearray()
        end = start + length - 1
        failures = 0
        while len(data) < length:
            offset = start + len(data)
            headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
            if self.etag:
                headers["If-Match"] = self.etag
            try:
                with self.session.get(self.url, headers=headers, stream=True, timeout=(8, 12)) as r:
                    r.raise_for_status()
                    span, _, total = r.headers.get("Content-Range", "").partition("/")
                    if r.status_code != 206 or span != f"bytes {offset}-{end}" or not total.isdigit():
                        raise OSError("Invalid S3 byte range")
                    if self.size is not None and self.size != int(total):
                        raise OSError("S3 object changed during read")
                    self.size = int(total)
                    self.etag = r.headers.get("ETag", self.etag)
                    for part in r.iter_content(16384):
                        data.extend(part)
                    if len(data) == length:
                        break
                    raise requests.ConnectionError("Short S3 response")
            except requests.RequestException:
                failures += 1
                if failures >= 5:
                    raise
                time.sleep(0.5 * failures)
        return bytes(data)

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.pos
        stop = min(self.pos + size, self.size)
        out = bytearray()
        while self.pos < stop:
            if not self.start <= self.pos < self.start + len(self.block):
                n = min(self.size - self.pos, max(32768, min(stop - self.pos, 524288)))
                self.block = self._fetch(self.pos, n)
                self.start = self.pos
            part = self.block[self.pos-self.start:stop-self.start]
            out.extend(part)
            self.pos += len(part)
        return bytes(out)
