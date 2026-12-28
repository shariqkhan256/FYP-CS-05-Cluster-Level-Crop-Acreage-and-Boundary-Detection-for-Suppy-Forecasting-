from unittest.mock import MagicMock, patch

import requests

from cropacre.data.range_reader import RangeReader


def test_resume_short_range():
    def partial():
        yield b"a" * 16384
        raise requests.ConnectionError("interrupted")

    def response(start, parts):
        r = MagicMock(status_code=206)
        r.__enter__.return_value = r
        r.headers = {"Content-Range": f"bytes {start}-32767/32768", "ETag": "same"}
        r.iter_content.return_value = parts
        return r

    with patch("requests.Session.get", side_effect=[
        response(0, partial()), response(16384, [b"b" * 16384])
    ]) as get:
        with RangeReader("https://example.invalid/test.tif") as f:
            f.seek(16382)
            assert f.read(4) == b"aabb"
            assert f.seek(-1, 2) == 32767
            assert f.read(3) == b"b"
        headers = get.call_args.kwargs["headers"]
        assert headers["Range"] == "bytes=16384-32767"
        assert headers["If-Match"] == "same"
