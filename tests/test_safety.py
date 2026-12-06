import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.safety import check_url


def blocked(url):
    try:
        check_url(url)
    except ValueError:
        return True
    return False


def test_blocks_bad_schemes():
    assert blocked("file:///etc/passwd")
    assert blocked("ftp://example.com")
    assert blocked("javascript:alert(1)")


def test_blocks_private_and_metadata():
    for u in ("http://localhost", "http://127.0.0.1", "http://10.0.0.5",
              "http://192.168.1.1", "http://169.254.169.254/latest/meta-data"):
        assert blocked(u), u


def test_allows_public_ip():
    assert not blocked("http://93.184.216.34")
