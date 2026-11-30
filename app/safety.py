import ipaddress
import socket
from urllib.parse import urlparse

from . import config


def check_url(url: str) -> None:
    """Raise ValueError if the URL is not a public http(s) address."""
    p = urlparse(url)
    if p.scheme not in ("http", "https"):
        raise ValueError("Only http and https URLs are allowed")
    host = p.hostname
    if not host:
        raise ValueError("URL has no host")
    if config.ALLOW_PRIVATE_HOSTS:
        return
    if host.lower() in ("localhost", "metadata.google.internal"):
        raise ValueError(f"Blocked host: {host}")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise ValueError(f"Cannot resolve host: {host}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            raise ValueError(f"Blocked private/internal address: {ip}")
