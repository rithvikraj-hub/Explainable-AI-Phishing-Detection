import re
import numpy as np
from urllib.parse import urlparse


def extract_features(url):
    url = str(url)
    parsed = urlparse(url if "://" in url else "//" + url)
    host = (parsed.hostname or "").lower()
    domain = host.removeprefix("www.").split(".")[0]

    return [
        len(url),
        len(host),
        len(domain),
        sum(c.isdigit() for c in url),
        sum(c.isdigit() for c in domain),
        url.count("."),
        url.count("-"),
        url.count("@"),
        url.count("?"),
        url.count("="),
        url.count("/"),
        int(url.lower().startswith("https://")),
        int("@" in url),
        int("-" in domain),
        int(bool(re.search(r"\d", domain))),
        sum(c.isalpha() for c in domain) / max(len(domain), 1),
    ]


def feature_matrix(urls):
    return np.asarray([extract_features(u) for u in urls], dtype=float)
