import re
import ipaddress
from urllib.parse import urlparse


def extract_url_features(url):
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    full_url = url

    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0

    parts = hostname.split(".") if hostname else []
    subdomains = max(0, len(parts) - 2)

    # Dataset examples: URLLength is one less than the full URL length.
    length = max(0, len(full_url) - 1)

    # Dataset examples suggest excluding the first hostname character.
    letters = sum(c.isalpha() for c in hostname[1:])

    digits = sum(c.isdigit() for c in full_url)

    obfuscated_chars = len(re.findall(r"%[0-9a-fA-F]{2}", full_url))
    has_obfuscation = int(obfuscated_chars > 0)

    return {
        "URLLength": length,
        "IsDomainIP": is_ip,
        "TLDLength": len(parts[-1]) if parts else 0,
        "NoOfSubDomain": subdomains,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": obfuscated_chars,
        "ObfuscationRatio": obfuscated_chars / length if length else 0,
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": round(letters / length, 3) if length else 0,
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": round(digits / length, 3) if length else 0,
        "NoOfEqualsInURL": full_url.count("="),
        "NoOfQMarkInURL": full_url.count("?"),
        "NoOfAmpersandInURL": full_url.count("&"),
        "IsHTTPS": int(parsed.scheme == "https"),
    }