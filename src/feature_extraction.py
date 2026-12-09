"""
URL Lexical Feature Extraction Module.

Extracts 22 purely URL-based features from any raw URL string:
- 13 domain-level lexical features (after normalizing an optional leading 'www.')
- 9 URL-wide security and obfuscation indicators (HTTPS, IP host, '@', '%XX',
  query parameters, explicit port, '//' in path, suspicious lure keywords)

Why avoid raw path_length and slash_count?
In the UCI PhiUSIIL dataset, 100% of legitimate samples are root homepages
without paths and with a subdomain (mostly 'www.'). Excluding raw path length
and slash counts while normalizing 'www.' prevents the classifier from falsely
flagging legitimate deep links (such as GitHub repository URLs) as phishing.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Iterable
from urllib.parse import urlparse

import pandas as pd


# Precompiled regular expression for percent-encoding (%XX)
PERCENT_ENCODING_RE = re.compile(r"%[0-9a-fA-F]{2}")

SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "update",
    "account",
    "secure",
    "banking",
    "paypal",
    "confirm",
    "password",
    "webscr",
    "wp-admin",
)

# Ordered list of 22 features returned by extract_url_features()
FEATURE_NAMES: list[str] = [
    "domain_length",
    "tld_length",
    "num_subdomains",
    "is_domain_ip",
    "is_https",
    "domain_num_letters",
    "domain_letter_ratio",
    "domain_num_digits",
    "domain_digit_ratio",
    "domain_num_hyphens",
    "domain_num_dots",
    "char_continuation_rate",
    "domain_entropy",
    "has_at_symbol",
    "has_obfuscation",
    "num_obfuscated_chars",
    "num_equals",
    "num_qmark",
    "num_ampersand",
    "has_port",
    "has_double_slash_in_path",
    "suspicious_keyword_count",
]


def normalize_url(raw_url: str) -> str:
    """
    Clean whitespace and ensure the URL has a scheme so urllib.parse works reliably.

    If a user enters 'github.com/user' without 'http://' or 'https://',
    we prepend 'http://' (never 'https://' by default so we do not falsely
    credit an unspecified URL with HTTPS).
    """
    url = str(raw_url).strip()
    if not url:
        return ""
    if "://" not in url:
        url = f"http://{url}"
    return url


def _is_ip_address(hostname: str) -> int:
    """Return 1 if hostname is a valid IPv4 or IPv6 address, else 0."""
    if not hostname:
        return 0
    cleaned = hostname.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return 1
    except ValueError:
        return 0


def _char_continuation_rate(domain: str) -> float:
    """
    Measure the longest uninterrupted sequence of letters, digits, or symbols
    in the domain divided by domain length (adapted from PhiUSIIL).
    Legitimate domains tend to have longer continuous alphabetic words.
    """
    if not domain:
        return 0.0

    def char_type(ch: str) -> str:
        if ch.isalpha():
            return "L"
        if ch.isdigit():
            return "D"
        return "S"

    max_run = 1
    current_run = 1
    prev_type = char_type(domain[0])

    for ch in domain[1:]:
        curr_type = char_type(ch)
        if curr_type == prev_type:
            current_run += 1
            if current_run > max_run:
                max_run = current_run
        else:
            current_run = 1
            prev_type = curr_type

    return max_run / len(domain)


def _shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (character randomness) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_url_features(raw_url: str) -> dict[str, float | int]:
    """
    Extract 22 purely URL-based lexical and security features from a URL string.

    Parameters
    ----------
    raw_url : str
        Input URL string (with or without scheme).

    Returns
    -------
    dict[str, float | int]
        Dictionary mapping each feature name in FEATURE_NAMES to its numeric value.
    """
    url = normalize_url(raw_url)
    if not url:
        return {name: 0 for name in FEATURE_NAMES}

    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc

    # Separate optional userinfo (user:pass@host) and port (host:8080)
    host_port = netloc.rsplit("@", 1)[-1]
    has_port = 0
    if host_port.startswith("["):
        if "]:" in host_port:
            hostname = host_port.split("]:", 1)[0] + "]"
            has_port = 1
        else:
            hostname = host_port
    elif ":" in host_port:
        hostname, port_str = host_port.rsplit(":", 1)
        has_port = 1 if port_str.isdigit() else 0
    else:
        hostname = host_port

    hostname_lower = hostname.lower()
    # Strip optional leading 'www.' so 'github.com' and 'www.github.com' are consistent
    clean_host = hostname_lower[4:] if hostname_lower.startswith("www.") else hostname_lower

    is_domain_ip = _is_ip_address(clean_host)
    domain_length = len(clean_host)

    # Subdomain and TLD extraction (skipped when host is an IP address)
    if is_domain_ip or not clean_host:
        tld_length = 0
        num_subdomains = 0
    else:
        parts = [p for p in clean_host.split(".") if p]
        if len(parts) >= 2:
            tld_length = len(parts[-1])
            num_subdomains = max(0, len(parts) - 2)
        else:
            tld_length = 0
            num_subdomains = 0

    is_https = 1 if scheme == "https" else 0

    domain_num_letters = sum(1 for ch in clean_host if ch.isalpha())
    domain_num_digits = sum(1 for ch in clean_host if ch.isdigit())
    domain_num_hyphens = clean_host.count("-")
    domain_num_dots = clean_host.count(".")

    domain_letter_ratio = (domain_num_letters / domain_length) if domain_length else 0.0
    domain_digit_ratio = (domain_num_digits / domain_length) if domain_length else 0.0
    char_continuation_rate = _char_continuation_rate(clean_host)
    domain_entropy = _shannon_entropy(clean_host)

    # Security and obfuscation indicators across the full URL
    url_lower = url.lower()
    has_at_symbol = 1 if "@" in url else 0
    obfuscated_matches = PERCENT_ENCODING_RE.findall(url)
    num_obfuscated_chars = len(obfuscated_matches)
    has_obfuscation = 1 if (num_obfuscated_chars > 0 or has_at_symbol) else 0

    num_equals = url.count("=")
    num_qmark = url.count("?")
    num_ampersand = url.count("&")

    after_scheme = url.split("://", 1)[1] if "://" in url else url
    has_double_slash_in_path = 1 if "//" in after_scheme else 0
    suspicious_keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in url_lower)

    return {
        "domain_length": domain_length,
        "tld_length": tld_length,
        "num_subdomains": num_subdomains,
        "is_domain_ip": is_domain_ip,
        "is_https": is_https,
        "domain_num_letters": domain_num_letters,
        "domain_letter_ratio": round(domain_letter_ratio, 6),
        "domain_num_digits": domain_num_digits,
        "domain_digit_ratio": round(domain_digit_ratio, 6),
        "domain_num_hyphens": domain_num_hyphens,
        "domain_num_dots": domain_num_dots,
        "char_continuation_rate": round(char_continuation_rate, 6),
        "domain_entropy": round(domain_entropy, 6),
        "has_at_symbol": has_at_symbol,
        "has_obfuscation": has_obfuscation,
        "num_obfuscated_chars": num_obfuscated_chars,
        "num_equals": num_equals,
        "num_qmark": num_qmark,
        "num_ampersand": num_ampersand,
        "has_port": has_port,
        "has_double_slash_in_path": has_double_slash_in_path,
        "suspicious_keyword_count": suspicious_keyword_count,
    }


def extract_features_batch(urls: Iterable[str]) -> pd.DataFrame:
    """Extract lexical features for a collection of URLs and return a DataFrame."""
    records = [extract_url_features(u) for u in urls]
    return pd.DataFrame(records, columns=FEATURE_NAMES)
