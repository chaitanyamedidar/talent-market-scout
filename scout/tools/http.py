"""Shared HTTP layer for every jobs source: timeout, bounded retries, dev cache.

Failures are raised as SourceError with a ``kind`` the caller can act on:
  rate_limited | quota | auth | bad_request | unavailable | timeout
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx

from scout.config import settings

log = logging.getLogger("scout.http")
CACHE_DIR = Path(".cache/http")
SECRET_PARAMS = {"app_id", "app_key", "api_key", "key"}


class SourceError(RuntimeError):
    def __init__(self, source: str, kind: str, message: str):
        super().__init__(message)
        self.source = source
        self.kind = kind


def _cache_path(cache_id: str, params: dict[str, Any], body: Any) -> Path:
    public = {k: v for k, v in sorted(params.items()) if k not in SECRET_PARAMS}
    digest = hashlib.sha256(json.dumps([cache_id, public, body], sort_keys=True).encode()).hexdigest()[:24]
    return CACHE_DIR / f"{digest}.json"


def get_json(source: str, url: str, params: dict[str, Any]) -> dict:
    """GET a JSON document, retrying transient failures with backoff."""
    return request_json(source, "GET", url, params=params)


def post_json(source: str, url: str, body: dict, cache_id: str) -> dict:
    """POST a JSON body. ``cache_id`` names the request without any secret in it."""
    return request_json(source, "POST", url, body=body, cache_id=cache_id)


def request_json(
    source: str,
    method: str,
    url: str,
    params: dict[str, Any] | None = None,
    body: dict | None = None,
    cache_id: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict:
    params = params or {}
    cache_file = _cache_path(cache_id or url, params, body)
    if settings.http_cache and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    last: SourceError | None = None
    for attempt in range(settings.http_max_tries):
        if attempt:
            time.sleep(min(2 ** attempt, 8))
        try:
            response = httpx.request(
                method, url, params=params, json=body, headers=headers, timeout=settings.http_timeout_s
            )
        except httpx.TimeoutException:
            last = SourceError(source, "timeout", f"{source} timed out")
            continue
        except httpx.HTTPError as error:
            last = SourceError(source, "unavailable", f"{source} request failed: {type(error).__name__}")
            continue

        status = response.status_code
        if status == 200:
            try:
                data = response.json()
            except ValueError:
                last = SourceError(source, "unavailable", f"{source} returned invalid JSON")
                continue
            if settings.http_cache:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data), encoding="utf-8")
            return data
        if status == 429:
            last = SourceError(source, "rate_limited", f"{source} rate limit reached")
            retry_after = response.headers.get("retry-after", "")
            if retry_after.isdigit() and int(retry_after) > 10:
                break  # not worth waiting inside one run
            continue
        if status == 402:
            raise SourceError(source, "quota", f"{source} account is out of credits (HTTP 402)")
        if status in (401, 403):
            raise SourceError(source, "auth", f"{source} rejected the API credentials (HTTP {status})")
        if 400 <= status < 500:
            raise SourceError(source, "bad_request", f"{source} rejected the query (HTTP {status})")
        last = SourceError(source, "unavailable", f"{source} server error (HTTP {status})")

    assert last is not None
    log.warning("%s failed after retries: %s", source, last)
    raise last
