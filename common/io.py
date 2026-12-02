"""Small helpers shared by the ingestion scripts."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import requests

log = logging.getLogger("ingest")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

USER_AGENT = "nyc-taxi-demand-student-project/1.0"


def http_get(url: str, params: dict | None = None, headers: dict | None = None,
             stream: bool = False, retries: int = 5, timeout: int = 120) -> requests.Response:
    """GET with exponential back-off. Raises after the last failed attempt."""
    h = {"User-Agent": USER_AGENT, **(headers or {})}
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, headers=h, stream=stream, timeout=timeout)
            if r.status_code == 404:
                r.raise_for_status()           # not retryable
            if r.status_code >= 500 or r.status_code == 429:
                raise requests.HTTPError(f"{r.status_code} from {url}")
            r.raise_for_status()
            return r
        except requests.HTTPError as e:
            if getattr(e.response, "status_code", None) == 404 or attempt == retries:
                raise
            wait = 2 ** attempt
            log.warning("attempt %d failed (%s); retrying in %ss", attempt, e, wait)
            time.sleep(wait)
        except requests.RequestException as e:
            if attempt == retries:
                raise
            wait = 2 ** attempt
            log.warning("attempt %d failed (%s); retrying in %ss", attempt, e, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def download_file(url: str, dest: Path, overwrite: bool = False) -> Path:
    """Stream a file to disk atomically (writes .part then renames)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite:
        log.info("skip (exists) %s", dest)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with http_get(url, stream=True, timeout=600) as r, open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    log.info("downloaded %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
