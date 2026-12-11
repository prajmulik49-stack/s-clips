"""YouTube Data API v3 upload with a per-channel OAuth refresh token.

Credentials come from the environment (GitHub secrets on the server, ``.env`` locally):
``YT_<X>_CLIENT_ID``, ``YT_<X>_CLIENT_SECRET``, ``YT_<X>_REFRESH_TOKEN`` with X = A or B.
Every video is uploaded as made for kids (COPPA) in the Education category.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from engine.config import ROOT

TOKEN_URI = "https://oauth2.googleapis.com/token"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
CATEGORY_EDUCATION = "27"


class QuotaExceeded(RuntimeError):
    pass


def load_env(path: Path | None = None) -> None:
    """Local runs: fill os.environ from .env next to the repo (real env vars / GitHub secrets win)."""
    for p in [path] if path else [ROOT / ".env", ROOT.parent / ".env"]:
        if p and p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def service(channel: str):
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    p = f"YT_{channel.upper()}"
    missing = [f"{p}_{k}" for k in ("CLIENT_ID", "CLIENT_SECRET", "REFRESH_TOKEN") if not os.environ.get(f"{p}_{k}")]
    if missing:
        raise RuntimeError(f"missing YouTube secrets: {', '.join(missing)}")
    cr = Credentials(None, refresh_token=os.environ[f"{p}_REFRESH_TOKEN"], client_id=os.environ[f"{p}_CLIENT_ID"],
                     client_secret=os.environ[f"{p}_CLIENT_SECRET"], token_uri=TOKEN_URI)
    return build("youtube", "v3", credentials=cr, cache_discovery=False)


def channel_title(svc) -> str:
    try:
        it = svc.channels().list(part="snippet", mine=True).execute().get("items", [])
        return it[0]["snippet"]["title"] if it else "?"
    except Exception:  # noqa: BLE001 - upload-only tokens may not read the channel
        return "?"


def _reason(e) -> str:
    try:
        import json
        return json.loads(e.content)["error"]["errors"][0]["reason"]
    except Exception:  # noqa: BLE001
        return ""


def _fit_tags(tags: list[str], limit: int = 470) -> list[str]:
    out, n = [], 0
    for t in tags:
        t = t.lstrip("#").strip()
        if not t or t in out:
            continue
        c = len(t) + (2 if " " in t else 0) + (1 if out else 0)
        if n + c > limit:
            break
        out.append(t)
        n += c
    return out


def upload(svc, path: Path, title: str, description: str, tags: list[str], privacy: str = "public",
           publish_at: str | None = None, thumbnail: Path | None = None, log=print) -> str:
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload
    status = {"privacyStatus": "private" if publish_at else privacy, "selfDeclaredMadeForKids": True,
              "embeddable": True, "license": "youtube"}
    if publish_at:
        status["publishAt"] = publish_at
    title, description = (x.replace("<", "").replace(">", "") for x in (title, description))    # YouTube rejects < >
    body = {"snippet": {"title": title[:100], "description": description[:4900], "tags": _fit_tags(tags),
                        "categoryId": CATEGORY_EDUCATION, "defaultLanguage": "en", "defaultAudioLanguage": "en"},
            "status": status}
    media = MediaFileUpload(str(path), mimetype="video/mp4", chunksize=16 * 1024 * 1024, resumable=True)
    req = svc.videos().insert(part="snippet,status", body=body, media_body=media)
    resp, tries = None, 0
    while resp is None:
        try:
            _, resp = req.next_chunk()
        except HttpError as e:
            r = _reason(e)
            if e.resp.status == 403 and r in ("quotaExceeded", "uploadLimitExceeded", "rateLimitExceeded", "dailyLimitExceeded"):
                raise QuotaExceeded(r) from e
            if e.resp.status in (500, 502, 503, 504) and tries < 8:
                tries += 1
                time.sleep(2 ** tries)
                continue
            raise
        except (ConnectionError, TimeoutError, OSError):
            if tries >= 8:
                raise
            tries += 1
            time.sleep(2 ** tries)
    vid = resp["id"]
    if thumbnail and Path(thumbnail).exists():
        try:      # custom thumbnails need a phone-verified channel: a refusal never fails the upload
            svc.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(thumbnail), mimetype="image/jpeg")).execute()
        except Exception as e:  # noqa: BLE001
            log(f"[upload] thumbnail not set ({_reason(e) or e}); YouTube picks one")
    return vid


__all__ = ["QuotaExceeded", "load_env", "service", "channel_title", "upload"]
