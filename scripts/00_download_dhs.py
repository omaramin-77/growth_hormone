#!/usr/bin/env python
"""Downloads the DHS survey archives listed in data/raw/urlslist_239536.txt, authenticating with
the DHS_EMAIL and DHS_PASSWORD environment variables. Every file is validated as a real zip;
files already present and valid are skipped.
"""

from __future__ import annotations

import http.cookiejar
import os
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
URL_LIST = REPO_ROOT / "data" / "raw" / "urlslist_239536.txt"
DEST_DIR = REPO_ROOT / "data" / "raw" / "DHS_Datasets"
LOG_CSV = REPO_ROOT / "outputs" / "manifests" / "dhs_download_log.csv"

LOGIN_URL = "https://dhsprogram.com/data/dataset_admin/login_main.cfm"
USER_AGENT = "growthref-downloader/0.1 (research; contact via DHS account)"
MAX_RETRIES = 3
RETRY_SLEEP_S = 5
CHUNK = 1 << 16
LOGIN_TIMEOUT_S = 120
LOGIN_MAX_RETRIES = 4
LOGIN_RETRY_SLEEP_S = 10

# DHS returns this exact phrase (login succeeded) when the logged-in account has not been
# granted access to a given country's dataset -- distinct from a failed login, which returns
# the generic login-page HTML instead. Per-country access is requested/approved separately on
# dhsprogram.com and is not implied by having valid credentials.
NOT_AUTHORIZED_MARKER = "not authorized for this country"


# --------------------------------------------------------------------------- login form


class _LoginFormParser(HTMLParser):
    """Collect the first <form> that contains a password <input>."""

    def __init__(self) -> None:
        super().__init__()
        self._forms: list[dict] = []
        self._cur: dict | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "form":
            self._cur = {"action": a.get("action", ""), "method": a.get("method", "post"),
                         "inputs": []}
        elif tag == "input" and self._cur is not None:
            self._cur["inputs"].append(
                {"name": a.get("name", ""), "type": a.get("type", "text").lower(),
                 "value": a.get("value", "")}
            )

    def handle_endtag(self, tag: str) -> None:
        if tag == "form" and self._cur is not None:
            self._forms.append(self._cur)
            self._cur = None

    def login_form(self) -> dict | None:
        for f in self._forms:
            if any(i["type"] == "password" for i in f["inputs"]):
                return f
        return None


def _opener() -> urllib.request.OpenerDirector:
    jar = http.cookiejar.CookieJar()
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    op.addheaders = [("User-Agent", USER_AGENT)]
    return op


def login(opener: urllib.request.OpenerDirector, email: str, password: str) -> None:
    """Fetch the login form, fill it from its own fields, and submit."""
    html = opener.open(LOGIN_URL, timeout=LOGIN_TIMEOUT_S).read().decode("utf-8", "replace")
    parser = _LoginFormParser()
    parser.feed(html)
    form = parser.login_form()

    data: dict[str, str] = {}
    action = LOGIN_URL
    if form is not None:
        action = urllib.parse.urljoin(LOGIN_URL, form["action"]) or LOGIN_URL
        for inp in form["inputs"]:
            name = inp["name"]
            if not name:
                continue
            if inp["type"] == "password":
                data[name] = password
            elif inp["type"] in ("text", "email") and (
                "email" in name.lower() or "user" in name.lower()
            ):
                data[name] = email
            else:
                data[name] = inp["value"]  # hidden fields, submit button defaults
    if not any(v == password for v in data.values()):
        # Could not find the form; fall back to common DHS field names.
        data = {"UserName": email, "UserPassword": password, "submit": "Login"}
    body = urllib.parse.urlencode(data).encode()
    req = urllib.request.Request(action, data=body, headers={"Referer": LOGIN_URL})
    opener.open(req, timeout=LOGIN_TIMEOUT_S).read()


# --------------------------------------------------------------------------- download


def _filename_from_url(url: str) -> str:
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    fn = q.get("Filename", [""])[0]
    return fn or urllib.parse.quote(url, safe="")


def _download_one(opener, url: str, dest: Path) -> tuple[bool, str]:
    """Download url to dest; return (ok, note). dest is a real zip on success."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with opener.open(url, timeout=120) as resp:
            ctype = resp.headers.get("Content-Type", "")
            with open(tmp, "wb") as fh:
                while True:
                    block = resp.read(CHUNK)
                    if not block:
                        break
                    fh.write(block)
    except Exception as exc:  # noqa: BLE001 - report any transport error
        tmp.unlink(missing_ok=True)
        return False, f"transport error: {exc}"

    if zipfile.is_zipfile(tmp):
        tmp.replace(dest)
        return True, f"ok ({dest.stat().st_size / 1e6:.1f} MB)"

    # Not a zip -> almost always the HTML login page. Capture a snippet, discard.
    snippet = tmp.read_bytes()[:200].decode("utf-8", "replace").replace("\n", " ")
    tmp.unlink(missing_ok=True)
    return False, f"NOT a zip (Content-Type={ctype!r}); starts: {snippet!r}"


def main() -> int:
    email = os.environ.get("DHS_EMAIL")
    password = os.environ.get("DHS_PASSWORD")
    if not email or not password:
        print(
            "ERROR: set DHS_EMAIL and DHS_PASSWORD in the environment first.\n"
            "  PowerShell:  $env:DHS_EMAIL='you@example.com'; $env:DHS_PASSWORD='...'\n"
            "  bash:        export DHS_EMAIL=you@example.com DHS_PASSWORD=...\n"
            "Then re-run:   uv run python scripts/00_download_dhs.py",
            file=sys.stderr,
        )
        return 2
    if not URL_LIST.exists():
        print(f"ERROR: URL list not found: {URL_LIST}", file=sys.stderr)
        return 2

    urls = [ln.strip() for ln in URL_LIST.read_text().splitlines() if ln.strip()]
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {len(urls)} URLs -> {DEST_DIR}")

    opener = _opener()
    print("[download] logging in to dhsprogram.com ...")
    login_exc: Exception | None = None
    for attempt in range(1, LOGIN_MAX_RETRIES + 1):
        try:
            login(opener, email, password)
            login_exc = None
            break
        except Exception as exc:  # noqa: BLE001 - network errors, retried below
            login_exc = exc
            if attempt < LOGIN_MAX_RETRIES:
                print(
                    f"[download] login attempt {attempt}/{LOGIN_MAX_RETRIES} failed "
                    f"({exc}); retrying in {LOGIN_RETRY_SLEEP_S}s ...",
                    file=sys.stderr,
                )
                time.sleep(LOGIN_RETRY_SLEEP_S)
    if login_exc is not None:
        print(f"ERROR: login request failed after {LOGIN_MAX_RETRIES} attempts: {login_exc}",
              file=sys.stderr)
        return 1

    results: list[tuple[str, str, str]] = []  # (filename, status, note)
    downloaded = skipped = failed = not_authorized = 0
    probed = False

    for i, url in enumerate(urls, 1):
        fname = _filename_from_url(url)
        dest = DEST_DIR / fname
        if dest.exists() and zipfile.is_zipfile(dest):
            skipped += 1
            results.append((fname, "skip", "already present and valid"))
            print(f"[{i}/{len(urls)}] {fname:16} skip (present)")
            continue

        ok = False
        note = ""
        for attempt in range(1, MAX_RETRIES + 1):
            ok, note = _download_one(opener, url, dest)
            if ok:
                break
            if NOT_AUTHORIZED_MARKER in note.lower():
                break  # per-country access denial; retrying won't change that
            if "NOT a zip" in note and not probed:
                break  # login almost certainly failed; don't hammer 297 URLs
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP_S)

        # First real fetch is the probe: bail early only on a genuine login failure. A
        # per-country "not authorized" response means login succeeded, so it's a normal
        # per-file failure, not grounds to abort the whole run.
        if not probed:
            probed = True
            if not ok and "NOT a zip" in note and NOT_AUTHORIZED_MARKER not in note.lower():
                print(
                    "\nABORT: the first download was not a zip — login almost certainly "
                    "failed.\n"
                    f"  {fname}: {note}\n"
                    "Check DHS_EMAIL / DHS_PASSWORD, or use the manual cookie fallback in "
                    "this script's header.",
                    file=sys.stderr,
                )
                results.append((fname, "fail", note))
                _write_log(results)
                return 1

        if ok:
            downloaded += 1
            print(f"[{i}/{len(urls)}] {fname:16} {note}")
        elif NOT_AUTHORIZED_MARKER in note.lower():
            not_authorized += 1
            failed += 1
            print(f"[{i}/{len(urls)}] {fname:16} SKIP (not authorized for this country)")
        else:
            failed += 1
            print(f"[{i}/{len(urls)}] {fname:16} FAIL {note}", file=sys.stderr)
        results.append((fname, "ok" if ok else "fail", note))

    _write_log(results)
    print(
        f"\n[download] done: downloaded={downloaded} skipped={skipped} "
        f"failed={failed} (of which not_authorized={not_authorized})"
    )
    print(f"[download] log -> {LOG_CSV.relative_to(REPO_ROOT)}")
    if not_authorized:
        print(
            f"[download] {not_authorized} file(s) skipped: your DHS account is not "
            "authorized for those countries. Request access at dhsprogram.com under "
            "your project's country list if you need them.",
            file=sys.stderr,
        )
    if failed - not_authorized > 0:
        print("[download] some files failed — re-run to retry (idempotent).", file=sys.stderr)
        return 1
    return 0


def _write_log(rows: list[tuple[str, str, str]]) -> None:
    import csv

    with open(LOG_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "status", "note"])
        w.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
