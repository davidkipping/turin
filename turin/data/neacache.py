"""A local snapshot of the NASA Exoplanet Archive tables turin reads, used only
when the archive is down.

The archive's TAP service goes away for hours at a time, and a batch run then
fails target after target at the ephemeris query. Whenever a live query
succeeds, ``maybe_refresh`` downloads the two whole tables turin queries
(``cumulative`` for KOIs, ``toi`` for TOIs; a few MB) if the snapshot is older
than ``MAX_AGE_DAYS``. When a query cannot be answered live, ``answer`` serves
it from the snapshot by filtering the saved rows, in the shape the archive
would have returned, so ``ephemeris._query_*`` is unchanged. Only the four
query forms ``ephemeris.py`` issues are understood; anything else is not
answered and the live error stands.
"""

import os
import re
import time

import requests

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "turin", "nea")
MAX_AGE_DAYS = 7
REFRESH_TIMEOUT = 180  # seconds; whole tables

TABLES = {
    "cumulative": ("select kepoi_name,koi_period,koi_time0bk,koi_depth,"
                   "koi_duration,koi_ingress from cumulative"),
    "toi": ("select toi,pl_orbper,pl_tranmid,pl_trandep,pl_trandurh "
            "from toi"),
}
KEY = {"cumulative": "kepoi_name", "toi": "toi"}


class Answer:
    """What ``_tap_get`` returns: the part of ``requests.Response`` turin uses."""

    def __init__(self, text: str, table: str, age_days: float):
        self.text = text
        self.table = table
        self.age_days = age_days


def _path(table: str) -> str:
    return os.path.join(CACHE_DIR, f"{table}.csv")


def has_snapshot() -> bool:
    return all(os.path.exists(_path(t)) for t in TABLES)


def age_days(table: str) -> float:
    return (time.time() - os.path.getmtime(_path(table))) / 86400.0


def _write(table: str, text: str) -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = f"{_path(table)}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, _path(table))


def refresh(tap_url: str, *, log=None) -> bool:
    """Download both tables; the snapshot is replaced only if both arrive
    complete (a header and at least 100 rows)."""
    texts = {}
    for table, query in TABLES.items():
        resp = requests.get(tap_url, params={"query": query, "format": "csv"},
                            timeout=REFRESH_TIMEOUT)
        resp.raise_for_status()
        if len(resp.text.strip().split("\n")) < 100:
            return False
        texts[table] = resp.text
    for table, text in texts.items():
        _write(table, text)
    if log:
        log("[ephemeris] saved a local snapshot of the Exoplanet Archive "
            f"({CACHE_DIR})")
    return True


def maybe_refresh(tap_url: str, *, log=None) -> None:
    """Refresh a missing or stale snapshot; never raises (the live answer in
    hand matters more than the copy)."""
    try:
        if has_snapshot() and max(age_days(t) for t in TABLES) < MAX_AGE_DAYS:
            return
        refresh(tap_url, log=log)
    except Exception:
        pass


def _rows(table: str):
    with open(_path(table)) as fh:
        lines = fh.read().strip().split("\n")
    return lines[0], lines[1:]


def _unquote(field: str) -> str:
    """The archive quotes its name columns (``"1031.01"``)."""
    return field.strip().strip('"')


def _float(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _matcher(query: str):
    """``(table, keep)`` for one of ephemeris.py's four query forms, else
    None. ``keep`` takes the row's key field as text."""
    q = " ".join(query.split())
    m = re.search(r"from cumulative where kepoi_name='([^']+)'$", q)
    if m:
        name = m.group(1)
        return "cumulative", lambda k: k == name
    m = re.search(r"from cumulative where kepoi_name like '([^']+)%' "
                  r"and kepoi_name!='([^']+)'$", q)
    if m:
        prefix, name = m.groups()
        return "cumulative", lambda k: k.startswith(prefix) and k != name
    m = re.search(r"from toi where toi=([0-9.]+)$", q)
    if m:
        number = float(m.group(1))
        return "toi", lambda k: _float(k) == number
    m = re.search(r"from toi where toi>=([0-9.]+) and toi<([0-9.]+) "
                  r"and toi!=([0-9.]+)$", q)
    if m:
        lo, hi, number = (float(x) for x in m.groups())
        return "toi", lambda k: lo <= _float(k) < hi and _float(k) != number
    return None


def answer(query: str):
    """The snapshot's answer to ``query`` as an ``Answer``, or None when there
    is no snapshot or the query is not one of the four forms. A target the
    snapshot lacks gets a header and no rows, which is what the archive says
    for an unknown target."""
    match = _matcher(query)
    if match is None or not has_snapshot():
        return None
    table, keep = match
    header, rows = _rows(table)
    names = [_unquote(n) for n in header.split(",")]
    col = names.index(KEY[table])
    out = [header] + [r for r in rows
                      if keep(_unquote(r.split(",")[col]))]
    return Answer("\n".join(out) + "\n", table, age_days(table))


if __name__ == "__main__":
    from turin.data.ephemeris import TAP_URL
    ok = refresh(TAP_URL, log=print)
    print("snapshot saved" if ok else "snapshot NOT saved: the archive "
          "returned short tables")
