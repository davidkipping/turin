"""The Exoplanet Archive snapshot: refreshed from live answers, served only
when the archive cannot answer."""

import pytest
import requests

from turin.data import ephemeris, neacache

CUM = ("kepoi_name,koi_period,koi_time0bk,koi_depth,koi_duration,koi_ingress\n"
       "\"K00174.01\",56.3,170.1,700,6.1,1.2\n"
       "\"K00174.02\",13.4,140.0,300,3.0,\n"
       "\"K00174.03\",3.1,131.0,100,2.0,0.5\n"
       "\"K01740.01\",9.0,120.0,500,4.0,\n")
TOI = ("toi,pl_orbper,pl_tranmid,pl_trandep,pl_trandurh\n"
       "\"700.01\",37.4,2458400.5,800,3.1\n"
       "\"700.02\",16.1,2458399.0,500,2.5\n"
       "\"7000.01\",2.0,2458390.0,900,1.5\n")


class Resp:
    def __init__(self, text, status=200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"{self.status_code} Server Error")
            err.response = self
            raise err


@pytest.fixture
def snap(tmp_path, monkeypatch):
    monkeypatch.setattr(neacache, "CACHE_DIR", str(tmp_path / "nea"))
    monkeypatch.setattr(neacache, "MAX_AGE_DAYS", 7)
    monkeypatch.setattr(ephemeris, "_eph_cache", {})
    monkeypatch.setattr(ephemeris, "_other_eph_cache", {})
    monkeypatch.setattr(ephemeris.time, "sleep", lambda s: None)
    return tmp_path


def save(text_cum=CUM, text_toi=TOI):
    neacache._write("cumulative", text_cum)
    neacache._write("toi", text_toi)


def down(monkeypatch, status=503):
    def get(*a, **k):
        return Resp("", status)
    monkeypatch.setattr(ephemeris.requests, "get", get)


def test_no_snapshot_means_no_answer(snap):
    assert neacache.answer("select a from toi where toi=700.01") is None


def test_the_four_query_forms_are_answered_like_the_archive(snap):
    save()
    a = neacache.answer("select kepoi_name,koi_period,koi_time0bk,koi_depth,"
                        "koi_duration,koi_ingress from cumulative "
                        "where kepoi_name='K00174.01'")
    assert a.text.split("\n")[1] == "\"K00174.01\",56.3,170.1,700,6.1,1.2"
    assert len(a.text.strip().split("\n")) == 2
    # the siblings in one system, not the system 1740 KOI that shares a prefix
    a = neacache.answer("select x from cumulative where kepoi_name like "
                        "'K00174.%' and kepoi_name!='K00174.01'")
    assert [r.split(",")[0].strip('"') for r in a.text.strip().split("\n")[1:]] == [
        "K00174.02", "K00174.03"]
    a = neacache.answer("select x from toi where toi=700.01")
    assert a.text.strip().split("\n")[1].startswith('"700.01",')
    a = neacache.answer("select x from toi where toi>=700 and toi<701 "
                        "and toi!=700.01")
    assert [r.split(",")[0].strip('"') for r in a.text.strip().split("\n")[1:]] == [
        "700.02"]


def test_an_unknown_target_gets_a_header_and_no_rows(snap):
    save()
    a = neacache.answer("select x from toi where toi=999.01")
    assert a.text.strip() == TOI.split("\n")[0]


def test_an_unrecognised_query_is_not_answered(snap):
    save()
    assert neacache.answer("select * from toi") is None


def test_ephemeris_falls_back_to_the_snapshot_when_the_archive_is_down(
        snap, monkeypatch, capsys):
    save()
    down(monkeypatch)
    eph = ephemeris.get_ephemeris("KOI-174.01")
    assert eph["period"] == 56.3 and eph["epoch"] == 170.1
    assert eph["ingress"] == 1.2
    eph = ephemeris.get_ephemeris("TOI-700.01")
    assert eph["epoch"] == pytest.approx(2458400.5 - ephemeris.BTJD_OFFSET)
    others = ephemeris.get_other_planet_ephemerides("TOI-700.01")
    assert [o["period"] for o in others] == [16.1]
    assert "local snapshot" in capsys.readouterr().err


def test_with_a_snapshot_the_outage_is_not_waited_out(snap, monkeypatch):
    save()
    down(monkeypatch)
    waits = []
    monkeypatch.setattr(ephemeris.time, "sleep", waits.append)
    ephemeris.get_ephemeris("KOI-174.01")
    assert sum(waits) <= 10


def test_without_a_snapshot_the_outage_still_raises(snap, monkeypatch):
    down(monkeypatch)
    with pytest.raises(requests.HTTPError):
        ephemeris.get_ephemeris("KOI-174.01")


def test_a_client_error_is_not_masked_by_the_snapshot(snap, monkeypatch):
    save()
    down(monkeypatch, status=400)
    with pytest.raises(requests.HTTPError):
        ephemeris.get_ephemeris("KOI-174.01")


def test_a_live_answer_refreshes_a_missing_snapshot(snap, monkeypatch):
    big_cum = CUM + "".join(f"\"K9{i:04d}.01\",1,2,3,4,\n" for i in range(120))
    big_toi = TOI + "".join(f"\"9{i:03d}.01\",1,2458000,3,4\n" for i in range(120))

    def get(url, params=None, timeout=None):
        q = params["query"]
        if "where" in q:
            return Resp(CUM if "cumulative" in q else TOI)
        return Resp(big_cum if "cumulative" in q else big_toi)

    monkeypatch.setattr(ephemeris.requests, "get", get)
    assert not neacache.has_snapshot()
    ephemeris.get_ephemeris("KOI-174.01")
    assert neacache.has_snapshot()
    assert neacache.answer("select x from toi where toi=9005.01") is not None


def test_a_short_table_does_not_replace_the_snapshot(snap, monkeypatch):
    save()
    monkeypatch.setattr(neacache.requests, "get",
                        lambda *a, **k: Resp("toi\n1\n"))
    assert neacache.refresh("http://x") is False
    assert neacache.answer("select x from toi where toi=700.01") is not None


def test_a_fresh_snapshot_is_not_downloaded_again(snap, monkeypatch):
    save()
    calls = []
    monkeypatch.setattr(neacache.requests, "get",
                        lambda *a, **k: calls.append(1))
    neacache.maybe_refresh("http://x")
    assert calls == []
