import numpy as np
import pandas as pd

from ingest.download import parse_open_meteo
from ml.disruptions import fe_regression


def test_parse_open_meteo():
    payload = {"hourly": {"time": ["2025-01-01T00:00", "2025-01-01T01:00"],
                          "temperature_2m": [1.0, 0.5], "rain": [0.0, 1.2]}}
    df = parse_open_meteo(payload)
    assert list(df.columns) == ["local_time", "temperature_2m", "rain"]
    assert len(df) == 2


def test_fixed_effects_regression_recovers_known_effects():
    """Simulate zone x day data with zone and day shocks; the estimator must find -0.15 / +0.05."""
    rng = np.random.default_rng(0)
    zones, days = 40, 120
    z = np.repeat(np.arange(zones), days)
    d = np.tile(np.arange(days), zones)
    own = rng.poisson(0.3, z.size)
    nb = rng.poisson(1.0, z.size)
    y = rng.normal(0, 0.5, zones)[z] + rng.normal(0, 0.3, days)[d] - 0.15 * own + 0.05 * nb + rng.normal(0, 0.05, z.size)
    df = pd.DataFrame({"zone": z, "day": d, "own": own, "nb": nb, "y": y})
    res = fe_regression(df, "y", ["own", "nb"], "zone", "day", "zone").set_index("term")
    assert abs(res.loc["own", "coef"] + 0.15) < 0.01
    assert abs(res.loc["nb", "coef"] - 0.05) < 0.01
    assert (res["se"] > 0).all()


def test_socrata_paging(monkeypatch):
    """The Open Data downloader keeps requesting pages until a short page arrives."""
    import ingest.download as d

    calls = []

    class Resp:
        def __init__(self, text):
            self.text = text

    def fake_get(url, params=None, headers=None, timeout=None, **kw):
        calls.append(params["$offset"])
        n = 2 if params["$offset"] < 4 else 1
        body = "event_id,event_type\n" + "".join(f"{params['$offset'] + i},Parade\n" for i in range(n))
        return Resp(body)

    monkeypatch.setattr(d, "http_get", fake_get)
    pages = list(d.socrata_pages("bkfu-528j", ["event_id", "event_type"], "1=1", page_size=2))
    assert calls == [0, 2, 4]
    assert sum(len(p) for p in pages) == 5
