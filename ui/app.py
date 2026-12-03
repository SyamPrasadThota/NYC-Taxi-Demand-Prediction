"""Streamlit dashboard.   streamlit run ui/app.py

Three pages:
  Forecast            - pick an hour; past hours use recorded data, the next 16 days use live weather,
                        events and road work, further ahead you enter events/closures yourself.
                        Map of zones or totals by borough.
  Explore the data    - one page, a dropdown picks: demand over time / weather & holidays / events & road work
  How good is the model? - plain-language accuracy, with the technical table tucked away

Forecasts come from the FastAPI service (API_URL, default http://localhost:8000);
the Explore and model pages read the small tables in data/marts.
"""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import CFG  # noqa: E402

# ---- colours: fixed per entity, validated for colour-blind separation
SERVICE_COLORS = {"yellow": "#f2a600", "green": "#008a17", "fhvhv": "#6a4ce2"}
SERVICE_LABELS = {"yellow": "Yellow taxi", "green": "Green taxi", "fhvhv": "Uber / Lyft"}
OURS, OURS_LITE, RULE, RULE_LITE = "#257de0", "#f47230", "#8a8a8a", "#c4c4c4"
UP, DOWN, ACTUAL = "#257de0", "#ec4647", "#9c9c9c"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
LAYOUT = dict(font=dict(size=14, color="#191919"), plot_bgcolor="white", paper_bgcolor="white",
              margin=dict(l=10, r=30, t=50, b=10), hoverlabel=dict(bgcolor="white"),
              xaxis=dict(gridcolor="#efefef", linecolor="#cccccc", zerolinecolor="#999999"),
              yaxis=dict(gridcolor="#efefef", linecolor="#cccccc", zerolinecolor="#999999"))
MODE_ICON = {"historical": "🕘", "live": "📡", "manual": "✍️"}

st.set_page_config(page_title="NYC Taxi Demand", layout="wide")


# ================================================================================== helpers
def style(fig, title=None, height=380):
    fig.update_layout(**LAYOUT, height=height, title=dict(text=title, font=dict(size=16)) if title else None)
    fig.update_traces(selector=dict(type="scatter"), line=dict(width=2))
    return fig


def hbar(labels, values, title, colors=None, text=None, height=None, xtitle=None, pct=False):
    """Plain horizontal bar chart with the value written at the end of each bar."""
    colors = colors or [UP if v >= 0 else DOWN for v in values]
    text = text or [f"{v:+.0f}%" if pct else f"{v:,.0f}" for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors, text=text,
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    fig.update_layout(bargap=0.35, showlegend=False)
    # leave room for the value labels on both sides so they never touch the axis labels or get cut off
    lo, hi = min(min(values), 0), max(max(values), 0)
    span = (hi - lo) or 1
    longest = max(len(t) for t in text)
    pad = span * (0.12 + 0.025 * longest)
    fig.update_xaxes(title=xtitle, ticksuffix="%" if pct else "", showgrid=True,
                     range=[lo - (pad if lo < 0 else 0), hi + (pad if hi > 0 else span * 0.05)])
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, height or 110 + 46 * len(labels))


@st.cache_data(ttl=600)
def read_mart(name: str):
    p = CFG.marts / name
    if not p.exists():
        return None
    if p.suffix == ".json":
        return json.loads(p.read_text())
    return pd.read_parquet(p) if p.suffix == ".parquet" or p.is_dir() else pd.read_csv(p)


@st.cache_data(ttl=3600)
def zones_geojson():
    return json.loads((CFG.ref / "zones.geojson").read_text())


def api_url() -> str:
    return st.session_state.get("api_url", CFG.api_url)


@st.cache_data(ttl=600, show_spinner=False)
def _call(url: str, path: str, payload_json: str | None):
    try:
        r = (requests.post(url + path, data=payload_json, headers={"content-type": "application/json"}, timeout=180)
             if payload_json is not None else requests.get(url + path, timeout=30))
        return r.status_code, r.json()
    except requests.RequestException as e:
        return 0, {"detail": str(e)}


def api(path: str, payload: dict | None = None, allow_error: bool = False):
    code, body = _call(api_url(), path, None if payload is None else json.dumps(payload, default=str, sort_keys=True))
    if code == 200 or allow_error:
        return code, body
    if code == 0:
        st.error(f"Can't reach the forecast API at {api_url()}. Start it with `make serve`.")
    else:
        st.error(f"The API returned an error ({code}): {body.get('detail')}")
    st.stop()


def hour_label(h: int) -> str:
    return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"


def sure_word(low, high) -> str:
    return "✔ clear effect" if (low > 0 or high < 0) else "? could be chance"


# ================================================================================== sidebar
st.sidebar.title("🚕 NYC Taxi Demand")
page = st.sidebar.radio("Page", ["Forecast", "Explore the data", "How good is the model?"])
st.sidebar.text_input("API address", CFG.api_url, key="api_url")
if CFG.is_synthetic():
    st.warning("⚠️ Running on **synthetic test data**. The numbers only show that the system works - "
               "they are not findings about New York.")


# ================================================================================== forecast
def set_when(delta: timedelta, now: datetime):
    t = now + delta
    st.session_state["f_date"], st.session_state["f_hour"] = t.date(), t.hour


def weather_block(mode: str, base: dict, typical: dict | None):
    """Returns (weather_source, typed_values) for the request."""
    options = {"historical": ["Recorded weather", "Enter my own (what if?)"],
               "live": ["Live weather forecast", "Typical weather for this month", "Enter my own"],
               "manual": ["Typical weather for this month", "Enter my own"]}[mode]
    choice = st.radio("Weather", options, horizontal=True, key=f"wx_{mode}")
    if choice.startswith("Enter my own"):
        c1, c2, c3, c4 = st.columns(4)
        vals = {"temperature": c1.number_input("Temperature (°C)", -25.0, 45.0, float(base.get("temperature", 15.0)), 1.0),
                "precipitation": c2.number_input("Rain (mm per hour)", 0.0, 50.0, float(base.get("precipitation", 0.0)), 0.5,
                                                 help="0 = dry, 1 = light rain, 4+ = heavy rain"),
                "snowfall": c3.number_input("Snow (cm per hour)", 0.0, 10.0, float(base.get("snowfall", 0.0)), 0.5),
                "wind_speed": c4.number_input("Wind (km/h)", 0.0, 120.0, float(base.get("wind_speed", 15.0)), 5.0)}
        return "manual", vals
    w = typical if choice.startswith("Typical") and typical else base
    if choice.startswith("Typical") and mode == "live":
        w = None   # fetched by the API when it runs the forecast
        st.caption("The API will use the average weather for this month and hour over the last 5 years.")
    if w:
        sky = "❄ snow" if w["snowfall"] > 0 else "🌧 rain" if w["precipitation"] >= 0.1 else "☁ dry"
        st.markdown(f"#### {sky} · 🌡 {w['temperature']:.0f} °C · rain {w['precipitation']:.1f} mm/h · "
                    f"snow {w['snowfall']:.1f} cm/h · 💨 wind {w['wind_speed']:.0f} km/h")
        if "share_rainy_hours" in w:
            st.caption(f"In past years it rained in {100 * w['share_rainy_hours']:.0f}% of these hours and snowed "
                       f"in {100 * w['share_snowy_hours']:.0f}% - the typical hour is shown.")
    return ("typical" if choice.startswith("Typical") else "auto"), {}


def disruption_block(mode: str, boroughs: list[dict], key: str):
    """Editable table of events and road work per borough. Returns (payload, complete?)."""
    cols = {"major_events": "Major events", "other_events": "Other events", "road_closures_per_zone": "Road closures per zone"}
    base = pd.DataFrame(boroughs).set_index("borough")[list(cols)].astype(float)
    shown = base.rename(columns=cols).rename_axis("Borough")
    help_txt = ("**Major events** = parades, festivals, races happening that hour. **Other events** = street fairs, "
                "block parties etc. **Road closures per zone** = average number of road-work closures in each taxi "
                "zone of the borough that day (0 = none, 1 = one per zone).")
    if mode == "manual":
        st.markdown("**Events and road closures - required.** No live data exists this far ahead, so fill in every cell "
                    "(type 0 for none).")
    else:
        st.markdown("**Events and road closures** - filled in from " +
                    ("the recorded data" if mode == "historical" else "live NYC Open Data") + ". Change any cell to try a what-if.")
    st.caption(help_txt)
    edited = st.data_editor(
        shown, key=key, num_rows="fixed", width="stretch",
        column_config={"Major events": st.column_config.NumberColumn(min_value=0, step=1, format="%d"),
                       "Other events": st.column_config.NumberColumn(min_value=0, step=1, format="%d"),
                       "Road closures per zone": st.column_config.NumberColumn(min_value=0.0, step=0.1, format="%.1f")})
    edited = edited.rename(columns={v: k for k, v in cols.items()})
    complete = not edited.isna().any().any()
    payload = {}
    for b, row in edited.iterrows():
        changes = {}
        for c in cols:
            v = row[c]
            if pd.isna(v):
                continue
            if mode == "manual" or pd.isna(base.at[b, c]) or abs(float(v) - float(base.at[b, c])) > 1e-9:
                changes[c] = float(v) if c == "road_closures_per_zone" else int(v)
        if changes:
            payload[b] = changes
    return payload, complete


def zone_map(df: pd.DataFrame, zone_ids: set | None = None, height: int = 520):
    geo = zones_geojson()
    pred = df.set_index("zone_id")
    vmax = max(pred["predicted_pickups"].quantile(0.98), 1)
    rgb = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in SEQ]
    feats, lats, lons = [], [], []
    for f in geo["features"]:
        zid = f["properties"]["LocationID"]
        if zone_ids is not None and zid not in zone_ids:
            continue
        f = json.loads(json.dumps(f))
        v = float(pred["predicted_pickups"].get(zid, 0.0))
        f["properties"]["pred"] = f"{v:,.0f}" if zid in pred.index else "not modelled"
        f["properties"]["actual"] = (f"{int(pred['actual_pickups'].get(zid, 0)):,}"
                                     if "actual_pickups" in pred and zid in pred.index else "-")
        f["properties"]["fill"] = ([*rgb[min(int(v / vmax * (len(rgb) - 1)), len(rgb) - 1)], 210]
                                   if zid in pred.index else [225, 225, 225, 120])
        feats.append(f)
    zs = pd.DataFrame(api("/zones")[1])
    zs = zs[zs["zone_id"].isin([f["properties"]["LocationID"] for f in feats])]
    layer = pdk.Layer("GeoJsonLayer", {"type": "FeatureCollection", "features": feats}, pickable=True, stroked=True,
                      filled=True, get_fill_color="properties.fill", get_line_color=[255, 255, 255],
                      line_width_min_pixels=1)
    view = pdk.ViewState(latitude=zs["centroid_lat"].mean(), longitude=zs["centroid_lon"].mean(),
                         zoom=10 if zone_ids is None else 11)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style=None,
                             tooltip={"text": "{zone} ({borough})\nPredicted: {pred}\nActual: {actual}"}),
                    height=height)
    st.caption(f"Darker blue = more pickups (darkest ≈ {vmax:,.0f}+ per hour). Grey = zone not modelled for this service.")


def page_forecast():
    st.header("Forecast taxi pickups")
    code, health = api("/health")
    services = [s for s in SERVICE_LABELS if s in health["services"]]
    data_end = pd.Timestamp(health["data_until"])
    now = pd.Timestamp(health["now_nyc"]).to_pydatetime()
    st.session_state.setdefault("f_date", (data_end - pd.Timedelta(days=14)).date())
    st.session_state.setdefault("f_hour", 18)

    c1, c2, c3 = st.columns([1.2, 1, 1])
    service = c1.selectbox("Service", services, format_func=lambda s: SERVICE_LABELS.get(s, s))
    day = c2.date_input("Date", key="f_date")
    hour = c3.selectbox("Hour", list(range(24)), key="f_hour", format_func=hour_label)
    b1, b2, b3, b4, _ = st.columns([1, 1, 1, 1.3, 2])
    b1.button("In 1 hour", on_click=set_when, args=(timedelta(hours=1), now))
    b2.button("Tomorrow", on_click=set_when, args=(timedelta(days=1), now))
    b3.button("In 1 month", on_click=set_when, args=(timedelta(days=30), now))
    b4.button("Last day of data", on_click=lambda: st.session_state.update(f_date=data_end.date()))
    missing = [s for s in SERVICE_LABELS if s not in services]
    if missing:
        st.caption("Not in this data run: " + ", ".join(SERVICE_LABELS[s] for s in missing) +
                   " - add it to SERVICES in the config file and re-run the pipeline.")

    when = datetime.combine(day, datetime.min.time()) + timedelta(hours=hour)
    _, inp = api("/inputs", {"datetime": when.isoformat(), "service": service})
    mode = inp["mode"]
    st.info(f"{MODE_ICON[mode]} **{when:%A %d %B %Y}, {hour_label(hour)}** - {inp['mode_label']}")
    for w in inp["warnings"]:
        st.warning(w)

    with st.container(border=True):
        wx_source, wx_vals = weather_block(mode, inp["weather"], inp["typical_weather"])
        st.divider()
        boroughs, complete = disruption_block(mode, inp["boroughs"], key=f"ed_{service}_{day}_{hour}_{mode}")
    if mode == "manual" and not complete:
        st.error("Fill in every borough's events and road closures above to see the forecast.")
        return

    payload = {"datetime": when.isoformat(), "service": service, "weather_source": wx_source, **wx_vals,
               "boroughs": boroughs}
    code, res = api("/forecast/zones", payload, allow_error=True)
    if code != 200:
        st.error(res.get("detail"))
        return
    df = pd.DataFrame(res["zones"])

    st.subheader("Forecast")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted pickups (all zones)", f"{res['total_predicted']:,.0f}")
    if res["total_actual"] is not None:
        diff = res["total_predicted"] - res["total_actual"]
        m2.metric("What actually happened", f"{res['total_actual']:,}")
        m3.metric("Forecast was off by", f"{abs(diff):,.0f} ({100 * abs(diff) / max(res['total_actual'], 1):.0f}%)")
    else:
        m2.metric("Busiest borough", res["by_borough"][0]["borough"] if res["by_borough"] else "-")
        m3.metric("Weather used", "Rain" if res["weather"]["is_raining"] else "Snow" if res["weather"]["is_snowing"] else "Dry")
    src = res["sources"]
    st.caption(f"Weather: {src['weather']} · Events: {src['events']} · Road work: {src['closures']}")

    view = st.radio("View", ["Map of all zones", "By borough"], horizontal=True)
    if view == "Map of all zones":
        zone_map(df)
    else:
        bb = pd.DataFrame(res["by_borough"])
        fig = go.Figure(go.Bar(y=bb["borough"], x=bb["predicted_pickups"], orientation="h", name="Predicted",
                               marker_color=OURS, text=[f"{v:,.0f}" for v in bb["predicted_pickups"]],
                               textposition="outside", cliponaxis=False))
        if "actual_pickups" in bb:
            fig.add_trace(go.Bar(y=bb["borough"], x=bb["actual_pickups"], orientation="h", name="Actual",
                                 marker_color=ACTUAL, text=[f"{v:,.0f}" for v in bb["actual_pickups"]],
                                 textposition="outside", cliponaxis=False))
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, legend=dict(orientation="h", y=-0.15))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, "Predicted pickups by borough", 140 + 60 * len(bb)), width="stretch")

        borough = st.selectbox("Look inside a borough", bb["borough"].tolist())
        inside = df[df["borough"] == borough].sort_values("predicted_pickups", ascending=False)
        c1, c2 = st.columns([1, 1.2])
        with c1:
            top = inside.head(12)
            st.plotly_chart(hbar(top["zone_name"].tolist(), top["predicted_pickups"].round(0).tolist(),
                                 f"Busiest zones in {borough}", colors=[OURS] * len(top)), width="stretch")
        with c2:
            zone_map(inside, set(inside["zone_id"]), height=460)
        binp = next((b for b in res["borough_inputs"] if b["borough"] == borough), None)
        if binp:
            st.caption(f"{borough}: {binp['major_events']} major and {binp['other_events']} other events this hour, "
                       f"{binp['road_closures_per_zone']} road closures per zone today.")
    with st.expander("All zones as a table"):
        st.dataframe(df.sort_values("predicted_pickups", ascending=False), width="stretch", hide_index=True)


# ================================================================================== explore
def page_explore():
    st.header("Explore the data")
    topic = st.selectbox("What do you want to see?", ["Demand over time", "Weather & holidays", "Events & road closures"])
    daily = read_mart("daily_demand.parquet")
    if daily is None:
        st.info("Run `make analyze` first.")
        return
    available = [s for s in SERVICE_LABELS if s in set(daily["service"].astype(str))]
    if topic == "Demand over time":
        explore_demand(daily, available)
        return
    svc = st.selectbox("Service", available, format_func=SERVICE_LABELS.get)
    (explore_weather if topic == "Weather & holidays" else explore_disruptions)(svc)


def explore_demand(daily, available):
    services = st.multiselect("Services", available, default=available, format_func=SERVICE_LABELS.get)
    d = daily[daily["service"].isin(services)].groupby(["date", "service"], as_index=False)["pickups"].sum()
    d["week"] = pd.to_datetime(d["date"]).dt.to_period("W").dt.start_time
    w = d.groupby(["week", "service"], as_index=False).agg(pickups=("pickups", "sum"), days=("date", "nunique"))
    w = w[w["days"] == 7]
    w["Service"] = w["service"].map(SERVICE_LABELS)
    fig = px.line(w, x="week", y="pickups", color="Service", markers=True,
                  color_discrete_map={SERVICE_LABELS[k]: v for k, v in SERVICE_COLORS.items()})
    fig.update_layout(legend=dict(orientation="h", y=-0.2), xaxis_title=None, yaxis_title="pickups per week")
    st.plotly_chart(style(fig, "How many trips each week"), width="stretch")

    svc = st.selectbox("Busiest times for", services or available, format_func=SERVICE_LABELS.get)
    prof = read_mart("hourly_profile.parquet")
    p = prof[prof["service"] == svc].pivot(index="day_of_week", columns="hour", values="avg_pickups")
    p.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][: len(p)]
    fig = go.Figure(go.Heatmap(z=p.values, x=[hour_label(h) for h in p.columns], y=p.index, colorscale=SEQ,
                               xgap=2, ygap=2, colorbar=dict(title="trips/hour"),
                               hovertemplate="%{y} %{x}: %{z:,.0f} trips per hour<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style(fig, f"When is it busiest? ({SERVICE_LABELS[svc]}, darker = busier)", 330), width="stretch")

    zs = read_mart("zone_summary.parquet")
    top = zs[zs["service"] == svc].sort_values("avg_hourly_pickups", ascending=False).head(10)
    st.plotly_chart(hbar((top["zone_name"] + " (" + top["borough"] + ")").tolist(),
                         top["avg_hourly_pickups"].round(1).tolist(), "Busiest zones (average trips per hour)",
                         colors=[SERVICE_COLORS[svc]] * len(top), text=[f"{v:,.1f}" for v in top["avg_hourly_pickups"]]),
                    width="stretch")


def explore_weather(svc):
    st.caption("Every bar compares pickups with what is normal for the same place, weekday and hour "
               "(the average of the previous 4 weeks).")
    w = read_mart("weather_effect.csv")
    rush = st.radio("Time of day", ["Rush hours (7-9 AM, 4-7 PM weekdays)", "Other hours"], horizontal=True)
    d = w[(w["service"] == svc) & (w["rush_hour"] == int(rush.startswith("Rush"))) & (w["condition"] != "dry & mild")]
    names = {"rain": "🌧 Rain", "snow": "❄ Snow", "extreme temperature": "🌡 Very hot or very cold"}
    d = d.assign(label=d["condition"].map(names).fillna(d["condition"]),
                 sure=[sure_word(p - c, p + c) for p, c in zip(d["pct_vs_dry"], d["pct_ci"].fillna(1e9))])
    st.plotly_chart(hbar(d["label"].tolist(), d["pct_vs_dry"].tolist(), "Pickups compared with a dry, mild hour",
                         text=[f"{p:+.0f}%  {s}" for p, s in zip(d["pct_vs_dry"], d["sure"])], pct=True),
                    width="stretch")
    for r in d.itertuples():
        st.markdown(f"- **{r.label}:** {abs(r.pct_vs_dry):.0f}% {'more' if r.pct_vs_dry >= 0 else 'fewer'} pickups "
                    f"than usual ({r.hours:,} hours seen, {r.sure})")

    h = read_mart("holiday_effect.csv")
    h = h[(h["service"] == svc) & (h["holiday_name"] != "normal day")].sort_values("pct_vs_expected")
    st.plotly_chart(hbar(h["holiday_name"].tolist(), h["pct_vs_expected"].tolist(), "Holidays: pickups compared with a normal day",
                         pct=True), width="stretch")
    st.caption("Each holiday happens once a year, so with a few months of data these are single days - treat them as hints.")


def explore_disruptions(svc):
    ce = read_mart("closure_effect.csv")
    summary = read_mart("disruption_summary.json")
    if ce is None or ce.empty:
        st.info("Run `make analyze` first.")
        return
    c = ce[ce["service"] == svc].set_index("term")
    own, nb = c.loc["own_closures"], c.loc["neighbor_closures"]
    verdict = summary["closure_verdict"].get(svc, "no clear effect")
    st.subheader("When road work closes a street, where do riders go?")
    k1, k2 = st.columns(2)
    k1.metric("🚧 Each closure in a zone", f"{own['pct_coef']:+.0f}% pickups in that zone",
              help=sure_word(own["pct_ci_low"], own["pct_ci_high"]))
    k2.metric("↔ Each closure in a neighbouring zone", f"{nb['pct_coef']:+.0f}% pickups next door",
              help=sure_word(nb["pct_ci_low"], nb["pct_ci_high"]))
    plain = {"displaced to neighbouring zones": "riders **walk to a nearby zone** and get a ride there - demand moves, it isn't lost.",
             "lost (not picked up nearby)": "those trips **disappear** - riders don't pick up in nearby zones instead.",
             "no clear effect": "there is **no clear effect** in this data."}
    st.success(f"**Answer for {SERVICE_LABELS[svc]}:** {plain.get(verdict, verdict)}")
    st.caption(f"Zone closures: {sure_word(own['pct_ci_low'], own['pct_ci_high'])}. "
               f"Neighbouring closures: {sure_word(nb['pct_ci_low'], nb['pct_ci_high'])}. "
               "Effects are measured after removing each zone's normal level and city-wide daily ups and downs.")
    if summary.get("closure_data_end"):
        st.caption(f"⚠ NYC stopped publishing road-work locations in mid-2025, so this analysis uses dates up to "
                   f"{summary['closure_data_end']} only.")

    b = read_mart("closure_buckets.csv")
    b = b[b["service"] == svc]
    c1, c2 = st.columns(2)
    for col, kind, title, unit in ((c1, "own", "Closures in the zone that day", "closure"),
                                   (c2, "nb", "Closures in neighbouring zones that day", "closure")):
        g = b[b["kind"] == kind]
        labels = [f"{x} {unit}{'' if x == '1' else 's'} ({n:,} days)" for x, n in zip(g["bucket"].astype(str), g["count"])]
        col.plotly_chart(hbar(labels, g["pct_vs_expected"].tolist(), title, pct=True), width="stretch")
    st.caption("Bars = pickups compared with normal for that zone. Each zone-day is counted once.")

    ev = read_mart("event_effect.csv")
    if ev is not None and not ev.empty:
        g = ev[ev["service"] == svc]
        names = {"major_events": "🎉 Each major event (parade, festival, race)",
                 "other_events": "🎪 Each other street event",
                 "full_street_closures": "⛔ Each event that fully closes a street"}
        st.plotly_chart(hbar(g["term"].map(names).tolist(), g["pct_coef"].tolist(),
                             "Events: change in the borough's pickups while the event is on",
                             text=[f"{p:+.0f}%  {sure_word(lo, hi)}" for p, lo, hi in
                                   zip(g["pct_coef"], g["pct_ci_low"], g["pct_ci_high"])], pct=True), width="stretch")


# ================================================================================== model
FRIENDLY = {"gbt_full": "Our model", "gbt_no_external": "Our model without weather, events & road work",
            "gbt_no_events_closures": "Our model without events & road work",
            "baseline_last_week": "Simple rule: same as last week",
            "baseline_7d_same_hour": "Simple rule: average of the last 7 days",
            "baseline_4w_same_weekday_hour": "Simple rule: average of the last 4 weeks"}
GROUPS = {"history": "Recent demand in that zone", "time": "Time of day & day of week",
          "calendar": "Holidays", "location": "Which zone / borough / service", "weather": "Weather",
          "events": "Events", "closures": "Road work"}


def accuracy(wape: float) -> float:
    return max(0.0, 100 * (1 - wape))


def page_model():
    st.header("How good is the model?")
    m = read_mart("metrics.json")
    if m is None:
        st.info("Run `make train` first.")
        return
    t = {k: v["test"] for k, v in m["models"].items()}
    ours, rule = t["gbt_full"], t["baseline_last_week"]
    st.caption("We trained on older data and tested on the most recent weeks, which the model had never seen - "
               "like checking a weather forecast against what really happened.")
    k1, k2, k3 = st.columns(3)
    k1.metric("Accuracy", f"{accuracy(ours['wape']):.0f}%",
              help="100% minus the total forecasting error as a share of all pickups (100% - WAPE).")
    k2.metric("Fewer mistakes than 'same as last week'", f"{100 * (rule['wape'] - ours['wape']) / rule['wape']:.0f}%")
    k3.metric("Typical miss, per zone and hour", f"± {ours['mae']:.1f} pickups")

    order = [k for k in FRIENDLY if k in t]
    order = sorted(order, key=lambda k: -accuracy(t[k]["wape"]))
    col = {"gbt_full": OURS, "gbt_no_external": OURS_LITE, "gbt_no_events_closures": OURS_LITE}
    st.plotly_chart(hbar([FRIENDLY[k] for k in order], [accuracy(t[k]["wape"]) for k in order],
                         "Accuracy of each method (higher is better)",
                         colors=[col.get(k, RULE) for k in order], text=[f"{accuracy(t[k]['wape']):.0f}%" for k in order]),
                    width="stretch")

    fi = read_mart("feature_importance_full.csv")
    g = fi.groupby("group")["importance"].sum().sort_values(ascending=False)
    st.plotly_chart(hbar([GROUPS.get(k, k) for k in g.index], (100 * g / g.sum()).round(1).tolist(),
                         "What the model pays attention to", colors=[OURS] * len(g),
                         text=[f"{v:.0f}%" for v in 100 * g / g.sum()]), width="stretch")

    err = read_mart("error_by_condition.csv")
    names = {"is_raining": "🌧 Rainy hours", "is_snowing": "❄ Snowy hours", "extreme_temperature": "🌡 Very hot/cold hours",
             "is_holiday": "🎌 Holidays", "event_active": "🎉 Hours with events", "road_closed": "🚧 Zones with road work"}
    e = err[(err["value"] == 1) & err["model"].isin(["prediction", "baseline_last_week"])].copy()
    e["acc"] = e["wape"].map(accuracy)
    e["Method"] = e["model"].map({"prediction": "Our model", "baseline_last_week": "Simple rule: same as last week"})
    e["Situation"] = e["condition"].map(names)
    e = e.sort_values("Method", key=lambda m: m != "Our model")
    fig = px.bar(e, y="Situation", x="acc", color="Method", orientation="h", barmode="group",
                 text=e["acc"].map(lambda v: f"{v:.0f}%"),
                 color_discrete_map={"Our model": OURS, "Simple rule: same as last week": RULE})
    fig.update_traces(textposition="outside", cliponaxis=False, marker_line_color="white", marker_line_width=2)
    fig.update_layout(legend=dict(orientation="h", y=-0.15, title=None), xaxis_title="accuracy %", yaxis_title=None,
                      bargap=0.3, xaxis_range=[0, 112])
    st.plotly_chart(style(fig, "Is it still accurate during unusual hours?", 150 + 70 * e["Situation"].nunique()),
                    width="stretch")

    preds = read_mart("test_predictions")
    if preds is not None:
        c1, c2 = st.columns(2)
        svc = c1.selectbox("Service", [s for s in SERVICE_LABELS if s in set(preds["service"].astype(str))],
                           format_func=SERVICE_LABELS.get)
        p = preds[preds["service"].astype(str) == svc]
        busiest = p.groupby("zone_name")["pickup_count"].sum().sort_values(ascending=False).index.tolist()
        zone = c2.selectbox("Zone", busiest)
        z = p[p["zone_name"] == zone].sort_values("hour_ts").head(24 * 7)
        fig = go.Figure([go.Scatter(x=z["hour_ts"], y=z["pickup_count"], name="What happened", line=dict(color="#191919")),
                         go.Scatter(x=z["hour_ts"], y=z["prediction"], name="Our forecast", line=dict(color=OURS))])
        fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.2), yaxis_title="pickups per hour")
        st.plotly_chart(style(fig, f"Forecast vs reality - first test week, {zone}"), width="stretch")

    with st.expander("Technical details (for the report)"):
        rows = [{"Model": FRIENDLY.get(k, k), **{f"{p} {mk.upper()}": v[p][mk] for p in ("val", "test")
                                                 for mk in ("wape", "mae", "rmse", "r2")}} for k, v in m["models"].items()]
        tbl = pd.DataFrame(rows).sort_values("test WAPE")
        st.dataframe(tbl.style.format({c: "{:.3f}" for c in tbl.columns if c != "Model"}), width="stretch", hide_index=True)
        st.markdown(
            f"- Split by date: train ≤ {m['split']['train_end']}, validation ≤ {m['split']['val_end']}, test after that. "
            f"Forecast horizon {m['horizon_hours']} h (only data at least {m['horizon_hours']} h old is used).\n"
            "- **WAPE** = total absolute error ÷ total pickups (accuracy above = 1 − WAPE).\n"
            "- **MAE** = average absolute error per zone-hour, in pickups. **RMSE** = like MAE but big misses count more.\n"
            "- **R²** = share of the hour-to-hour variation the model explains (1 = perfect).")
        st.dataframe(read_mart("feature_importance_full.csv").head(20), width="stretch", hide_index=True)


{"Forecast": page_forecast, "Explore the data": page_explore, "How good is the model?": page_model}[page]()
