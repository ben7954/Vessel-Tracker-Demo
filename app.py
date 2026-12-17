import base64
import io
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from scipy.interpolate import griddata

try:
    from shapely.geometry import LineString, Point, shape
    from shapely.ops import unary_union
    from shapely.prepared import prep

    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False

st.set_page_config(page_title="Maritime Tracking & Dead Reckoning Dashboard", layout="wide")

st.title("🚢 European Corridor Vessel Tracker & Predictive Dashboard")
st.markdown(
    "Tracking container vessels with scaled rectangular ship hulls, historical track paths, "
    "land-aware dead-reckoning projection vectors, marine weather pattern visuals, and bad-weather impact alerts."
)

CSV_FILE = "vessel_historyv1.csv"
STATIC_CSV_FILE = "vessel_metadata.csv"
LAND_GEOJSON_FILE = "land_boundaries.geojson"
WEATHERAPI_KEY_FILE = "weatherapi_key.txt"  # Update if your gitignored file has another name
NATURAL_EARTH_LAND_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
)
WEATHERAPI_MARINE_URL = "https://api.weatherapi.com/v1/marine.json"

# Corridor bounding box [west, south, east, north] for weather pattern rendering
CORRIDOR_BOUNDS = [-6.0, 48.5, 6.0, 56.0]

# Rough-weather cargo thresholds
HIGH_WAVE_M = 3.0
HIGH_WIND_KT = 28.0
MOD_WAVE_M = 1.8
MOD_WIND_KT = 18.0


def _load_weatherapi_key() -> str:
    """Loads WeatherAPI key from env var or gitignored key file (handles 'weather API Key=...' or raw key)."""
    env_key = (os.getenv("WEATHERAPI_KEY") or "").strip()
    if env_key:
        return env_key

    candidate_files = [
        WEATHERAPI_KEY_FILE,
        "weather_api_key.txt",
        "api_key.txt",
        ".env",
    ]
    seen = set()

    for path in candidate_files:
        if not path or path in seen:
            continue
        seen.add(path)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" in line:
                        key_name, val = line.split("=", 1)
                        normalized_name = key_name.strip().lower().replace("_", " ")
                        if normalized_name in {"weather api key", "weatherapi key", "api key"}:
                            cleaned = val.strip().strip('"').strip("'")
                            if cleaned:
                                return cleaned
                    else:
                        cleaned = line.strip('"').strip("'")
                        if cleaned:
                            return cleaned
        except OSError:
            pass

    return ""


@st.cache_resource
def load_land_geometry():
    """Loads land polygons from a local GeoJSON file or Natural Earth fallback."""
    if not SHAPELY_AVAILABLE:
        return None, None, "Shapely not installed (land clamping disabled)"

    geojson_data = None
    source_label = None

    if os.path.exists(LAND_GEOJSON_FILE):
        try:
            with open(LAND_GEOJSON_FILE, "r", encoding="utf-8") as f:
                geojson_data = json.load(f)
            source_label = LAND_GEOJSON_FILE
        except Exception as exc:
            return None, None, f"Error reading {LAND_GEOJSON_FILE}: {exc}"
    else:
        try:
            resp = requests.get(NATURAL_EARTH_LAND_URL, timeout=10)
            resp.raise_for_status()
            geojson_data = resp.json()
            source_label = "Natural Earth 110m Land"
        except Exception as exc:
            return None, None, f"Could not load land GeoJSON: {exc}"

    try:
        geoms = []
        for feat in geojson_data.get("features", []):
            geom_dict = feat.get("geometry")
            if geom_dict:
                geom = shape(geom_dict)
                if not geom.is_valid:
                    geom = geom.buffer(0)
                if not geom.is_empty:
                    geoms.append(geom)

        if not geoms:
            return None, None, "No valid land polygons found in GeoJSON"

        merged_land = unary_union(geoms)
        prepared_land = prep(merged_land)

        render_rows = []
        for feat in geojson_data.get("features", []):
            geom_dict = feat.get("geometry")
            if not geom_dict:
                continue
            g_type = geom_dict.get("type")
            coords = geom_dict.get("coordinates")
            if g_type == "Polygon" and coords:
                render_rows.append({"polygon": coords[0]})
            elif g_type == "MultiPolygon" and coords:
                for poly_coords in coords:
                    if poly_coords:
                        render_rows.append({"polygon": poly_coords[0]})

        return prepared_land, pd.DataFrame(render_rows), f"Loaded ({source_label})"
    except Exception as exc:
        return None, None, f"Failed to parse land geometry: {exc}"


def project_with_land_boundary(start_lon, start_lat, sog_knots, cog_deg, hours_elapsed, prepared_land, step_hours=0.25):
    """Steps dead reckoning forward in small increments and stops at the last sea point before land."""
    curr_lon = float(start_lon)
    curr_lat = float(start_lat)
    land_blocked = False
    actual_hours = 0.0

    if hours_elapsed <= 0.0 or sog_knots <= 0.0 or pd.isna(cog_deg):
        return curr_lon, curr_lat, False, 0.0

    angle_rad = np.radians(float(cog_deg))
    sin_a = np.sin(angle_rad)
    cos_a = np.cos(angle_rad)

    remaining = float(hours_elapsed)
    while remaining > 1e-9:
        dt = min(step_hours, remaining)
        dist_deg = (float(sog_knots) * dt) / 60.0

        cand_lat = curr_lat + dist_deg * cos_a
        cos_lat = np.cos(np.radians(cand_lat))
        cand_lon = curr_lon + ((dist_deg * sin_a) / cos_lat if abs(cos_lat) > 1e-6 else 0.0)

        if prepared_land is not None:
            cand_pt = Point(cand_lon, cand_lat)
            seg = LineString([(curr_lon, curr_lat), (cand_lon, cand_lat)])
            if prepared_land.contains(cand_pt) or prepared_land.intersects(seg):
                land_blocked = True
                break

        curr_lon, curr_lat = cand_lon, cand_lat
        actual_hours += dt
        remaining -= dt

    return curr_lon, curr_lat, land_blocked, actual_hours


def _extract_marine_slot(payload: dict) -> dict:
    """Pulls current/nearest hour marine fields from WeatherAPI marine.json payload."""
    forecast_days = (payload.get("forecast") or {}).get("forecastday") or []
    hours = (forecast_days[0].get("hour") or []) if forecast_days else []

    now_hour = datetime.now().hour
    slot = {}
    if hours:
        slot = min(
            hours,
            key=lambda h: abs(int(str(h.get("time", "00:00")).split(" ")[-1].split(":")[0]) - now_hour),
        )

    cur = payload.get("current") or {}

    def pick_num(*keys):
        for source in (slot, cur, payload):
            for k in keys:
                val = source.get(k)
                if val is not None and val != "":
                    try:
                        return float(val)
                    except (TypeError, ValueError):
                        pass
        return None

    wind_kph = pick_num("wind_kph", "wind_kph_max")
    gust_kph = pick_num("gust_kph", "gust_kph_max")
    wave_m = pick_num("sig_ht_mt", "wave_ht_mt", "swell_ht_mt")
    water_temp_c = pick_num("water_temp_c", "temp_c")

    cond_obj = slot.get("condition") or cur.get("condition") or {}
    condition_text = cond_obj.get("text") if isinstance(cond_obj, dict) else "Marine Forecast"

    return {
        "wind_kt": round(wind_kph / 1.852, 1) if wind_kph is not None else None,
        "gust_kt": round(gust_kph / 1.852, 1) if gust_kph is not None else None,
        "wave_m": round(wave_m, 2) if wave_m is not None else None,
        "water_temp_c": round(water_temp_c, 1) if water_temp_c is not None else None,
        "condition": condition_text or "Marine Forecast",
    }


@st.cache_data(ttl=1800, show_spinner=False)
def query_weatherapi_marine(q_lat: float, q_lon: float) -> dict:
    """Queries WeatherAPI.com marine.json for a rounded coordinate pair."""
    api_key = _load_weatherapi_key()
    if not api_key:
        return {
            "wind_kt": None,
            "gust_kt": None,
            "wave_m": None,
            "water_temp_c": None,
            "condition": f"Missing WeatherAPI key in {WEATHERAPI_KEY_FILE} or WEATHERAPI_KEY",
            "ok": False,
        }

    try:
        resp = requests.get(
            WEATHERAPI_MARINE_URL,
            params={"key": api_key, "q": f"{q_lat},{q_lon}", "days": 1},
            timeout=12,
        )
        resp.raise_for_status()
        parsed = _extract_marine_slot(resp.json())
        parsed["ok"] = True
        return parsed
    except Exception as exc:
        return {
            "wind_kt": None,
            "gust_kt": None,
            "wave_m": None,
            "water_temp_c": None,
            "condition": f"Marine API error: {exc}",
            "ok": False,
        }


def rate_cargo_weather_impact(wind_kt, wave_m):
    """Classifies cargo speed/route impact from wind (knots) and wave/swell height (meters)."""
    w_val = wind_kt if wind_kt is not None else 0.0
    h_val = wave_m if wave_m is not None else 0.0

    if wind_kt is None and wave_m is None:
        return "No Marine Data", [148, 163, 184, 130], 0.0, 0.0

    severity_score = max(w_val / HIGH_WIND_KT, h_val / HIGH_WAVE_M)

    if w_val >= HIGH_WIND_KT or h_val >= HIGH_WAVE_M:
        est_loss = min(28.0, round(10.0 + (severity_score - 1.0) * 14.0, 1))
        return "High Impact", [239, 68, 68, 185], est_loss, round(severity_score, 2)
    if w_val >= MOD_WIND_KT or h_val >= MOD_WAVE_M:
        est_loss = round(4.0 + max(0.0, severity_score - 0.6) * 8.0, 1)
        return "Moderate", [245, 158, 11, 155], est_loss, round(severity_score, 2)
    return "Low / Calm", [56, 189, 248, 110], 0.0, round(severity_score, 2)


def build_weather_pattern_data_uri(points_df: pd.DataFrame, bounds=CORRIDOR_BOUNDS):
    """Renders a transparent weather-pattern PNG (contours + wind/wave intensity) for PyDeck BitmapLayer."""
    if points_df.empty or "severity" not in points_df.columns:
        return None

    valid = points_df.dropna(subset=["lon", "lat", "severity"])
    if len(valid) < 2:
        return None

    west, south, east, north = bounds
    gx, gy = np.meshgrid(np.linspace(west, east, 110), np.linspace(south, north, 110))

    grid_z = griddata(
        (valid["lon"].values, valid["lat"].values),
        valid["severity"].values,
        (gx, gy),
        method="linear",
    )
    if np.all(np.isnan(grid_z)):
        grid_z = griddata(
            (valid["lon"].values, valid["lat"].values),
            valid["severity"].values,
            (gx, gy),
            method="nearest",
        )
    else:
        nearest_z = griddata(
            (valid["lon"].values, valid["lat"].values),
            valid["severity"].values,
            (gx, gy),
            method="nearest",
        )
        grid_z = np.where(np.isnan(grid_z), nearest_z, grid_z)

    fig, ax = plt.subplots(figsize=(7, 7), dpi=130)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")

    levels = np.linspace(0.1, max(1.3, float(np.nanmax(grid_z)) + 0.1), 14)
    ax.contourf(gx, gy, grid_z, levels=levels, cmap="plasma", alpha=0.55)
    ax.contour(gx, gy, grid_z, levels=7, colors="#FFFFFF", linewidths=0.5, alpha=0.35)

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", transparent=True, pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


@st.cache_data(ttl=10)
def load_data():
    if not os.path.exists(CSV_FILE):
        return pd.DataFrame(), pd.DataFrame()

    df = pd.read_csv(CSV_FILE)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["timestamp", "latitude", "longitude"])

    meta_df = pd.DataFrame(
        columns=["mmsi", "destination", "eta_month", "eta_day", "eta_hour", "eta_minute", "timestamp"]
    )
    if os.path.exists(STATIC_CSV_FILE):
        meta_df = pd.read_csv(STATIC_CSV_FILE)
        meta_df["timestamp"] = pd.to_datetime(meta_df["timestamp"], errors="coerce")
        meta_df = meta_df.sort_values("timestamp").drop_duplicates(subset=["mmsi"], keep="last")

    return df, meta_df


prepared_land, land_render_df, land_status_msg = load_land_geometry()
df, meta_df = load_data()

if df.empty:
    st.warning("⚠️ No vessel position data found in `vessel_historyv1.csv` yet. Make sure your `logger.py` is running.")
else:
    df["mmsi"] = df["mmsi"].astype(str).str.strip()
    df["ship_name"] = df["ship_name"].fillna("Unknown").astype(str).str.strip()

    if "speed_over_ground" in df.columns:
        df["speed_over_ground"] = pd.to_numeric(df["speed_over_ground"], errors="coerce").fillna(0.0)
    else:
        df["speed_over_ground"] = 0.0

    if "cog" in df.columns:
        df["cog"] = pd.to_numeric(df["cog"], errors="coerce")
    else:
        df["cog"] = np.nan

    if not meta_df.empty:
        meta_df["mmsi"] = meta_df["mmsi"].astype(str).str.strip()
        df = pd.merge(
            df,
            meta_df[["mmsi", "destination", "eta_month", "eta_day", "eta_hour", "eta_minute"]],
            on="mmsi",
            how="left",
        )
    else:
        df["destination"] = "Unknown"
        df["eta_month"] = 0
        df["eta_day"] = 0
        df["eta_hour"] = 24
        df["eta_minute"] = 60

    df["destination"] = (
        df["destination"]
        .astype(str)
        .str.strip()
        .replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
    )

    # --- Sidebar Controls & Custom Color Pickers ---
    st.sidebar.header("Dashboard Controls")

    search_query = st.sidebar.text_input("🔍 Search Name or MMSI", "").strip().lower()

    liner_filter = st.sidebar.multiselect(
        "🚢 Filter by Shipping Line",
        ["MAERSK", "MSC", "CMA CGM", "HAPAG-LLOYD", "ONE", "EVERGREEN", "OOCL", "COSCO", "ZIM", "YANG MING"],
        default=[],
    )

    cargo_only = st.sidebar.checkbox("📦 Show Container / Cargo Vessels Only", value=False)

    st.sidebar.markdown("---")
    st.sidebar.subheader("🛤️ Track, Land & Weather Overlays")
    show_history_tracks = st.sidebar.checkbox("Show Historical Track Lines", value=True)
    show_dr_vectors = st.sidebar.checkbox("Show Dead-Reckoning Vectors", value=True)
    show_land_polygons = st.sidebar.checkbox(
        "Show Land Boundaries (GeoJSON)",
        value=land_render_df is not None and not land_render_df.empty,
        disabled=land_render_df is None or land_render_df.empty,
    )
    show_weather_overlay = st.sidebar.toggle("🌦️ Overlay Marine Weather Pattern", value=False)
    weather_opacity = st.sidebar.slider("Weather Pattern Opacity", min_value=0.2, max_value=0.9, value=0.55, step=0.05)
    st.sidebar.caption(f"🗺️ Land Boundary Status: {land_status_msg}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("🎨 Map Color Customizer")
    live_color_hex = st.sidebar.color_picker("Live Signal Color", "#00C864")
    pred_color_hex = st.sidebar.color_picker("Dead Reckoning Color", "#FF8C00")
    clamped_color_hex = st.sidebar.color_picker("Land-Clamped DR Color", "#EF4444")
    track_color_hex = st.sidebar.color_picker("Historical Track Color", "#38BDF8")

    def hex_to_rgb(hex_str, alpha=220):
        hex_str = hex_str.lstrip("#")
        return [int(hex_str[i : i + 2], 16) for i in (0, 2, 4)] + [alpha]

    live_rgb = hex_to_rgb(live_color_hex, alpha=220)
    pred_rgb = hex_to_rgb(pred_color_hex, alpha=220)
    clamped_rgb = hex_to_rgb(clamped_color_hex, alpha=220)
    track_rgb = hex_to_rgb(track_color_hex, alpha=190)

    container_keywords = [
        "maersk",
        "msc",
        "cma",
        "hapag",
        "evergreen",
        "oocl",
        "cosco",
        "zim",
        "yang ming",
        "ym ",
        "sealand",
        "express",
        "container",
        "feeder",
        "cargo",
        "bulk",
        "box",
        "spirit",
        "leader",
        "bridge",
        "bay",
        "stream",
    ]

    def apply_vessel_filters(frame):
        out = frame.copy()
        names_lower = out["ship_name"].str.lower()
        mmsi_lower = out["mmsi"].str.lower()

        if search_query:
            out = out[
                names_lower.str.contains(search_query, regex=False, na=False)
                | mmsi_lower.str.contains(search_query, regex=False, na=False)
            ]
            names_lower = out["ship_name"].str.lower()

        if liner_filter:
            pattern = "|".join([liner.lower() for liner in liner_filter])
            out = out[names_lower.str.contains(pattern, regex=True, na=False)]
            names_lower = out["ship_name"].str.lower()

        if cargo_only:
            pattern = "|".join(container_keywords)
            out = out[names_lower.str.contains(pattern, regex=True, na=False)]

        return out

    filtered_df = apply_vessel_filters(df)

    # --- Dead Reckoning, Land Boundary Check & ETA Calculation ---
    now = datetime.now()
    projected_rows = []
    dr_vector_rows = []
    land_clamped_count = 0

    for mmsi, group in df.groupby("mmsi"):
        latest = group.sort_values("timestamp").iloc[-1].copy()

        raw_lat = float(latest["latitude"])
        raw_lon = float(latest["longitude"])
        proj_lat = raw_lat
        proj_lon = raw_lon

        hours_elapsed = max(0.0, (now - latest["timestamp"]).total_seconds() / 3600.0)
        is_predicted = False
        land_blocked = False
        actual_dr_hours = 0.0

        if (
            hours_elapsed > 0.1
            and pd.notnull(latest["cog"])
            and pd.notnull(latest["speed_over_ground"])
            and latest["speed_over_ground"] > 0
        ):
            proj_lon, proj_lat, land_blocked, actual_dr_hours = project_with_land_boundary(
                start_lon=raw_lon,
                start_lat=raw_lat,
                sog_knots=latest["speed_over_ground"],
                cog_deg=latest["cog"],
                hours_elapsed=hours_elapsed,
                prepared_land=prepared_land,
                step_hours=0.25,
            )

            moved_dist = np.hypot(proj_lon - raw_lon, proj_lat - raw_lat)
            if moved_dist > 1e-6 or land_blocked:
                is_predicted = True
                latest["latitude"] = proj_lat
                latest["longitude"] = proj_lon

                if land_blocked:
                    land_clamped_count += 1
                    latest.loc["tracking_status"] = f"Land-Clamped (+{actual_dr_hours:.1f}/{hours_elapsed:.1f}h)"
                    latest.loc["status_color"] = clamped_rgb
                    latest.loc["line_type"] = "Dead-Reckoning (Land-Clamped)"
                    latest.loc["detail"] = f"Stopped at coast @ {latest['speed_over_ground']:.1f} kn"
                else:
                    latest.loc["tracking_status"] = f"Predicted (+{hours_elapsed:.1f}h)"
                    latest.loc["status_color"] = pred_rgb
                    latest.loc["line_type"] = "Dead-Reckoning Projection"
                    latest.loc["detail"] = f"+{hours_elapsed:.1f}h @ {latest['speed_over_ground']:.1f} kn"

        if not is_predicted:
            latest.loc["tracking_status"] = "Live / Recent"
            latest.loc["status_color"] = live_rgb
            latest.loc["line_type"] = "Live Fix"
            latest.loc["detail"] = "No projection needed"

        # Strict ETA Validation
        eta_str = "Not Available"
        try:
            m_val = int(latest.get("eta_month", 0))
            d_val = int(latest.get("eta_day", 0))
            h_val = int(latest.get("eta_hour", 24))
            min_val = int(latest.get("eta_minute", 60))

            if 1 <= m_val <= 12 and 1 <= d_val <= 31:
                current_year = now.year
                eta_dt = datetime(
                    current_year,
                    m_val,
                    d_val,
                    h_val if h_val < 24 else 0,
                    min_val if min_val < 60 else 0,
                )
                if eta_dt < now:
                    eta_dt = datetime(
                        current_year + 1,
                        m_val,
                        d_val,
                        h_val if h_val < 24 else 0,
                        min_val if min_val < 60 else 0,
                    )

                remaining = eta_dt - now
                days = remaining.days
                hours = remaining.seconds // 3600
                if days <= 30:
                    eta_str = f"{days}d {hours}h ({eta_dt.strftime('%b %d %H:%M')})"
        except Exception:
            eta_str = "Not Available"

        latest["eta_countdown"] = eta_str
        projected_rows.append(latest)

        if is_predicted and (abs(proj_lon - raw_lon) > 1e-6 or abs(proj_lat - raw_lat) > 1e-6):
            dr_vector_rows.append(
                {
                    "mmsi": str(mmsi),
                    "ship_name": latest["ship_name"],
                    "line_type": latest["line_type"],
                    "detail": latest["detail"],
                    "path": [[raw_lon, raw_lat], [proj_lon, proj_lat]],
                    "color": clamped_rgb if land_blocked else pred_rgb,
                }
            )

    proj_df = pd.DataFrame(projected_rows)
    proj_filtered = apply_vessel_filters(proj_df)

    # --- Optional WeatherAPI marine.json Overlay & Cargo Impact Widget ---
    weather_rows = []
    impacted_cargo_rows = []
    pattern_data_uri = None

    if show_weather_overlay and not proj_filtered.empty:
        for _, vrow in proj_filtered.iterrows():
            v_lat = float(vrow["latitude"])
            v_lon = float(vrow["longitude"])
            q_lat = round(v_lat, 1)
            q_lon = round(v_lon, 1)

            wx = query_weatherapi_marine(q_lat, q_lon)
            tier, marker_color, est_loss_pct, severity_val = rate_cargo_weather_impact(
                wx["wind_kt"], wx["wave_m"]
            )

            wind_disp = f"{wx['wind_kt']} kt" if wx["wind_kt"] is not None else "N/A"
            wave_disp = f"{wx['wave_m']} m" if wx["wave_m"] is not None else "N/A"

            weather_rows.append(
                {
                    "mmsi": str(vrow["mmsi"]),
                    "ship_name": vrow["ship_name"],
                    "lat": v_lat,
                    "lon": v_lon,
                    "wind_kt": wx["wind_kt"],
                    "wave_m": wx["wave_m"],
                    "wind_disp": wind_disp,
                    "wave_disp": wave_disp,
                    "condition": wx["condition"],
                    "tier": tier,
                    "severity": severity_val,
                    "color": marker_color,
                }
            )

            if tier == "High Impact":
                impacted_cargo_rows.append(
                    {
                        "Vessel": vrow["ship_name"],
                        "MMSI": str(vrow["mmsi"]),
                        "Destination": vrow.get("destination", "Unknown"),
                        "Wind": wind_disp,
                        "Waves / Swell": wave_disp,
                        "Condition": wx["condition"],
                        "Est. Speed Loss": f"~{est_loss_pct}%",
                    }
                )

        wx_df = pd.DataFrame(weather_rows)
        pattern_data_uri = build_weather_pattern_data_uri(wx_df, CORRIDOR_BOUNDS)

        st.subheader("⚠️ Bad Weather Cargo Impact Widget")
        if impacted_cargo_rows:
            st.warning(
                f"{len(impacted_cargo_rows)} vessel(s) in high-impact marine conditions "
                f"(wind >= {HIGH_WIND_KT} kt or waves >= {HIGH_WAVE_M} m)."
            )
            st.dataframe(pd.DataFrame(impacted_cargo_rows), use_container_width=True, hide_index=True)
        else:
            st.success("No tracked vessels are currently in high-impact marine weather.")

    active_mmsis = set(proj_filtered["mmsi"].astype(str)) if not proj_filtered.empty else set()
    dr_vectors_filtered = [v for v in dr_vector_rows if v["mmsi"] in active_mmsis]

    history_track_rows = []
    if not filtered_df.empty:
        for mmsi, grp in filtered_df.sort_values("timestamp").groupby("mmsi"):
            coords = grp[["longitude", "latitude"]].drop_duplicates().values.tolist()
            if len(coords) >= 2:
                history_track_rows.append(
                    {
                        "mmsi": str(mmsi),
                        "ship_name": grp["ship_name"].iloc[-1],
                        "line_type": "Historical Track",
                        "detail": f"{len(coords)} logged fixes",
                        "path": coords,
                        "color": track_rgb,
                    }
                )

    # --- Watchlist Session State ---
    if "saved_vessels" not in st.session_state:
        st.session_state.saved_vessels = []

    st.sidebar.markdown("---")
    st.sidebar.subheader("⭐ Saved Watchlist")
    if st.session_state.saved_vessels:
        for saved_mmsi in st.session_state.saved_vessels:
            ship_match = df[df["mmsi"] == saved_mmsi]
            s_name = ship_match["ship_name"].iloc[-1] if not ship_match.empty else saved_mmsi
            st.sidebar.text(f"• {s_name}")
        if st.sidebar.button("Clear Watchlist"):
            st.session_state.saved_vessels = []
    else:
        st.sidebar.info("No vessels saved yet. Click 'Save' in the table below.")

    # --- Summary Metrics ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Unique Vessels Tracked", df["mmsi"].nunique())
    col2.metric("Filtered Vessels Shown", len(proj_filtered))
    col3.metric("Active DR Vectors", len(dr_vectors_filtered))
    col4.metric("Land-Clamped DRs", land_clamped_count)

    # --- PyDeck Interactive Map ---
    st.subheader("🗺️ Interactive Vessel Map (Weather Patterns, Land Boundaries, Hulls & DR Vectors)")

    if not proj_filtered.empty:
        mid_lat = proj_filtered["latitude"].mean()
        mid_lon = proj_filtered["longitude"].mean()

        layers = []

        if show_weather_overlay and pattern_data_uri:
            layers.append(
                pdk.Layer(
                    "BitmapLayer",
                    image=pattern_data_uri,
                    bounds=CORRIDOR_BOUNDS,
                    opacity=weather_opacity,
                    pickable=False,
                )
            )

        if show_land_polygons and land_render_df is not None and not land_render_df.empty:
            layers.append(
                pdk.Layer(
                    "PolygonLayer",
                    data=land_render_df,
                    get_polygon="polygon",
                    get_fill_color=[75, 85, 99, 110],
                    get_line_color=[148, 163, 184, 180],
                    line_width_min_pixels=1,
                    pickable=False,
                )
            )

        if show_weather_overlay and weather_rows:
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=pd.DataFrame(weather_rows),
                    get_position=["lon", "lat"],
                    get_fill_color="color",
                    get_radius=16000,
                    pickable=True,
                    auto_highlight=True,
                )
            )

        if show_history_tracks and history_track_rows:
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    data=pd.DataFrame(history_track_rows),
                    get_path="path",
                    get_color="color",
                    width_min_pixels=2,
                    width_max_pixels=5,
                    pickable=True,
                    auto_highlight=True,
                )
            )

        if show_dr_vectors and dr_vectors_filtered:
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    data=pd.DataFrame(dr_vectors_filtered),
                    get_path="path",
                    get_color="color",
                    width_min_pixels=3,
                    width_max_pixels=6,
                    pickable=True,
                    auto_highlight=True,
                )
            )

        rect_rows = []
        for _, row in proj_filtered.iterrows():
            lat = row["latitude"]
            lon = row["longitude"]

            lat_size = 0.0025
            lon_size = 0.005

            polygon = [
                [lon - lon_size / 2, lat - lat_size / 2],
                [lon + lon_size / 2, lat - lat_size / 2],
                [lon + lon_size / 2, lat + lat_size / 2],
                [lon - lon_size / 2, lat + lat_size / 2],
            ]

            r_data = row.to_dict()
            r_data["polygon"] = polygon
            rect_rows.append(r_data)

        poly_df = pd.DataFrame(rect_rows)

        layers.append(
            pdk.Layer(
                "PolygonLayer",
                data=poly_df,
                get_polygon="polygon",
                get_fill_color="status_color",
                get_line_color=[255, 255, 255],
                line_width_min_pixels=1,
                pickable=True,
                auto_highlight=True,
            )
        )

        tooltip_config = {
            "html": (
                "<b>Vessel:</b> {ship_name}<br/>"
                "<b>MMSI:</b> {mmsi}<br/>"
                "<b>Destination:</b> {destination}<br/>"
                "<b>ETA:</b> {eta_countdown}<br/>"
                "<b>Speed:</b> {speed_over_ground} knots<br/>"
                "<b>Status:</b> {tracking_status}<br/>"
                "<b>Track/Vector:</b> {line_type} ({detail})<br/>"
                "<b>Marine Weather:</b> {tier} (Wind: {wind_disp}, Waves: {wave_disp})"
            ),
            "style": {"backgroundColor": "#1E1E1E", "color": "white", "zIndex": "9999"},
        }

        view_state = pdk.ViewState(latitude=mid_lat, longitude=mid_lon, zoom=7, pitch=0)

        r = pdk.Deck(layers=layers, initial_view_state=view_state, tooltip=tooltip_config)
        map_key = (
            f"vessel_map_hist_{show_history_tracks}_dr_{show_dr_vectors}"
            f"_land_{show_land_polygons}_wx_{show_weather_overlay}_{weather_opacity}"
        )
        st.pydeck_chart(r, key=map_key, use_container_width=True)
    else:
        st.info("No vessels match your active filters on the map.")

    # --- Active Vessel Status Table ---
    st.subheader("📋 Current Vessel Status, Speed & Watchlist")
    if not proj_filtered.empty:
        for idx, row in proj_filtered.iterrows():
            cols = st.columns([3, 2, 2, 2, 2, 1])
            cols[0].write(f"**{row['ship_name']}** (MMSI: {row['mmsi']})")
            cols[1].write(f"Dest: {row['destination']}")
            cols[2].write(f"ETA: {row['eta_countdown']}")
            cols[3].write(f"Speed: {row['speed_over_ground']} kn")
            cols[4].write(f"Status: {row['tracking_status']}")

            mmsi_val = str(row["mmsi"])
            is_saved = mmsi_val in st.session_state.saved_vessels
            btn_label = "★ Saved" if is_saved else "☆ Save"
            if cols[5].button(btn_label, key=f"save_{mmsi_val}_{idx}"):
                if is_saved:
                    st.session_state.saved_vessels.remove(mmsi_val)
                else:
                    st.session_state.saved_vessels.append(mmsi_val)
                st.rerun()
    else:
        st.info("No vessel records found matching your filters.")

    # --- Raw Logged Data Expander ---
    with st.expander("🔍 View Full Raw Historical Logs"):
        st.dataframe(filtered_df.sort_values("timestamp", ascending=False))


