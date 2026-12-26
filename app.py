import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timezone
import time
import re
import io
import math
import os
import json
import subprocess

# ==============================================================================
# STREAMLIT PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Multi-Model Ensemble Weather Dashboard",
    page_icon="🌤️",
    layout="wide"
)

# ==============================================================================
# CONFIGURATION & METADATA CONFIG
# ==============================================================================
WEATHER_VARS = {
    "temperature_2m": {
        "label": "Air Temperature",
        "unit": "°F",
        "hourly_param": "temperature_2m",
        "daily_agg": "max",          # 'max' for daily highs
        "chart_title": "Daily High Temperature Spread",
        "grid": {"colorscale": "RdYlBu_r", "spread_floor": 8}
    },
    "apparent_temperature": {
        "label": "Feels Like",
        "unit": "°F",
        "hourly_param": "apparent_temperature",
        "daily_agg": "max",          # 'max' for daily highs, same as temperature_2m
        "chart_title": "Daily High Feels Like Spread",
        "grid": {"colorscale": "RdYlBu_r", "spread_floor": 8}
    },
    "dew_point_2m": {
        "label": "Dew Point",
        "unit": "°F",
        "hourly_param": "dew_point_2m",
        # No daily_agg/chart_title: hourly line chart only, no daily
        # box-and-whisker or high/low tracking for this variable.
        "grid": {"colorscale": "YlGnBu", "spread_floor": 8}
    },
    "precipitation": {
        "label": "Total Precipitation",
        "unit": "in",
        "hourly_param": "precipitation",
        "daily_agg": "sum",          # 'sum' for total daily rainfall
        "chart_title": "Daily Total Precipitation Spread",
        "verify": False,
        "grid": {"colorscale": "Greens", "zmin": 0, "zmax_floor": 0.5, "spread_floor": 0.25,
                 "cumulative": True, "decimals": 2}
    },
    # Snowfall is derived rather than requested directly ("derived": True):
    # Open-Meteo's own `snowfall` assumes a fixed 7:1 ratio, so we back out the
    # model's snow liquid equivalent and apply our own ratios. See
    # compute_snowfall().
    "snowfall_7to1": {
        "label": "Snowfall (7:1)",
        "unit": "in",
        "derived": True,
        "verify": False,
        "daily_agg": "sum",
        "chart_title": "Daily Snowfall Spread (7:1)",
        "grid": {"colorscale": "Blues", "zmin": 0, "zmax_floor": 1, "spread_floor": 1,
                 "cumulative": True, "decimals": 1}
    },
    "snowfall_10to1": {
        "label": "Snowfall (10:1)",
        "unit": "in",
        "derived": True,
        "verify": False,
        "daily_agg": "sum",
        "chart_title": "Daily Snowfall Spread (10:1)",
        "grid": {"colorscale": "Blues", "zmin": 0, "zmax_floor": 1, "spread_floor": 1,
                 "cumulative": True, "decimals": 1}
    },
    "snowfall_13to1": {
        "label": "Snowfall (13:1)",
        "unit": "in",
        "derived": True,
        "verify": False,
        "daily_agg": "sum",
        "chart_title": "Daily Snowfall Spread (13:1)",
        "grid": {"colorscale": "Blues", "zmin": 0, "zmax_floor": 1, "spread_floor": 1,
                 "cumulative": True, "decimals": 1}
    },
    "snowfall_kuchera": {
        "label": "Snowfall (Kuchera)",
        "unit": "in",
        "derived": True,
        "verify": False,
        "daily_agg": "sum",
        "chart_title": "Daily Snowfall Spread (Kuchera)",
        "grid": {"colorscale": "Blues", "zmin": 0, "zmax_floor": 1, "spread_floor": 1,
                 "cumulative": True, "decimals": 1}
    },
    "snowfall_cobb": {
        "label": "Snowfall (Cobb, approx.)",
        "unit": "in",
        "derived": True,
        "verify": False,
        "daily_agg": "sum",
        "chart_title": "Daily Snowfall Spread (Cobb, approx.)",
        "grid": {"colorscale": "Blues", "zmin": 0, "zmax_floor": 1, "spread_floor": 1,
                 "cumulative": True, "decimals": 1}
    },
    "wind_speed_10m": {
        "label": "Wind Speed",
        "unit": "mph",
        "hourly_param": "wind_speed_10m",
        "daily_agg": "max",          # 'max' for daily peak wind
        "chart_title": "Daily High Wind Speed Spread",
        "grid": {"colorscale": "YlOrRd", "zmin": 0, "spread_floor": 5}
    },
    "wind_gusts_10m": {
        "label": "Wind Gust",
        "unit": "mph",
        "hourly_param": "wind_gusts_10m",
        "daily_agg": "max",          # 'max' for daily peak gust
        "chart_title": "Daily High Wind Gust Spread",
        "grid": {"colorscale": "YlOrRd", "zmin": 0, "spread_floor": 5}
    }
}

# Color Vision Deficiency (CVD) Safe Palette (Okabe-Ito), grouped by modeling
# center: ECMWF models are cool (blues, bluish green), NOAA models warm
# (vermilion, orange), Google's WeatherNext reddish purple.
MODEL_CONFIG = {
    # Deterministic Operational Runs
    "ECMWF Operational": {"color": "#0072B2"},  # Blue
    "GFS Operational":   {"color": "#D55E00"},  # Vermilion
    "NBM Operational":   {"color": "#888888"},  # Mid-Gray
    "RRFS Operational":  {"color": "#882255"},  # Wine (NOAA, Paul Tol)
    "Deterministic":     {"color": "#0072B2"},

    # Ensemble Model Families
    "EPS":            {"color": "#56B4E9"},  # Sky Blue (ECMWF)
    "AIFS":           {"color": "#009E73"},  # Bluish Green (ECMWF)
    "GEFS":           {"color": "#E69F00"},  # Orange (NOAA)
    "WeatherNext":    {"color": "#CC79A7"},  # Reddish Purple (Google)
    "Grand Ensemble": {"color": "#000000"}   # Black (white in dark mode, see model_color)
}


def is_dark_theme():
    """Whether the viewer's Streamlit theme is dark (st.context.theme, newer
    Streamlit; older versions report light). Read when the script runs, so a
    mid-session theme switch applies on the next rerun."""
    theme = getattr(getattr(st, "context", None), "theme", None)
    return getattr(theme, "type", None) == "dark"


def model_color(name):
    """A model's chart color from MODEL_CONFIG. Black becomes white in dark
    mode, where a black trace would vanish against the background."""
    color = MODEL_CONFIG.get(name, MODEL_CONFIG["ECMWF Operational"])["color"]
    return "#FFFFFF" if color == "#000000" and is_dark_theme() else color

# Shared axis styling: explicit, semi-transparent colors so gridlines/ticks
# stay visible under both light and dark browser/OS themes, instead of
# falling back to Streamlit's auto-theming (which can render them at
# low-to-no contrast, e.g. near-invisible in dark mode).
AXIS_STYLE = dict(
    showgrid=True,
    gridcolor="rgba(128, 128, 128, 0.15)",
    gridwidth=1,
    showline=True,
    linecolor="rgba(128, 128, 128, 0.4)",
    linewidth=1.5,
    tickfont=dict(size=12, family="sans-serif"),
    title_font=dict(size=13, family="sans-serif", color="rgba(128, 128, 128, 0.9)")
)

ENS_ORDER = ["EPS", "AIFS", "GEFS", "WeatherNext", "Grand Ensemble"]

ENS_NAME_MAP = {
    "ecmwf_ifs025": "EPS",
    "ecmwf_aifs025": "AIFS",
    "gfs_seamless": "GEFS",
    "google_weathernext2_ensemble": "WeatherNext"
}

DET_MODEL_SLUGS = {
    "ECMWF Operational": "ecmwf_ifs025",
    "GFS Operational": "gfs_seamless",
    "NBM Operational": "ncep_nbm_conus",
    # NOAA RRFS 3 km CONUS (HRRR/NAM successor), 84 h, so it covers only
    # the first ~3.5 days; later hours are simply empty.
    "RRFS Operational": "ncep_rrfs_conus"
}

# Trends tab: Open-Meteo's Previous Runs API returns each deterministic
# model's forecast made 1..7 days before every valid hour.
PREVIOUS_RUN_DAYS = 7
# The daily forecast archive (scripts/archive_forecasts.py) lives on the
# public forecast-archive branch; ensemble trends are available only for
# stations it covers.
ARCHIVE_RAW_URL = "https://raw.githubusercontent.com/justingehrts/model-viewer/forecast-archive"
ARCHIVE_STATIONS = {"KCMH"}

# NCEI 1991-2020 daily normals (high/low normal and standard deviation) for the
# temperature underlay. Normals belong to a weather station, so only airports
# listed here (airport code -> GHCN-Daily station ID) get the underlay.
NORMALS_STATIONS = {"KCMH": "USW00014821"}

# Hazards tab (fog potential). RRFS is NOAA's 3 km CONUS model, HRRR's
# successor on Open-Meteo (HRRR is discontinued there end of Nov 2026); it's
# optional, so the tab still works if it's unavailable.
RRFS_SLUG = DET_MODEL_SLUGS["RRFS Operational"]
HAZARD_HOURS = 72
HAZARD_PAST_HOURS = 12  # hours of observations/recent model state shown before the latest observation
# Fog Domain tab: model fields cropped to central Ohio by scripts/fog_domain.py
# (GitHub Action -> orphan `fog-domain` branch). FOG_DOMAIN_URL overrides the
# location (e.g. a local folder served over http for testing).
FOG_DOMAIN_URL = os.environ.get("FOG_DOMAIN_URL", "https://raw.githubusercontent.com/justingehrts/model-viewer/fog-domain")
FOG_DOMAIN_BBOX = (38.0, -85.3, 41.6, -80.3)  # lat_min, lon_min, lat_max, lon_max (same as the script's DOMAIN)
FOG_DOMAIN_MODELS = {"nbm": "NBM Operational", "gfs": "GFS Operational", "rrfs": "RRFS Operational", "refs": "RRFS Operational"}  # -> MODEL_CONFIG names (REFS shares the RRFS color, drawn dashed)
FOG_DOMAIN_ORDER = ("nbm", "rrfs", "refs", "gfs")
# Sites for the Fog Domain site rows: the Columbus airports plus river-valley and
# outlying stations that see fog Columbus does not (see research notes in CLAUDE.md).
FOG_SITES = [
    ("CMH", "Columbus", 39.991, -82.881), ("OSU", "Columbus/St Univ", 40.080, -83.080), ("LCK", "Rickenbacker", 39.814, -82.928),
    ("TZR", "Bolton Field", 39.901, -83.137), ("LHQ", "Lancaster", 39.756, -82.657), ("VTA", "Newark", 40.025, -82.462),
    ("DLZ", "Delaware", 40.280, -83.115), ("MRT", "Marysville", 40.225, -83.352), ("4I3", "Mount Vernon", 40.329, -82.526),
    ("MNN", "Marion", 40.616, -83.064), ("I40", "Coshocton", 40.310, -81.850), ("ZZV", "Zanesville", 39.944, -81.892),
    ("CDI", "Cambridge", 39.975, -81.578), ("UNI", "Albany", 39.212, -82.229), ("JRO", "Jackson", 38.981, -82.578),
    ("RZT", "Chillicothe", 39.440, -83.023), ("I23", "Wash. Court House", 39.570, -83.421), ("ILN", "Wilmington", 39.420, -83.822),
    ("GDK", "Dayton (Greene Co.)", 39.691, -83.993), ("SGH", "Springfield", 39.840, -83.840),
]
# Per-site fog chance from model ingredients (research/fog/calibrate_sites.py, IEM ASOS 2022-26): the share of hours with fog
# (visibility <= 1 mi or FG) at each tier of 2 m temp - dew point and wind, shrunk toward the all-site rate.
# Tier 0..3 = none / loose / moderate / tight ingredients; thresholds are (max spread F, max wind mph).
FOG_SITE_TIERS = {3: (1.0, 6.0), 2: (2.0, 9.0), 1: (3.5, 12.0)}
FOG_SITE_PROB = {
    "CMH": (0.004, 0.0212, 0.036, 0.134),
    "OSU": (0.0055, 0.0369, 0.1416, 0.2776),
    "LCK": (0.0018, 0.0063, 0.0124, 0.1699),
    "TZR": (0.0024, 0.0111, 0.0275, 0.1963),
    "LHQ": (0.0045, 0.0211, 0.0316, 0.1694),
    "VTA": (0.0082, 0.0522, 0.1109, 0.3048),
    "DLZ": (0.0063, 0.0519, 0.047, 0.1341),
    "MRT": (0.0055, 0.025, 0.0485, 0.1248),
    "4I3": (0.0052, 0.0482, 0.0329, 0.1572),
    "MNN": (0.0086, 0.0452, 0.1121, 0.2581),
    "I40": (0.0047, 0.0438, 0.0493, 0.1764),
    "ZZV": (0.0043, 0.0188, 0.0568, 0.224),
    "CDI": (0.002, 0.0077, 0.0138, 0.0738),
    "UNI": (0.0043, 0.0181, 0.1129, 0.0944),
    "JRO": (0.0046, 0.0775, 0.0686, 0.2112),
    "RZT": (0.0015, 0.0135, 0.0105, 0.0481),
    "I23": (0.0056, 0.0388, 0.0438, 0.1279),
    "ILN": (0.0091, 0.0494, 0.0965, 0.2135),
    "GDK": (0.0061, 0.0461, 0.0422, 0.1258),
    "SGH": (0.0056, 0.0151, 0.0317, 0.1305),
}
FOG_SITE_CLIMO = {  # (% of all hours with fog, % of tier-3 hours with fog)
    "CMH": (1.34, 13.3),
    "OSU": (1.94, 31.5),
    "LCK": (1.03, 17.3),
    "TZR": (1.92, 20.0),
    "LHQ": (2.84, 17.0),
    "VTA": (4.79, 31.6),
    "DLZ": (2.22, 13.3),
    "MRT": (2.34, 12.4),
    "4I3": (2.96, 15.8),
    "MNN": (3.07, 27.1),
    "I40": (4.67, 17.8),
    "ZZV": (2.37, 23.1),
    "CDI": (2.34, 7.2),
    "UNI": (2.38, 9.1),
    "JRO": (7.35, 21.3),
    "RZT": (1.27, 4.6),
    "I23": (2.19, 12.7),
    "ILN": (2.73, 22.2),
    "GDK": (3.19, 12.5),
    "SGH": (1.74, 12.9),
}
FOG_TIERS = {
    "mist_mi": 3.0,             # visibility < 3 mi: mist (low)
    "fog_mi": 1.0,              # <= 1 mi: fog (high)
    "dense_mi": 0.25,           # <= 1/4 mi: dense fog (NWS Dense Fog Advisory)
    "pct_bands": (10, 30, 60),  # % of members/models -> low / moderate / high
    "dense_member_pct": 30,     # GEFS: % of members <= dense_mi -> dense likely
    "spread_f": 2.0,            # Signals: dew-point spread <= 2 F ...
    "wind_mph": 10.0,           # ... and wind <= 10 mph
    "radiation_wind_mph": 5.0,  # type: night + wind <= 5 mph -> radiation
    "advection_wind_mph": 15.0, # type: wind 5-15 mph -> advection
}
FOG_LEVELS = ["None", "Low", "Moderate", "High", "Dense likely"]

# Hazards view: drizzle and freezing drizzle, scored as an ingredient ladder
# calibrated on four winters (Oct 2022 - Nov 2026) of GFS profiles vs. KCMH
# METAR present weather (and, for freezing drizzle, five Midwest stations).
# What separates drizzle hours from the rest is a saturated surface (2 m
# temperature within ~2 F of the dew point), a moist low deck (925/850 mb RH)
# and light model QPF -- not shallow-cloud/dry-air-aloft: ~64% of observed
# drizzle hours had RH >= 85% at 700 mb. Model QPF is zero in ~89% of them, so it
# only rules out real rain/snow. Each model or member gets a tier 0-3 per hour.
DRIZZLE_TIERS = {
    "spread_f": 2.0, "spread_tight_f": 1.5,  # 2 m temperature minus dew point
    "rh_low": 95.0,                          # RH at 925 mb (900/850 where 925 is below ground)
    "rh_mid": 90.0, "rh_mid_tight": 95.0,    # RH at 850 mb (800 where 850 is below ground)
    "near_sfc_rh": 90.0,                     # RH at 975/950 mb (GFS and RRFS only)
    "light_precip_in": 0.02,                 # light model QPF (in/h)
    "sat_rh": 90.0, "low_base_hpa": 850,     # saturated column: from the lowest saturated level >= 850 mb upward
    "fz_sfc_f": 33.0,                        # freezing drizzle: 2 m temp <= 33 F (models run ~1 F warm near freezing) ...
    "fz_warm_top_c": -5.0, "fz_cold_top_c": -10.0,  # ... graded by the temperature at the top of the saturated column
}
# Chance that METAR reports drizzle in an hour at each tier (KCMH, 4 winters, GFS).
DRIZZLE_PROB = (0.002, 0.03, 0.12, 0.23)
# Relative weights for freezing drizzle tiers, used only to average ensemble members
# and rows (FZDZ is too rare at KCMH for absolute chances; see FZDZ_WEIGHT note).
FZDZ_WEIGHT = (0.002, 0.03, 0.08, 0.28)
PROB_BANDS = (0.01, 0.06, 0.15)  # mean chance -> Low / Moderate / High
DRIZZLE_LEVELS = ["None", "Low", "Moderate", "High"]
# Pressure levels each source returns on Open-Meteo (checked live at KCMH).
# RRFS and GFS have the finest low-level spacing; ensembles only 925/850/700.
DRIZZLE_DET_LEVELS = [1000, 975, 950, 925, 900, 850, 800, 700]
DRIZZLE_ENS_T_LEVELS = [1000, 925, 850, 700]
DRIZZLE_ENS_RH_LEVELS = [925, 850, 700]
DRIZZLE_SOURCES = [  # (row label, Open-Meteo slug, is ensemble)
    ("GFS", "gfs_seamless", False), ("ECMWF", "ecmwf_ifs025", False), ("RRFS", RRFS_SLUG, False),
    ("EPS", "ecmwf_ifs025", True), ("AIFS", "ecmwf_aifs025", True), ("GEFS", "gfs_seamless", True),
]

# Inputs for the derived snowfall variables, fetched in a separate request so a
# model that rejects them can't break the main fetch. These are the pressure
# levels the ensemble API actually returns (checked live: nothing in between
# has data). Kuchera uses the levels up to 500 mb; Cobb uses all of them.
# Levels a model doesn't return are simply skipped.
SNOW_DERIVED_VARS = ("snowfall_7to1", "snowfall_10to1", "snowfall_13to1", "snowfall_kuchera", "snowfall_cobb")
# Fixed ratios: 10:1 is the classic rule of thumb; 13:1 is closer to the U.S. average observed ratio (Baxter et al. 2005;
# Veals et al. 2025, where a fixed 12-13 beat 10 and the Kuchera/Cobb methods); 7:1 is the wet-snow end (and Open-Meteo's own).
SNOW_FIXED_RATIOS = {"snowfall_7to1": 7, "snowfall_10to1": 10, "snowfall_13to1": 13}
SNOW_METHOD_LABELS = {"snowfall_7to1": "7:1", "snowfall_10to1": "10:1", "snowfall_13to1": "13:1", "snowfall_kuchera": "Kuchera", "snowfall_cobb": "Cobb"}
SNOW_PRESSURE_LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300]
KUCHERA_TOP_HPA = 500
SNOW_INPUT_PARAMS = ["snowfall", "temperature_2m", "surface_pressure"] + [
    f"{var}_{p}hPa"
    for var in ("temperature", "relative_humidity", "vertical_velocity", "geopotential_height")
    for p in SNOW_PRESSURE_LEVELS
]

# Cobb & Waldstreicher (2005) snow ratio vs. layer temperature (°C), read off
# their Fig. 5 (the paper gives only the plotted curve), anchored to their
# worked example: -25 °C -> 10, -15 °C -> 45, -8 °C -> 6. Approximate.
COBB_SR_TEMPS_C = [-30, -22, -21, -20, -19, -18, -17, -16, -15, -14, -13, -12, -11, -10, -9, -8, -6, -4, -2, 0]
COBB_SR_VALUES = [10, 10, 11, 14, 20, 29, 40, 50, 45, 36, 25, 15, 9, 7, 6, 6, 6.5, 6.5, 5, 3]
# The column is resampled to 25 mb slices (as NBM's Cobb does) so the
# -12 to -18 °C peak isn't averaged away across 100 mb gaps (700-500 mb).
COBB_SLICE_HPA = 25

# Daily aggregates need at least this many hourly values in the day.
MIN_HOURS_FOR_DAILY = 20

# Verification: if the nearest available forecast hour is farther than this
# from the actual observation time, treat it as "not found" rather than
# silently comparing mismatched hours.
VERIFICATION_MAX_GAP = pd.Timedelta(hours=2)

# ==============================================================================
# HELPER 1: LIVE MODEL RUN CYCLE CALCULATOR (STRICTLY UTC)
# ==============================================================================

def get_actual_run_cycles():
    """Calculates active UTC model run cycles based on UTC time and server ingestion latency."""
    now_utc = datetime.now(timezone.utc)
    
    # GFS / GEFS: 6-hour cycles (00Z, 06Z, 12Z, 18Z) with ~3.5 hour ingest lag
    gfs_cutoff = now_utc - pd.Timedelta(hours=3, minutes=30)
    gfs_hour = (gfs_cutoff.hour // 6) * 6
    gfs_str = gfs_cutoff.replace(hour=gfs_hour, minute=0, second=0, microsecond=0).strftime("%m/%d %HZ")
    
    # ECMWF / EPS / AIFS: 12-hour main cycles (00Z/12Z) with ~7 hour ingest lag
    ecmwf_cutoff = now_utc - pd.Timedelta(hours=7)
    ecmwf_hour = (ecmwf_cutoff.hour // 12) * 12
    ecmwf_str = ecmwf_cutoff.replace(hour=ecmwf_hour, minute=0, second=0, microsecond=0).strftime("%m/%d %HZ")

    # NBM: hourly cycles (updated every UTC hour) with ~1.5 hour ingest lag
    nbm_cutoff = now_utc - pd.Timedelta(hours=1, minutes=30)
    nbm_str = nbm_cutoff.replace(minute=0, second=0, microsecond=0).strftime("%m/%d %HZ")

    # RRFS: 6-hour cycles (00Z, 06Z, 12Z, 18Z) with ~2.5 hour ingest lag (estimate)
    rrfs_cutoff = now_utc - pd.Timedelta(hours=2, minutes=30)
    rrfs_str = rrfs_cutoff.replace(hour=(rrfs_cutoff.hour // 6) * 6, minute=0, second=0, microsecond=0).strftime("%m/%d %HZ")

    return {
        "ECMWF Operational": ecmwf_str,
        "GFS Operational": gfs_str,
        "NBM Operational": nbm_str,
        "RRFS Operational": rrfs_str,
        "EPS": ecmwf_str,
        "AIFS": ecmwf_str,
        "GEFS": gfs_str,
        "WeatherNext": ecmwf_str
    }

# ==============================================================================
# HELPER 2: DEV MOCK DATA GENERATOR (OFFLINE / 0 API CALLS)
# ==============================================================================

def generate_mock_data(days=7):
    """Generates synthetic hourly weather data so you can test layout/charts offline."""
    now = datetime.now()
    dates = pd.date_range(start=now, periods=days * 24, freq='h')
    
    # Generate realistic diurnal temperature curve (60°F to 80°F)
    base_temp = 70 + 10 * np.sin(np.linspace(0, days * 2 * np.pi, len(dates)))
    # Generate a mild diurnal wind speed curve (5 to 15 mph)
    base_wind = 10 + 5 * np.sin(np.linspace(0, days * 2 * np.pi, len(dates)))
    # Gusts run stronger than sustained wind speed
    base_gust = base_wind * 1.4
    # Dew point trails a few degrees below air temperature
    base_dew_point = base_temp - 8
    # Feels-like temperature runs a few degrees warmer than actual air
    # temperature (humidity effect)
    base_apparent_temp = base_temp + 4

    dict_det = {
        "temperature_2m": pd.DataFrame({
            'time': dates,
            'ECMWF Operational': base_temp + 1.0,
            'GFS Operational': base_temp - 1.0
        }),
        "apparent_temperature": pd.DataFrame({
            'time': dates,
            'ECMWF Operational': base_apparent_temp + 1.0,
            'GFS Operational': base_apparent_temp - 1.0
        }),
        "precipitation": pd.DataFrame({
            'time': dates,
            'ECMWF Operational': np.zeros(len(dates)),
            'GFS Operational': np.zeros(len(dates))
        }),
        "wind_speed_10m": pd.DataFrame({
            'time': dates,
            'ECMWF Operational': base_wind + 1.0,
            'GFS Operational': base_wind - 1.0
        }),
        "wind_gusts_10m": pd.DataFrame({
            'time': dates,
            'ECMWF Operational': base_gust + 1.0,
            'GFS Operational': base_gust - 1.0
        }),
        "dew_point_2m": pd.DataFrame({
            'time': dates,
            'ECMWF Operational': base_dew_point + 1.0,
            'GFS Operational': base_dew_point - 1.0
        })
    }

    # Synthetic snow event (liquid equivalent, in/hr) about 30-50 hours out;
    # Kuchera uses a fixed 14:1 here, standing in for a cold column.
    snow_swe = np.zeros(len(dates))
    snow_swe[30:50] = 0.03 * np.sin(np.linspace(0, np.pi, 20))
    for _k, _r in SNOW_FIXED_RATIOS.items():
        dict_det[_k] = pd.DataFrame({
            'time': dates,
            'ECMWF Operational': snow_swe * _r * 1.1,
            'GFS Operational': snow_swe * _r * 0.9
        })
    dict_det["snowfall_kuchera"] = pd.DataFrame({
        'time': dates,
        'ECMWF Operational': snow_swe * 14 * 1.1,
        'GFS Operational': snow_swe * 14 * 0.9
    })
    dict_det["snowfall_cobb"] = pd.DataFrame({
        'time': dates,
        'ECMWF Operational': snow_swe * 17 * 1.1,
        'GFS Operational': snow_swe * 17 * 0.9
    })

    # RRFS only runs 84 h; mirror that so Dev Mode shows its lines stopping.
    rrfs_reach = np.arange(len(dates)) < 84
    for var_key, df in dict_det.items():
        if var_key != "precipitation" and "ECMWF Operational" in df.columns:
            rrfs = df["ECMWF Operational"] - 0.5
            if WEATHER_VARS[var_key].get("daily_agg") == "sum":
                rrfs = rrfs.clip(lower=0)   # accumulations can't go negative
            df["RRFS Operational"] = np.where(rrfs_reach, rrfs, np.nan)

    dict_ens = {var_key: {} for var_key in WEATHER_VARS}
    run_cycles = {}

    # AIFS and WeatherNext are AI-based models without gust parameterization,
    # so they're left out of wind_gusts_10m here to mirror the live API's
    # exclusion behavior for Dev Mode testing.
    gust_capable_nicknames = {"EPS", "GEFS"}

    for nickname in ["EPS", "AIFS", "GEFS", "WeatherNext"]:
        df_t = pd.DataFrame({'time': dates})
        df_a = pd.DataFrame({'time': dates})
        df_p = pd.DataFrame({'time': dates})
        df_w = pd.DataFrame({'time': dates})
        df_g = pd.DataFrame({'time': dates})
        df_d = pd.DataFrame({'time': dates})

        # Add synthetic ensemble member variation
        for m in range(1, 31):
            df_t[f"member_{m}"] = base_temp + np.random.normal(0, 2.5, len(dates))
            df_a[f"member_{m}"] = base_apparent_temp + np.random.normal(0, 2.5, len(dates))
            df_p[f"member_{m}"] = np.maximum(0, np.random.normal(0, 0.05, len(dates)))
            df_w[f"member_{m}"] = np.maximum(0, base_wind + np.random.normal(0, 2.0, len(dates)))
            df_g[f"member_{m}"] = np.maximum(0, base_gust + np.random.normal(0, 3.0, len(dates)))
            df_d[f"member_{m}"] = base_dew_point + np.random.normal(0, 2.0, len(dates))

        dict_ens["temperature_2m"][nickname] = df_t
        dict_ens["apparent_temperature"][nickname] = df_a
        dict_ens["precipitation"][nickname] = df_p
        dict_ens["wind_speed_10m"][nickname] = df_w
        if nickname in gust_capable_nicknames:
            dict_ens["wind_gusts_10m"][nickname] = df_g
        dict_ens["dew_point_2m"][nickname] = df_d

        member_swe = {f"member_{m}": snow_swe * np.random.uniform(0.5, 1.5) for m in range(1, 31)}
        for _k, _r in SNOW_FIXED_RATIOS.items():
            dict_ens[_k][nickname] = pd.DataFrame(
                {'time': dates, **{k: v * _r for k, v in member_swe.items()}})
        dict_ens["snowfall_kuchera"][nickname] = pd.DataFrame(
            {'time': dates, **{k: v * np.random.uniform(11, 17) for k, v in member_swe.items()}})
        dict_ens["snowfall_cobb"][nickname] = pd.DataFrame(
            {'time': dates, **{k: v * np.random.uniform(10, 25) for k, v in member_swe.items()}})
        run_cycles[nickname] = "DEV-MOCK 00Z"

    det_run_cycles = {
        "ECMWF Operational": "DEV-MOCK 00Z",
        "GFS Operational": "DEV-MOCK 00Z",
        "RRFS Operational": "DEV-MOCK 00Z"
    }

    return dict_det, dict_ens, det_run_cycles, run_cycles


def generate_mock_fog_inputs():
    """Synthetic fog inputs for Dev Mode, shaped like fetch_fog_inputs(): an
    overnight fog event roughly 30-40 hours out (dense in the middle)."""
    rng = np.random.RandomState(11)
    times = pd.date_range(pd.Timestamp.now().floor('h') - pd.Timedelta(hours=24), periods=HAZARD_HOURS + 48, freq='h')
    hours = np.arange(len(times)) - 24  # hours from now
    dip = np.maximum(np.clip(1 - np.abs(hours - 35) / 6, 0, 1), np.clip(1 - np.abs(hours + 4) / 3, 0, 1))  # fog ~35 h out, and a short one ~4 h ago
    base_vis = 10 - 9.9 * dip

    def vis_frame(cols, noise):
        df = pd.DataFrame({'time': times})
        for c in cols:
            df[c] = np.clip(base_vis + rng.normal(0, noise, len(times)) * (1 + 3 * dip), 0.05, 10)
        return df

    is_day = pd.DataFrame({'time': times, 'is_day': ((times.hour >= 7) & (times.hour < 18)).astype(int)})
    low_cloud = pd.DataFrame({'time': times, 'GFS Operational': 100 * dip, 'NBM Operational': 100 * dip})
    return {
        "deterministic": {"vis": vis_frame(["GFS Operational", "NBM Operational"], 0.1),
                          "low_cloud": low_cloud, "is_day": is_day},
        "RRFS": {"vis": vis_frame(["RRFS"], 0.1)},
        "GEFS": {"vis": vis_frame([f"member{m:02d}" for m in range(1, 31)], 0.6)},
    }, []


def generate_mock_previous_runs():
    """Synthetic Previous Runs data for Dev Mode, shaped like
    fetch_previous_runs(): columns n0 (latest) .. n7, where nN is the forecast
    made N days before each hour; the error grows with N."""
    rng = np.random.RandomState(7)
    start = pd.Timestamp.now().normalize() - pd.Timedelta(days=PREVIOUS_RUN_DAYS)
    times = pd.date_range(start, periods=(PREVIOUS_RUN_DAYS + 8) * 24, freq='h')
    base = 55 + 10 * np.sin((times.hour.to_numpy() - 9) / 24 * 2 * np.pi)
    runs = {}
    for i, model_name in enumerate(["ECMWF Operational", "GFS Operational"]):
        df = pd.DataFrame({'time': times})
        for n in range(PREVIOUS_RUN_DAYS + 1):
            drift = rng.normal(0, 0.8 * n + 0.3, size=len(times) // 24 + 1).repeat(24)[:len(times)]
            df[f"n{n}"] = base + (i - 0.5) * 2 + drift
        runs[model_name] = df
    return runs

# ==============================================================================
# HELPER 3: AIRPORT GEOCODING LOOKUP
# ==============================================================================

@st.cache_data(ttl=86400)
def get_coordinates_from_airport(airport_code):
    """Looks up lat/lon for ICAO/IATA airport codes (e.g., KCMH, CMH) via NOAA + Open-Meteo."""
    code = airport_code.strip().upper()
    if not code:
        return 39.99, -82.89, "Port Columbus Intl (KCMH)"
        
    url = f"https://aviationweather.gov/api/data/stationinfo?ids={code}&format=json"
    try:
        res = requests.get(url, timeout=5)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, list) and len(data) > 0:
                station = data[0]
                lat = station.get("lat")
                lon = station.get("lon")
                name = station.get("site", code)
                if lat is not None and lon is not None:
                    return lat, lon, name
    except Exception:
        pass
        
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={code}&count=1"
    try:
        res = requests.get(geo_url, timeout=5)
        if res.status_code == 200:
            data = res.json()
            if "results" in data and len(data["results"]) > 0:
                item = data["results"][0]
                return item["latitude"], item["longitude"], item["name"]
    except Exception:
        pass

    return 39.99, -82.89, "Default Location (KCMH)"

@st.cache_data
def get_deployed_commit():
    """Short git commit SHA of the running code, so what's actually
    deployed (e.g. on Streamlit Cloud) can be confirmed at a glance
    instead of inferred from traceback line numbers."""
    try:
        repo_dir = os.path.dirname(os.path.abspath(__file__))
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir, stderr=subprocess.DEVNULL, timeout=2
        ).decode().strip()
        return sha
    except Exception:
        return "unknown"

# ==============================================================================
# HELPER 4: MODEL VERIFICATION (LIVE METAR vs. FORECAST)
# ==============================================================================

def calculate_apparent_temperature(temp_c, dewpoint_c, wind_speed_ms):
    """Australian Bureau of Meteorology 'Apparent Temperature' formula --
    the same one Open-Meteo uses for its apparent_temperature variable --
    so a METAR-derived feels-like is comparable to the forecast models'
    value. e (vapor pressure, hPa) comes from dewpoint via Magnus-Tetens;
    wind_speed_ms must be m/s. Returns degrees C.
    """
    e = 6.1094 * math.exp(17.625 * dewpoint_c / (243.04 + dewpoint_c))
    return temp_c + 0.33 * e - 0.70 * wind_speed_ms - 4.00

@st.cache_data(ttl=600)
def get_current_conditions(airport_code):
    """Fetches the latest METAR observation for a station from
    aviationweather.gov (same host/pattern as get_coordinates_from_airport).
    600s TTL: obs post roughly hourly (sometimes half-hourly), so the 900s
    forecast TTL would serve a stale "actual" for too long, while a much
    shorter TTL would just add API calls with nothing new landing.
    """
    code = airport_code.strip().upper()
    url = f"https://aviationweather.gov/api/data/metar?ids={code}&format=json"
    try:
        res = requests.get(url, timeout=10)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, list) and len(data) > 0:
                ob = data[0]
                if ob.get("obsTime") is not None and ob.get("temp") is not None:
                    return {
                        "temp_c": ob.get("temp"),
                        "dewp_c": ob.get("dewp"),
                        "wspd_kt": ob.get("wspd"),
                        "wgst_kt": ob.get("wgst"),   # often absent -- no gust
                        "obs_time": ob.get("obsTime"),
                    }, None
        return None, "No recent observation available"
    except Exception as e:
        return None, str(e)

# ==============================================================================
# LAYER 1: LIVE DATA INGESTION (CACHED FOR 1 HOUR)
# ==============================================================================

def fetch_deterministic_data(lat, lon, days=7, include_snow=True):
    """Fetches explicit operational deterministic runs for ECMWF IFS, GFS, and
    NBM. Returns (dict_det, fetch_time, det_run_cycles, error, utc_offset_seconds).
    Failures are returned here but never cached (see _fetch_deterministic_cached),
    so the next rerun tries again instead of showing the error for an hour."""
    try:
        return _fetch_deterministic_cached(lat, lon, days, include_snow)
    except Exception as e:
        return {var_key: pd.DataFrame() for var_key in WEATHER_VARS}, "", {}, str(e), 0


class _SnowSkipped(Exception):
    """Raised to skip the (expensive) snowfall-input request when it isn't needed."""


def get_with_retry(url, params, timeout, tries=2):
    """requests.get that retries once, after a short pause, on a timeout, a connection error or a 5xx reply, so a
    hiccup doesn't silently drop a model for the hour. A 429 is returned as is (retrying won't help)."""
    for attempt in range(tries):
        try:
            res = requests.get(url, params=params, timeout=timeout)
            if res.status_code < 500 or attempt == tries - 1:
                return res
        except requests.RequestException:
            if attempt == tries - 1:
                raise
        time.sleep(1.5)


def check_open_meteo(res):
    """Like raise_for_status(), but a 429 says which Open-Meteo limit was hit (its JSON "reason") and what the
    free tier allows, instead of a bare "429 Too Many Requests"."""
    if res.status_code == 429:
        try:
            reason = res.json().get("reason", "")
        except Exception:
            reason = ""
        window = res.headers.get("X-RateLimit-Window")
        limit = res.headers.get("X-RateLimit-Limit")
        extra = f" (limit {limit} per {window} s)" if limit and window else ""
        hint = " The daily count resets at 00:00 UTC (7 PM Eastern)." if "daily" in reason.lower() else ""
        raise RuntimeError(f"Open-Meteo rate limit: {reason or 'too many requests'}{extra}.{hint}")
    res.raise_for_status()


@st.cache_data(ttl=3600)
def _fetch_deterministic_cached(lat, lon, days, include_snow=True):
    """Cached body of fetch_deterministic_data. Raises on failure:
    st.cache_data doesn't cache exceptions, only successful results."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(cfg["hourly_param"] for cfg in WEATHER_VARS.values() if not cfg.get("derived")),
        "models": list(DET_MODEL_SLUGS.values()),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": "auto",  # Set to auto to ensure timestamps match local station time
        "forecast_days": days
    }

    all_cycles = get_actual_run_cycles()
    det_run_cycles = {
        "ECMWF Operational": all_cycles["ECMWF Operational"],
        "GFS Operational": all_cycles["GFS Operational"],
        "NBM Operational": all_cycles["NBM Operational"],
        "RRFS Operational": all_cycles["RRFS Operational"]
    }

    res = requests.get(url, params=params, timeout=10)
    check_open_meteo(res)
    data = res.json()

    hourly = data["hourly"]
    utc_offset_seconds = data.get("utc_offset_seconds", 0)
    dict_det = {}
    for var_key, cfg in WEATHER_VARS.items():
        if cfg.get("derived"):
            continue
        hourly_param = cfg["hourly_param"]
        df_var = pd.DataFrame({"time": pd.to_datetime(hourly["time"])})
        for model_name, slug in DET_MODEL_SLUGS.items():
            key = f"{hourly_param}_{slug}"
            if key in hourly:
                df_var[model_name] = pd.to_numeric(hourly[key], errors="coerce")
            # else: this model doesn't return this variable -- leave it
            # out entirely so it's excluded from charts/legends instead
            # of showing an empty/all-NaN series.
        dict_det[var_key] = df_var

    # Snowfall inputs: separate request so a failure only costs snowfall.
    snow_hourly = None
    try:
        if not include_snow:
            raise RuntimeError("snow inputs skipped")   # the snow request is by far the most expensive; only fetched for snowfall
        res_snow = requests.get(url, params={**params, "hourly": ",".join(SNOW_INPUT_PARAMS)}, timeout=10)
        res_snow.raise_for_status()
        snow_hourly = res_snow.json()["hourly"]
    except Exception:
        pass
    snow_times = pd.to_datetime((snow_hourly or hourly)["time"])
    snow_frames = {k: pd.DataFrame({"time": snow_times}) for k in SNOW_DERIVED_VARS}
    if snow_hourly:
        for model_name, slug in DET_MODEL_SLUGS.items():
            derived = compute_snowfall(lambda param: snow_hourly.get(f"{param}_{slug}"))
            for var_key, values in derived.items():
                snow_frames[var_key][model_name] = values
    dict_det.update(snow_frames)

    fetch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return dict_det, fetch_time, det_run_cycles, None, utc_offset_seconds

def fetch_ensemble_data(lat, lon, days=7, include_snow=True):
    """Fetches the ensemble families (see _fetch_ensemble_cached). If any family failed to load (a rate limit, a timeout),
    the cache is cleared so the next rerun tries again, instead of showing a result with models missing for the whole hour."""
    result = _fetch_ensemble_cached(lat, lon, days, include_snow)
    if any("snowfall" not in e for e in result[2]):
        _fetch_ensemble_cached.clear()
    return result


@st.cache_data(ttl=3600)
def _fetch_ensemble_cached(lat, lon, days=7, include_snow=True):
    """Fetches probabilistic ensemble members across EPS, AIFS, GEFS, WeatherNext."""
    url = "https://ensemble-api.open-meteo.com/v1/ensemble"
    models = ["ecmwf_ifs025", "ecmwf_aifs025", "gfs_seamless", "google_weathernext2_ensemble"]

    dict_ens = {var_key: {} for var_key in WEATHER_VARS}
    errors = []

    all_cycles = get_actual_run_cycles()
    run_cycles = {
        "EPS": all_cycles["EPS"],
        "AIFS": all_cycles["AIFS"],
        "GEFS": all_cycles["GEFS"],
        "WeatherNext": all_cycles["WeatherNext"]
    }

    for m in models:
        nickname = ENS_NAME_MAP.get(m, m)
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(cfg["hourly_param"] for cfg in WEATHER_VARS.values() if not cfg.get("derived")),
            "models": m,
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "precipitation_unit": "inch",
            "timezone": "auto",  # Set to auto to ensure timestamps match local station time
            "forecast_days": days
        }

        try:
            res = get_with_retry(url, params, 15)
            if res.status_code != 200:
                reason = ""
                if res.status_code == 429:
                    try:
                        reason = ": " + res.json().get("reason", "rate limit")
                    except Exception:
                        reason = ": rate limit"
                errors.append(f"{nickname}: HTTP {res.status_code}{reason}")
                continue

            data = res.json()
            if "hourly" not in data or "time" not in data["hourly"]:
                continue

            hourly = data["hourly"]

            for var_key, cfg in WEATHER_VARS.items():
                if cfg.get("derived"):
                    continue
                hourly_param = cfg["hourly_param"]
                var_keys = [k for k in hourly.keys() if k.startswith(hourly_param)]
                if not var_keys:
                    # This model's response has no columns for this variable
                    # (e.g. AI-based models often lack diagnostic fields like
                    # wind gusts) -- skip it here rather than adding an
                    # empty/all-NaN series, so it's cleanly excluded from
                    # this variable's charts instead of erroring downstream.
                    continue

                df_m_var = pd.DataFrame({"time": pd.to_datetime(hourly["time"])})
                for k in var_keys:
                    col = k.replace(f"{hourly_param}_", "")
                    df_m_var[col] = pd.to_numeric(hourly[k], errors="coerce")

                dict_ens[var_key][nickname] = df_m_var

            # Snowfall inputs: separate request so a model that rejects the
            # pressure-level fields still keeps its other variables.
            try:
                if not include_snow:
                    raise _SnowSkipped()
                time.sleep(0.15)
                res_snow = requests.get(url, params={**params, "hourly": ",".join(SNOW_INPUT_PARAMS)}, timeout=15)
                res_snow.raise_for_status()
                snow_hourly = res_snow.json()["hourly"]
                # Members are suffixed "_memberNN"; the control has no suffix.
                suffixes = [k[len("snowfall"):] for k in snow_hourly if k == "snowfall" or k.startswith("snowfall_member")]
                snow_times = pd.to_datetime(snow_hourly["time"])
                snow_frames = {k: pd.DataFrame({"time": snow_times}) for k in SNOW_DERIVED_VARS}
                for sfx in suffixes:
                    col = sfx.lstrip("_") or "control"
                    derived = compute_snowfall(lambda param: snow_hourly.get(f"{param}{sfx}"))
                    for var_key, values in derived.items():
                        snow_frames[var_key][col] = values
                for var_key, df_snow in snow_frames.items():
                    if len(df_snow.columns) > 1:
                        dict_ens[var_key][nickname] = df_snow
            except _SnowSkipped:
                pass
            except Exception as e:
                errors.append(f"{nickname} snowfall: {str(e)}")

            time.sleep(0.15)

        except Exception as e:
            errors.append(f"{nickname}: {str(e)}")
            continue

    return dict_ens, run_cycles, errors

def fetch_previous_runs(lat, lon):
    """Deterministic temperature forecasts from earlier runs via Open-Meteo's
    Previous Runs API. Returns ({model_name: DataFrame(time, n0..n7)}, error),
    where column nN is the forecast made N days before each (station-local)
    hour and n0 is the latest run. Models or leads missing from the response
    are left out. Failures are returned but never cached, so the next rerun
    tries again."""
    try:
        return _fetch_previous_runs_cached(lat, lon), None
    except Exception as e:
        return {}, str(e)


@st.cache_data(ttl=3600)
def _fetch_previous_runs_cached(lat, lon):
    """Cached body of fetch_previous_runs. Retries once on a timeout or
    connection error, then raises (st.cache_data doesn't cache exceptions)."""
    url = "https://previous-runs-api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(["temperature_2m"] + [f"temperature_2m_previous_day{n}" for n in range(1, PREVIOUS_RUN_DAYS + 1)]),
        "models": ",".join(DET_MODEL_SLUGS.values()),
        "temperature_unit": "fahrenheit",
        "timezone": "auto",
        "past_days": PREVIOUS_RUN_DAYS,
        "forecast_days": 8
    }
    for attempt in range(2):
        try:
            res = requests.get(url, params=params, timeout=30)
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 1:
                raise
            time.sleep(2)
    check_open_meteo(res)
    hourly = res.json()["hourly"]
    runs = {}
    for model_name, slug in DET_MODEL_SLUGS.items():
        df = pd.DataFrame({"time": pd.to_datetime(hourly["time"])})
        for n in range(PREVIOUS_RUN_DAYS + 1):
            key = f"temperature_2m_{slug}" if n == 0 else f"temperature_2m_previous_day{n}_{slug}"
            if key in hourly:
                df[f"n{n}"] = pd.to_numeric(hourly[key], errors="coerce")
        if "n0" in df.columns:
            runs[model_name] = df
    if not runs:
        raise ValueError("no deterministic models in the Previous Runs response")
    return runs


@st.cache_data(ttl=3600)
def fetch_archive_daily(station, utc_offset_seconds):
    """Per-member ensemble daily highs/lows from the last PREVIOUS_RUN_DAYS + 1
    archive runs (forecast-archive branch, daily/<station>/<date>.csv.gz).
    Adds run_day (the run's station-local date) and family (display name via
    ENS_NAME_MAP). Returns an empty DataFrame if nothing is archived yet."""
    today_utc = datetime.now(timezone.utc).date()
    frames = []
    for i in range(PREVIOUS_RUN_DAYS + 1):
        day = today_utc - pd.Timedelta(days=i)
        try:
            res = requests.get(f"{ARCHIVE_RAW_URL}/daily/{station}/{day:%Y-%m-%d}.csv.gz", timeout=10)
            if res.status_code != 200:
                continue
            frames.append(pd.read_csv(io.BytesIO(res.content), compression="gzip"))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[df["kind"] == "ensemble"].copy()
    issued_local = pd.to_datetime(df["issued_utc"], utc=True).dt.tz_localize(None) + pd.Timedelta(seconds=utc_offset_seconds)
    df["run_day"] = issued_local.dt.normalize()
    # Model-cycle timing drifts by an hour, so two archived runs can land on the same station-local date (e.g. 04:00Z and
    # 05:00Z in winter). Keep only the latest run of each day, otherwise members repeat and the Grand Ensemble stats break.
    issued_utc = pd.to_datetime(df["issued_utc"], utc=True)
    df = df[issued_utc == issued_utc.groupby(df["run_day"]).transform("max")].copy()
    df["target_day"] = pd.to_datetime(df["local_date"])
    df["family"] = df["model_slug"].map(ENS_NAME_MAP)
    return df.dropna(subset=["family"])

@st.cache_data(ttl=3600)
def fetch_archive_scores(station):
    """Per-run CRPS scores from the forecast archive (scores/<station>_temperature.csv). Raises on a failed request."""
    res = requests.get(f"{ARCHIVE_RAW_URL}/scores/{station}_temperature.csv", timeout=15)
    res.raise_for_status()
    df = pd.read_csv(io.StringIO(res.text))
    df["issued"] = pd.to_datetime(df["issued_utc"], utc=True).dt.tz_localize(None)
    slug_to_det = {slug: name for name, slug in DET_MODEL_SLUGS.items()}
    df["model"] = np.where(df["kind"] == "deterministic", df["model_slug"].map(slug_to_det),
                           df["model_slug"].map(ENS_NAME_MAP))
    df["label"] = np.where(df["kind"] == "ensemble", df["model"].astype(str) + " (ensemble)", df["model"].astype(str))
    return df.dropna(subset=["model"])


def skill_weights(scores, power=2):
    """Suggested Grand Ensemble family weights per lead bucket: proportional to 1 / CRPS^power of each family,
    from the (window-filtered) ensemble rows of the scores table. Returns a DataFrame families x buckets (fractions)."""
    ens = scores[scores["kind"] == "ensemble"]
    mean_crps = ens.assign(w=ens["n"] * ens["crps"]).groupby(["model", "lead_bucket"]).agg(w=("w", "sum"), n=("n", "sum"))
    crps = (mean_crps["w"] / mean_crps["n"]).unstack("lead_bucket")
    raw = 1.0 / crps ** power
    return raw / raw.sum(axis=0)


def render_verification(station):
    """Verification view: how each model's temperature forecast has scored against observed temperatures."""
    st.title("✅ Forecast Verification")
    if station not in ARCHIVE_STATIONS:
        st.info(f"Verification history is only archived for {', '.join(sorted(ARCHIVE_STATIONS))} so far. "
                "Enter that airport code in the sidebar (and press Load / Update).")
        return
    try:
        scores = fetch_archive_scores(station)
    except Exception as e:
        st.error(f"The verification archive couldn't be read: `{e}`")
        return
    if scores.empty:
        st.info("No scored forecasts in the archive yet.")
        return
    st.caption(f"{station} air temperature (°F), every model's forecasts scored against the station's observed temperatures "
               "(from the daily archive job). Lower is better. Single runs are scored by their error; ensembles by CRPS, which also "
               "rewards a well-sized spread, so an ensemble beating a single run is partly that.")
    window = st.radio("Runs included", ["Last 7 days", "Last 14 days", "Last 30 days", "All"], index=3, horizontal=True, key="verif_window")
    days = {"Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30}.get(window)
    latest = scores["issued"].max()
    sc = scores if days is None else scores[scores["issued"] >= latest - pd.Timedelta(days=days)]
    buckets = [b for b in ("day1-2", "day3-5", "day6+") if b in set(sc["lead_bucket"])]
    sc = sc.assign(w=sc["n"] * sc["crps"])
    agg = sc.groupby(["label", "model", "kind", "lead_bucket"]).agg(w=("w", "sum"), n=("n", "sum"), runs=("issued", "nunique")).reset_index()
    agg["score"] = agg["w"] / agg["n"]
    st.caption(f"{sc['issued'].nunique()} forecast runs, {sc['issued'].min():%b %d} – {sc['issued'].max():%b %d}. "
               "Lead buckets: day 1–2, day 3–5, day 6 and beyond.")

    order = list(DET_MODEL_SLUGS) + ENS_FAMILIES
    fig = go.Figure()
    for model in order:
        for kind in ("deterministic", "ensemble"):
            part = agg[(agg["model"] == model) & (agg["kind"] == kind)].set_index("lead_bucket").reindex(buckets)
            if part["score"].notna().any():
                fig.add_trace(go.Bar(
                    x=[{"day1-2": "Days 1–2", "day3-5": "Days 3–5", "day6+": "Day 6+"}[b] for b in buckets], y=part["score"],
                    name=model if kind == "deterministic" else f"{model} (ensemble)", marker_color=model_color(model),
                    marker_pattern_shape="" if kind == "deterministic" else "/",
                    hovertemplate="%{x}<br><b>" + (model if kind == "deterministic" else f"{model} (ensemble)") + "</b> %{y:.2f}°F<extra></extra>"))
    fig.update_layout(barmode="group", title=dict(text="Average forecast error by lead time (°F)", font=dict(size=18)),
                      yaxis=dict(title="Error / CRPS (°F)", rangemode="tozero", **AXIS_STYLE), xaxis=dict(**AXIS_STYLE), height=420,
                      margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"))
    st.plotly_chart(fig, use_container_width=True)
    table = agg.pivot_table(index="label", columns="lead_bucket", values="score").reindex(columns=buckets)
    table = table.reindex([l for m in order for l in (m, f"{m} (ensemble)") if l in table.index])
    lead_names = {"day1-2": "Days 1–2", "day3-5": "Days 3–5", "day6+": "Day 6+"}
    table = table.rename(columns=lead_names).rename_axis(index="Model", columns=None)
    st.dataframe(table.map(lambda v: "—" if pd.isna(v) else f"{v:.2f}"), use_container_width=True)

    # Trend by run for one lead bucket: is a model's skill steady or one lucky pattern?
    lead_pick = st.radio("Score over time for", buckets, horizontal=True, key="verif_lead",
                         format_func=lambda b: {"day1-2": "Days 1–2", "day3-5": "Days 3–5", "day6+": "Day 6+"}[b])
    by_run = sc[sc["lead_bucket"] == lead_pick]
    fig_t = go.Figure()
    for label in by_run["label"].unique():
        part = by_run[by_run["label"] == label].sort_values("issued")
        model = part["model"].iloc[0]
        fig_t.add_trace(go.Scatter(x=part["issued"], y=part["crps"], mode="lines+markers", name=label,
                                   line=dict(color=model_color(model), width=2, dash="dash" if "(ensemble)" in label else "solid"), marker=dict(size=4)))
    fig_t.update_layout(title=dict(text="Score of each forecast run (UTC issue time)", font=dict(size=16)),
                        yaxis=dict(title="°F", rangemode="tozero", **AXIS_STYLE), xaxis=dict(tickformat="%b %d", **AXIS_STYLE), height=360,
                        margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
    st.plotly_chart(fig_t, use_container_width=True)

    st.subheader("Skill-weighted Grand Ensemble (experiment)")
    w = skill_weights(sc)
    if not w.empty:
        w = w.reindex(index=[f for f in ENS_FAMILIES if f in w.index], columns=buckets)
        st.caption("Today the Grand Ensemble gives each family an equal share (25% each). Weighting each family by 1 / error² over the runs above "
                   "would give these shares instead:")
        w = w.rename(columns={"day1-2": "Days 1–2", "day3-5": "Days 3–5", "day6+": "Day 6+"}).rename_axis(index="Family", columns=None)
        st.dataframe(w.map(lambda v: "—" if pd.isna(v) else f"{100 * v:.0f}%"), use_container_width=True)
        st.caption("Backtest (Nov 3 – Dec 4, 29 runs, each run scored with weights learned from the other runs; `research/skill_weights/analyze.py`): "
                   "skill weights cut the Grand Ensemble's CRPS from 1.25 to 1.15 °F at days 1–2 and from 1.61 to 1.49 at days 3–5, with little change at day 6+. "
                   "Also removing each family's average bias helped a little more at days 1–5. One month in one season is a short record, "
                   "so this is a preview, not a reason to switch yet.")


def generate_mock_normals():
    """Synthetic daily normals for Dev Mode (same shape as fetch_daily_normals)."""
    keys = pd.date_range("2020-01-01", "2020-12-31").strftime("%m-%d")
    return pd.DataFrame({"tmax": 72.0, "tmin": 58.0, "sd_max": 9.0, "sd_min": 8.0}, index=keys)


def generate_mock_hourly_normals():
    """Synthetic hourly normals for Dev Mode (same shape as fetch_hourly_normals)."""
    idx = pd.date_range("2021-01-01", "2021-12-31 23:00", freq="h")
    normal = 65 + 8 * np.sin((idx.hour.to_numpy() - 9) / 24 * 2 * np.pi)
    return pd.DataFrame({"normal": normal, "p10": normal - 9, "p90": normal + 9}, index=idx.strftime("%m-%dT%H"))


def generate_mock_metar_history(now_hour):
    """Synthetic hourly observations for Dev Mode (same shape as fetch_metar_history):
    mist, drizzle and a short fog spell over the last 14 hours."""
    hours = pd.date_range(now_hour - pd.Timedelta(hours=14), now_hour, freq='h')
    wx = ["", "", "-RA BR", "BR", "BR", "-DZ BR", "-DZ BR", "FG", "FG", "-DZ FG", "BR", "-DZ BR", "-RA", "-RA BR", ""]
    vis = [10, 10, 4, 2.5, 2, 1.5, 1, 0.5, 0.25, 0.125, 0.75, 3, 5, 4, 10]
    return pd.DataFrame({"wx": wx, "vis": vis, "raw": "MOCK METAR (Dev Mode)"}, index=hours)


def generate_mock_fog_domain():
    """Synthetic Fog Domain data for Dev Mode (same shape as fetch_fog_domain):
    valley fog that builds overnight on NBM and GFS grids of different texture."""
    rng = np.random.RandomState(8)
    lat = np.round(np.arange(38.0, 41.6001, 0.05), 3)
    lon = np.round(np.arange(-85.3, -80.2999, 0.05), 3)
    glon, glat = np.meshgrid(lon, lat)
    start = pd.Timestamp.now().floor('h')
    times = pd.date_range(start, periods=48, freq='h')
    valley = np.exp(-((glat - 39.2 - 0.25 * np.sin((glon + 82.5) * 3)) / 0.25) ** 2) + 0.6 * np.exp(-((glon + 81.9) / 0.25) ** 2 - ((glat - 40.3) / 0.4) ** 2)
    hours = np.arange(48)
    night = np.clip(np.sin((times.hour.to_numpy() - 20) % 24 / 12 * np.pi), 0, 1)       # 0 by day, 1 by dawn
    out = {}
    for name, noise in (("nbm", 0.15), ("gfs", 0.05)):
        fog = night[:, None, None] * (valley[None] + rng.normal(0, noise, (48,) + glat.shape))
        vis = np.clip(10 - 11 * fog, 0.05, 10)
        d = {"lat": lat.astype("float32"), "lon": lon.astype("float32"),
             "valid_min": ((times.tz_localize("UTC") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(minutes=1)).to_numpy().astype("int64"), "cycle_min": np.int64((start.tz_localize("UTC") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(minutes=1)),
             "vis_mi": vis.astype("float16"), "spread_f": np.clip(6 - 6 * fog, 0, 40).astype("float16"),
             "wind_mph": np.clip(8 - 5 * fog, 0, 30).astype("float16"), "t2m_f": (45 - 12 * fog).astype("float16"), "cloud_pct": np.clip(100 * fog, 0, 100).astype("uint8")}
        if name == "nbm":
            d["p_vis_1mi"] = np.clip(100 * fog * 0.9, 0, 100).astype("uint8")
        out[name] = d
    manifest = {"generated_utc": start.strftime("%Y-%m-%dT%H:%MZ"), "domain": {"lat_min": 38.0, "lat_max": 41.6, "lon_min": -85.3, "lon_max": -80.3, "step": 0.05},
                "models": {n: {"label": n.upper(), "cycle_utc": start.strftime("%Y-%m-%dT%H:%MZ"), "n_times": 48} for n in out}}
    return {"manifest": manifest, "models": out}


def generate_mock_domain_metars():
    """A few synthetic observations for the Dev Mode Fog Domain map."""
    rows = []
    for sid, name, la, lo in FOG_SITES:
        vis = 0.5 if sid in ("JRO", "UNI", "I40") else (2.0 if sid in ("VTA", "ZZV") else 10.0)
        rows.append({"id": sid, "lat": la, "lon": lo, "vis": vis, "wx": "FG" if vis < 1 else ("BR" if vis < 3 else ""), "time": "mock"})
    return rows


def generate_mock_drizzle_inputs():
    """Synthetic drizzle inputs for Dev Mode, shaped like fetch_drizzle_inputs():
    a saturated low layer with a subfreezing surface about 20-40 hours out (and a short one ~3 h ago)."""
    rng = np.random.RandomState(5)
    times = pd.date_range(pd.Timestamp.now().floor('h') - pd.Timedelta(hours=24), periods=HAZARD_HOURS + 48, freq='h')
    hours = np.arange(len(times)) - 24  # hours from now
    event = (((hours >= 20) & (hours <= 40)) | ((hours >= -5) & (hours <= -1))).astype(float)

    def member(skill):
        flip = rng.rand(len(times)) < skill  # chance this member agrees with the "truth" this hour
        on = np.where(flip, event, 1 - event) if skill < 1 else event
        t2 = np.where(on > 0, 29.0, 38.0) + rng.normal(0, 1, len(times))
        m = {"t2m": t2, "td2m": t2 - np.where(on > 0, 1.0, 8.0), "precip": np.where(on > 0, 0.01, 0.0), "sfc_p": np.full(len(times), 985.0)}
        for p in DRIZZLE_DET_LEVELS:
            m[f"rh{p}"] = np.where(on > 0, 97.0, 60.0) if p >= 850 else np.full(len(times), 55.0)
            m[f"t{p}"] = 29.0 - (1000 - p) * 0.02 + np.where(on > 0, 0, 3) + 0 * hours
        return m

    out = {}
    for label, _slug, is_ens in DRIZZLE_SOURCES:
        n = 25 if is_ens else 1
        skill = 0.85 if is_ens else 1.0
        out[label] = {"time": times, "members": {f"m{i:02d}": member(skill) for i in range(n)}}
    return out, []


@st.cache_data(ttl=7 * 24 * 3600)
def fetch_daily_normals(ghcn_id):
    """NCEI 1991-2020 daily normals for one station: DataFrame indexed by
    "MM-DD" with tmax, tmin (normal high/low, F) and sd_max, sd_min (standard
    deviation of the daily high/low, F). Raises on failure (never cached)."""
    res = requests.get("https://www.ncei.noaa.gov/access/services/data/v1", params={
        "dataset": "normals-daily-1991-2020", "stations": ghcn_id,
        "startDate": "2020-01-01", "endDate": "2020-12-31",  # a leap year, so 02-29 is included
        "dataTypes": "DLY-TMAX-NORMAL,DLY-TMIN-NORMAL,DLY-TMAX-STDDEV,DLY-TMIN-STDDEV",
        "format": "json", "units": "standard"}, timeout=30)
    res.raise_for_status()
    rows = res.json()
    if not rows:
        raise ValueError(f"no normals returned for {ghcn_id}")
    df = pd.DataFrame(rows).set_index("DATE")
    out = pd.DataFrame({
        "tmax": pd.to_numeric(df["DLY-TMAX-NORMAL"], errors="coerce"), "tmin": pd.to_numeric(df["DLY-TMIN-NORMAL"], errors="coerce"),
        "sd_max": pd.to_numeric(df["DLY-TMAX-STDDEV"], errors="coerce"), "sd_min": pd.to_numeric(df["DLY-TMIN-STDDEV"], errors="coerce"),
    })
    if out.isna().all().any():
        raise ValueError("normals are missing a field")
    return out.sort_index().ffill().bfill()


def normal_daily(normals, dates):
    """Normal high/low and their standard deviations for ISO date strings:
    (tmax, tmin, sd_max, sd_min) arrays."""
    rows = normals.reindex([pd.to_datetime(d).strftime("%m-%d") for d in dates])
    return rows["tmax"].to_numpy(), rows["tmin"].to_numpy(), rows["sd_max"].to_numpy(), rows["sd_min"].to_numpy()


@st.cache_data(ttl=7 * 24 * 3600)
def fetch_hourly_normals(ghcn_id):
    """NCEI 1991-2020 hourly temperature normals for one station: DataFrame
    indexed by "MM-DDTHH" with normal, p10 and p90 (the 10th and 90th
    percentile of the hour's temperature, F). NCEI publishes no standard
    deviation by hour. 365 days (no Feb 29). Raises on failure."""
    res = requests.get("https://www.ncei.noaa.gov/access/services/data/v1", params={
        "dataset": "normals-hourly-1991-2020", "stations": ghcn_id,
        "startDate": "2020-01-01T00:00:00", "endDate": "2020-12-31T23:00:00",
        "dataTypes": "HLY-TEMP-NORMAL,HLY-TEMP-10PCTL,HLY-TEMP-90PCTL",
        "format": "json", "units": "standard"}, timeout=60)
    res.raise_for_status()
    rows = res.json()
    if not rows:
        raise ValueError(f"no hourly normals returned for {ghcn_id}")
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "normal": pd.to_numeric(df["HLY-TEMP-NORMAL"], errors="coerce").to_numpy(),
        "p10": pd.to_numeric(df["HLY-TEMP-10PCTL"], errors="coerce").to_numpy(),
        "p90": pd.to_numeric(df["HLY-TEMP-90PCTL"], errors="coerce").to_numpy(),
    }, index=df["DATE"].str[:-6].to_numpy())  # "11-18T15:00:00" -> "11-18T15"
    if out["normal"].isna().all():
        raise ValueError("hourly normals are missing temperatures")
    return out.sort_index()


def normal_hourly(normals_hourly, times):
    """Hourly normal and 10th/90th percentile at station-local `times`:
    (normal, p10, p90) arrays. Feb 29 uses Feb 28's values."""
    keys = [t.replace(day=28).strftime("%m-%dT%H") if (t.month == 2 and t.day == 29) else t.strftime("%m-%dT%H")
            for t in pd.DatetimeIndex(times)]
    rows = normals_hourly.reindex(keys)
    return rows["normal"].to_numpy(), rows["p10"].to_numpy(), rows["p90"].to_numpy()


def departure_chips_html(labels, values, normal, sigma):
    """Row of faint chips: temperature, departure in degrees and in standard
    deviations (orange warmer, blue colder, deeper = bigger departure)."""
    cells = []
    for lab, v, n, sd in zip(labels, values, normal, sigma):
        if np.isnan(v) or np.isnan(n) or not sd:
            cells.append(f"<div style='flex:1;text-align:center;padding:6px 2px;font-size:13px;opacity:.5'><b>{lab}</b><br>—</div>")
            continue
        z = (v - n) / sd
        alpha = min(abs(z) / 2, 1) * 0.5 + 0.08
        rgb = "213,94,0" if z > 0 else "0,114,178"  # Okabe-Ito vermilion / blue
        cells.append(
            f"<div style='flex:1;text-align:center;border-radius:6px;padding:6px 2px;font-size:13px;line-height:1.35;"
            f"background:rgba({rgb},{alpha:.2f})'><b>{lab}</b><br>{v:.0f}°F<br><span style='font-size:12px;opacity:.85'>{v - n:+.0f}° · {z:+.1f}σ</span></div>")
    return "<div style='display:flex;gap:6px;margin:2px 0 6px'>" + "".join(cells) + "</div>"


def visibility_to_miles(values, unit):
    """Open-Meteo visibility (meters by default, feet with imperial units) in miles."""
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    return arr / 5280.0 if unit in ("ft", "feet") else arr / 1609.344


def _fog_request(url, params):
    # One retry after a short pause on a timeout or a 502/503/504 (Open-Meteo
    # throws these now and then, especially on the heavier pressure-level requests).
    for attempt in range(3):
        try:
            res = requests.get(url, params=params, timeout=20)
            if res.status_code in (502, 503, 504) and attempt < 2:
                time.sleep(2 + 2 * attempt)
                continue
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 + 2 * attempt)
    check_open_meteo(res)
    data = res.json()
    return data["hourly"], data.get("hourly_units", {})


FOG_DET_MODELS = {"GFS Operational": "gfs_seamless", "NBM Operational": "ncep_nbm_conus", "ECMWF Operational": "ecmwf_ifs025"}


@st.cache_data(ttl=3600)
def _fetch_fog_det_cached(lat, lon):
    hourly, units = _fog_request("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "hourly": "visibility,cloud_cover_low,is_day",
        "models": ",".join(FOG_DET_MODELS.values()), "timezone": "auto", "past_days": 1, "forecast_days": 4
    })
    times = pd.to_datetime(hourly["time"])
    vis, low_cloud = pd.DataFrame({"time": times}), pd.DataFrame({"time": times})
    is_day = None
    for name, slug in FOG_DET_MODELS.items():
        key = f"visibility_{slug}"
        if key in hourly and any(v is not None for v in hourly[key]):
            vis[name] = visibility_to_miles(hourly[key], units.get(key))
        key = f"cloud_cover_low_{slug}"
        if key in hourly and any(v is not None for v in hourly[key]):
            low_cloud[name] = pd.to_numeric(hourly[key], errors="coerce")
        key = f"is_day_{slug}"
        if is_day is None and key in hourly and any(v is not None for v in hourly[key]):
            is_day = pd.DataFrame({"time": times, "is_day": pd.to_numeric(hourly[key], errors="coerce")})
    return {"vis": vis, "low_cloud": low_cloud, "is_day": is_day}


@st.cache_data(ttl=3600)
def _fetch_fog_rrfs_cached(lat, lon):
    hourly, units = _fog_request("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "hourly": "visibility", "models": RRFS_SLUG,
        "timezone": "auto", "past_days": 1, "forecast_days": 4
    })
    if not any(v is not None for v in hourly.get("visibility", [])):
        raise ValueError("no RRFS visibility for this location")
    return {"vis": pd.DataFrame({"time": pd.to_datetime(hourly["time"]),
                                 "RRFS": visibility_to_miles(hourly["visibility"], units.get("visibility"))})}


@st.cache_data(ttl=3600)
def _fetch_fog_gefs_cached(lat, lon):
    hourly, units = _fog_request("https://ensemble-api.open-meteo.com/v1/ensemble", {
        "latitude": lat, "longitude": lon, "hourly": "visibility", "models": "gfs_seamless",
        "timezone": "auto", "past_days": 1, "forecast_days": 4
    })
    vis = pd.DataFrame({"time": pd.to_datetime(hourly["time"])})
    for k, v in hourly.items():
        if k == "visibility" or k.startswith("visibility_member"):
            if any(x is not None for x in v):
                vis[k[len("visibility_"):] if k != "visibility" else "control"] = visibility_to_miles(v, units.get(k))
    if len(vis.columns) == 1:
        raise ValueError("no GEFS member visibility for this location")
    return {"vis": vis}


def fetch_fog_inputs(lat, lon):
    """Visibility (miles), low cloud and day/night for the Hazards tab:
    {"deterministic": {...}, "RRFS": {...}, "GEFS": {...}}, plus a list of
    errors for sources that failed. Each source is its own request (RRFS can
    fail without affecting the others) and failures are never cached."""
    data, errors = {}, []
    for name, fetch in (("deterministic", _fetch_fog_det_cached), ("RRFS", _fetch_fog_rrfs_cached),
                        ("GEFS", _fetch_fog_gefs_cached)):
        try:
            data[name] = fetch(lat, lon)
        except Exception as e:
            errors.append(f"{name}: {e}")
    return data, errors

@st.cache_data(ttl=3600)
def _fetch_drizzle_source_cached(lat, lon, slug, ensemble):
    """One model's low-level profile for the drizzle/freezing-drizzle tabs:
    {"time": DatetimeIndex, "members": {id: {"t2m", "td2m", "precip", "sfc_p", "t<p>", "rh<p>": array}}}.
    Temperatures in F, precipitation in inches/hr. One request per source so
    one failure doesn't take the others down; failures are never cached."""
    t_levels = DRIZZLE_ENS_T_LEVELS if ensemble else DRIZZLE_DET_LEVELS
    rh_levels = DRIZZLE_ENS_RH_LEVELS if ensemble else DRIZZLE_DET_LEVELS
    names = ["temperature_2m", "dew_point_2m", "precipitation", "surface_pressure"] \
        + [f"temperature_{p}hPa" for p in t_levels] + [f"relative_humidity_{p}hPa" for p in rh_levels]
    url = "https://ensemble-api.open-meteo.com/v1/ensemble" if ensemble else "https://api.open-meteo.com/v1/forecast"
    hourly, _units = _fog_request(url, {
        "latitude": lat, "longitude": lon, "hourly": ",".join(names), "models": slug,
        "temperature_unit": "fahrenheit", "precipitation_unit": "inch", "timezone": "auto", "past_days": 1, "forecast_days": 4
    })
    # Single-model responses use bare names; ensemble members add "_memberNN".
    suffixes = [k[len("temperature_2m"):] for k in hourly if k == "temperature_2m" or k.startswith("temperature_2m_member")]
    members = {}
    for sfx in suffixes:
        def arr(name):
            vals = hourly.get(f"{name}{sfx}")
            return None if vals is None else pd.to_numeric(pd.Series(vals), errors="coerce").to_numpy(dtype=float)
        m = {"t2m": arr("temperature_2m"), "td2m": arr("dew_point_2m"), "precip": arr("precipitation"), "sfc_p": arr("surface_pressure")}
        for p in t_levels:
            m[f"t{p}"] = arr(f"temperature_{p}hPa")
        for p in rh_levels:
            m[f"rh{p}"] = arr(f"relative_humidity_{p}hPa")
        m = {k: v for k, v in m.items() if v is not None and not np.isnan(v).all()}
        if "t2m" in m and any(k.startswith("rh") for k in m):
            members[sfx.lstrip("_") or "control"] = m
    if not members:
        raise ValueError("no low-level humidity data for this location")
    return {"time": pd.to_datetime(hourly["time"]), "members": members}


def fetch_drizzle_inputs(lat, lon):
    """Low-level profiles for every source in DRIZZLE_SOURCES: ({label: source}, errors)."""
    data, errors = {}, []
    for label, slug, ensemble in DRIZZLE_SOURCES:
        try:
            data[label] = _fetch_drizzle_source_cached(lat, lon, slug, ensemble)
        except Exception as e:
            errors.append(f"{label}: {e}")
    return data, errors


# ==============================================================================
# SNOWFALL: 10:1, KUCHERA AND COBB RATIOS
# ==============================================================================

def kuchera_slr(tmax_k):
    """Kuchera snow-to-liquid ratio from the warmest temperature (K) in the
    surface-to-500 mb column. Floored at 0 for very warm columns."""
    slr = np.where(tmax_k > 271.16, 12 + 2 * (271.16 - tmax_k), 12 + (271.16 - tmax_k))
    return np.clip(slr, 0, None)


def rh_wrt_ice(rh_water, t_c):
    """Converts relative humidity over water (%) to over ice below 0 °C, using
    Magnus-type saturation vapor pressures."""
    es_water = 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))
    es_ice = 6.112 * np.exp(22.46 * t_c / (t_c + 272.62))
    return np.where(t_c < 0, rh_water * es_water / es_ice, rh_water)


def cobb_slr(profiles, sfc_p):
    """Cobb & Waldstreicher (2005) snow ratio per hour.

    profiles maps pressure (hPa) -> (temp °C, RH %, vertical velocity, height m)
    arrays for the levels a model returned. The column is resampled to
    COBB_SLICE_HPA slices (linear in log-pressure); slices below ground are
    dropped. Cloudy slices (RH w.r.t. ice >= 90%) with rising air get weight
    w * (w / w_max)^2 * thickness, and the ratio is the weighted average of
    each slice's ratio from the temperature curve. The weights are normalized,
    so vertical velocity units cancel; only its sign (positive up) matters.

    Returns an array of ratios, NaN where no slice is cloudy and rising."""
    known = sorted(profiles, reverse=True)  # surface-most level first
    x_known = -np.log(np.array(known, dtype=float))
    grid_p = np.arange(known[0], known[-1] - 1, -COBB_SLICE_HPA, dtype=float)
    x_grid = -np.log(grid_p)
    idx = np.clip(np.searchsorted(x_known, x_grid, side="right") - 1, 0, len(known) - 2)
    frac = ((x_grid - x_known[idx]) / (x_known[idx + 1] - x_known[idx]))[:, None]

    def to_grid(field):
        stack = np.vstack([profiles[p][field] for p in known])
        return stack[idx] * (1 - frac) + stack[idx + 1] * frac

    t, rh, w, z = (to_grid(i) for i in range(4))
    t_mid, rh_mid, w_mid = ((a[:-1] + a[1:]) / 2 for a in (t, rh, w))
    thickness = z[1:] - z[:-1]
    above_ground = ~(grid_p[:-1, None] > sfc_p[None, :]) if sfc_p is not None else True
    with np.errstate(invalid="ignore"):
        cloudy = above_ground & (rh_wrt_ice(rh_mid, t_mid) >= 90) & (w_mid > 0) & (thickness > 0)
    w_cloudy = np.where(cloudy, w_mid, 0.0)
    w_max = w_cloudy.max(axis=0)
    weight = np.where(cloudy, w_cloudy * (w_cloudy / np.where(w_max > 0, w_max, 1.0)) ** 2 * thickness, 0.0)
    slice_sr = np.where(cloudy, np.interp(np.nan_to_num(t_mid), COBB_SR_TEMPS_C, COBB_SR_VALUES), 0.0)
    total = weight.sum(axis=0)
    return np.where(total > 0, (slice_sr * weight).sum(axis=0) / np.where(total > 0, total, 1.0), np.nan)


def compute_snowfall(get_param):
    """Derives hourly snowfall (in) for one model run or ensemble member.

    get_param(name) returns that Open-Meteo hourly series (a list, °F for
    temperatures) or None. Open-Meteo's `snowfall` is the model's frozen
    liquid equivalent x 7 (checked live: 0.7 cm per mm in all-snow hours), so
    dividing by 7 recovers the liquid equivalent; the model still decides rain
    vs. snow, we only replace the ratio.

    Returns {var_key: array} for whichever of SNOW_DERIVED_VARS this model can
    support. Kuchera needs at least one pressure-level temperature; Cobb needs
    at least two levels with temperature, RH, vertical velocity and height.
    Models without those are left out rather than approximated. Hours with
    snow but no cloudy, rising layer have no Cobb ratio, so those hours fall
    back to Kuchera (or 10:1 without upper-air temperatures)."""
    def series(name):
        values = get_param(name)
        if values is None:
            return None
        arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
        return None if np.isnan(arr).all() else arr

    snow_api = series("snowfall")
    if snow_api is None:
        return {}
    swe = snow_api / 7.0
    derived = {k: swe * r for k, r in SNOW_FIXED_RATIOS.items()}

    sfc_p = series("surface_pressure")
    f_to_c = lambda f: (f - 32) * 5 / 9
    temps_c = {p: f_to_c(t) for p in SNOW_PRESSURE_LEVELS if (t := series(f"temperature_{p}hPa")) is not None}

    # Kuchera: warmest temperature from the surface to 500 mb, ignoring levels
    # that are below ground at this station.
    kuchera = None
    column = [np.where(sfc_p < p, np.nan, t) if sfc_p is not None else t
              for p, t in temps_c.items() if p >= KUCHERA_TOP_HPA]
    if any(not np.isnan(t).all() for t in column):
        t2m = series("temperature_2m")
        if t2m is not None:
            column.append(f_to_c(t2m))
        tmax_c = column[0]
        for t in column[1:]:
            tmax_c = np.fmax(tmax_c, t)  # NaN-skipping max across the column
        kuchera = kuchera_slr(tmax_c + 273.15)
        derived["snowfall_kuchera"] = swe * kuchera

    # Cobb: full profiles of temperature, RH, vertical velocity and height.
    profiles = {}
    for p, t in temps_c.items():
        rh, w, z = (series(f"{var}_{p}hPa") for var in ("relative_humidity", "vertical_velocity", "geopotential_height"))
        if rh is not None and w is not None and z is not None:
            profiles[p] = (t, rh, w, z)
    if len(profiles) >= 2:
        cobb = cobb_slr(profiles, sfc_p)
        fallback = kuchera if kuchera is not None else np.full_like(swe, 10.0)
        derived["snowfall_cobb"] = swe * np.where(np.isnan(cobb), fallback, cobb)

    # No snow is no snow, whatever the temperatures say.
    return {k: np.where(swe == 0, 0.0, v) for k, v in derived.items()}

# ==============================================================================
# LAYER 2 & 3: PROCESSING & GRAND ENSEMBLE BUILDER
# ==============================================================================

ENS_FAMILIES = [n for n in ENS_ORDER if n != "Grand Ensemble"]


def grand_family_of(col):
    """Model family of a Grand Ensemble member column ("GEFS_member07" -> "GEFS")."""
    return next((n for n in ENS_FAMILIES if col.startswith(f"{n}_")), col)


# Optional skill weighting of the Grand Ensemble's family shares (temperature only; set per run from the sidebar toggle).
# shares: {lead bucket: {family: share}}; ref: the forecast's reference "now" (naive station-local) that lead times count from.
SKILL_STATE = {"shares": None, "ref": None}
SKILL_BUCKET_EDGES_H = (48, 120)   # day 1-2, day 3-5, day 6+ (same buckets as the archive scores)


def skill_bucket(hours):
    return "day1-2" if hours < SKILL_BUCKET_EDGES_H[0] else ("day3-5" if hours < SKILL_BUCKET_EDGES_H[1] else "day6+")


def equal_share_weights(values, families, row_hours=None):
    """Member weights for the Grand Ensemble: every model family present in a
    row gets an equal share, split evenly across its non-missing members, so a
    64-member family doesn't outvote a 31-member one. values is a (rows,
    members) array; families gives each column's family. Missing values get
    weight 0, and a family with no data in a row drops out of that row.
    With skill weighting on (SKILL_STATE) and row_hours (each row's lead time in
    hours) given, the family shares follow the skill shares for that lead bucket
    instead of being equal, renormalized over the families present."""
    values = np.asarray(values, dtype=float)
    valid = ~np.isnan(values)
    fams = list(dict.fromkeys(families))
    fam_idx = np.array([fams.index(f) for f in families])
    counts = np.stack([valid[:, fam_idx == i].sum(axis=1) for i in range(len(fams))], axis=1)
    per_member = np.where(counts > 0, 1.0 / np.maximum(counts, 1), 0.0)
    n_present = np.maximum((counts > 0).sum(axis=1), 1)
    shares = SKILL_STATE["shares"]
    if shares is not None and row_hours is not None:
        fam_share = np.ones(counts.shape)
        for r, h in enumerate(np.asarray(row_hours, dtype=float)):
            s = shares.get(skill_bucket(h if np.isfinite(h) else 0.0), {})
            fam_share[r] = [s.get(f, 0.0) for f in fams]
        fam_share = fam_share * (counts > 0)
        total = fam_share.sum(axis=1, keepdims=True)
        fam_share = np.where(total > 0, fam_share / np.where(total > 0, total, 1), (counts > 0) / n_present[:, None])
        return valid * per_member[:, fam_idx] * fam_share[:, fam_idx]
    return valid * per_member[:, fam_idx] / n_present[:, None]


def row_lead_hours(df):
    """Lead time in hours for each row of a member frame (a 'time' column, or a date-like index for daily frames,
    taken at local noon), counted from SKILL_STATE["ref"]. None when skill weighting is off or the rows aren't dated."""
    if SKILL_STATE["shares"] is None or SKILL_STATE["ref"] is None:
        return None
    try:
        t = pd.to_datetime(df["time"]) if "time" in df.columns else pd.to_datetime(pd.Index(df.index)) + pd.Timedelta(hours=12)
        return ((pd.Series(np.asarray(t)) - SKILL_STATE["ref"]).dt.total_seconds() / 3600).to_numpy()
    except Exception:
        return None


def weighted_quantile_rows(values, weights, q):
    """Row-wise weighted quantile (midpoint-CDF interpolation; with equal
    weights the median matches the ordinary median). NaN where a row has no
    weight."""
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape[0], np.nan)
    for i in range(values.shape[0]):
        keep = weights[i] > 0
        if not keep.any():
            continue
        order = np.argsort(values[i, keep])
        v, w = values[i, keep][order], weights[i, keep][order]
        cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
        out[i] = np.interp(q, cdf, v)
    return out


def grand_stats(df_members, quantiles=(0.25, 0.5, 0.75)):
    """Equal-share weighted quantiles and mean of Grand Ensemble member
    columns (rows = hours or days). Returns {q: array, "mean": array}."""
    cols = [c for c in df_members.columns if c not in ('time', 'date')]
    values = df_members[cols].to_numpy(dtype=float)
    weights = equal_share_weights(values, [grand_family_of(c) for c in cols], row_hours=row_lead_hours(df_members))
    stats = {q: weighted_quantile_rows(values, weights, q) for q in quantiles}
    total = weights.sum(axis=1)
    stats["mean"] = np.where(total > 0, np.nansum(values * weights, axis=1) / np.where(total > 0, total, 1), np.nan)
    return stats


def grand_box_stats(df_daily):
    """Precomputed Plotly box stats for the Grand Ensemble (weighted
    quartiles, whiskers at the most extreme members within 1.5 IQR)."""
    stats = grand_stats(df_daily)
    q1, med, q3 = stats[0.25], stats[0.5], stats[0.75]
    iqr = q3 - q1
    values = df_daily.to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        lo = np.where(values >= (q1 - 1.5 * iqr)[:, None], values, np.inf).min(axis=1)
        hi = np.where(values <= (q3 + 1.5 * iqr)[:, None], values, -np.inf).max(axis=1)
    return dict(q1=q1, median=med, q3=q3,
                lowerfence=np.where(np.isfinite(lo), lo, np.nan), upperfence=np.where(np.isfinite(hi), hi, np.nan))


def snow_method_spread(dict_ens_all, method_keys=SNOW_DERIVED_VARS):
    """Cumulative Grand Ensemble median snowfall (in) per ratio method, for the method-spread panel.
    Returns (times, {label: array}); methods no model could support are left out."""
    out, times = {}, None
    for key in method_keys:
        per_model = dict_ens_all.get(key)
        if not per_model:
            continue
        frames = [df.rename(columns={c: f"{name}_{c}" for c in df.columns if c != 'time'}).set_index('time')
                  for name, df in per_model.items() if name != "Grand Ensemble"]
        if not frames:
            continue
        pooled = pd.concat(frames, axis=1)
        median = np.nan_to_num(grand_stats(pooled.reset_index())[0.5])
        out[SNOW_METHOD_LABELS[key]] = np.cumsum(median)
        times = pooled.index
    return times, out


def process_ensemble_data(dict_ens, df_det, selected_var_key="temperature_2m"):
    all_member_dfs = []
    for model_name, df_m in dict_ens.items():
        cols_to_rename = {c: f"{model_name}_{c}" for c in df_m.columns if c != 'time'}
        df_renamed = df_m.rename(columns=cols_to_rename).set_index('time')
        all_member_dfs.append(df_renamed)
        
    if all_member_dfs:
        df_grand = pd.concat(all_member_dfs, axis=1).reset_index()
        dict_ens["Grand Ensemble"] = df_grand

    hourly_summaries = {}
    for name in ENS_ORDER:
        if name in dict_ens:
            df = dict_ens[name]
            member_cols = [c for c in df.columns if c != 'time']
            df_summary = pd.DataFrame({'time': df['time']})
            if name == "Grand Ensemble":
                stats = grand_stats(df)
                df_summary['median'], df_summary['mean'] = stats[0.5], stats["mean"]
                df_summary['q25'], df_summary['q75'] = stats[0.25], stats[0.75]
            else:
                df_summary['median'] = df[member_cols].median(axis=1)
                df_summary['mean'] = df[member_cols].mean(axis=1)
                df_summary['q25'] = df[member_cols].quantile(0.25, axis=1)
                df_summary['q75'] = df[member_cols].quantile(0.75, axis=1)
            hourly_summaries[name] = df_summary

    daily_ens_highs = {}
    daily_ens_lows = {}

    daily_det_highs = pd.DataFrame()
    daily_det_lows = pd.DataFrame()

    daily_agg = WEATHER_VARS[selected_var_key].get("daily_agg")
    if daily_agg is not None:
        # A "max" aggregation implies a two-sided daily range (e.g. daily
        # high/low temperature), so also compute the complementary "min"
        # for the lows.
        compute_lows = daily_agg == "max"

        df_det_daily = df_det.copy()
        if not df_det_daily.empty and 'time' in df_det_daily.columns:
            df_det_daily['date'] = df_det_daily['time'].dt.strftime('%Y-%m-%d')
            det_cols = [c for c in df_det.columns if c != 'time']

            for name in ENS_ORDER:
                if name in dict_ens:
                    df = dict_ens[name]
                    member_cols = [c for c in df.columns if c != 'time']
                    df_daily = df.copy()
                    df_daily['date'] = df_daily['time'].dt.strftime('%Y-%m-%d')
                    grouped = df_daily.groupby('date')[member_cols]
                    daily_ens_highs[name] = getattr(grouped, daily_agg)()
                    if compute_lows:
                        daily_ens_lows[name] = grouped.min()

            det_grouped = df_det_daily.groupby('date')[det_cols]
            # A model that stops mid-day (RRFS at 84 h, or anyone's last
            # partial day) would give a bogus daily high/low/total, so
            # require most of the day's hours.
            enough_hours = det_grouped.count() >= MIN_HOURS_FOR_DAILY
            daily_det_highs = getattr(det_grouped, daily_agg)().where(enough_hours)
            if compute_lows:
                daily_det_lows = det_grouped.min().where(enough_hours)
    # else: this variable has no daily_agg configured (e.g. dew point) --
    # it only gets the hourly line chart, so daily aggregates stay empty.

    return hourly_summaries, daily_ens_highs, daily_ens_lows, daily_det_highs, daily_det_lows


def get_value_at_time(df, column, target_time):
    """Nearest-hour lookup for a single deterministic model column. Returns
    (value, matched_time) or (None, None) if missing or farther than
    VERIFICATION_MAX_GAP from target_time."""
    if df is None or df.empty or column not in df.columns or 'time' not in df.columns:
        return None, None
    idx = (df['time'] - target_time).abs().idxmin()
    matched_time = df.loc[idx, 'time']
    if abs(matched_time - target_time) > VERIFICATION_MAX_GAP:
        return None, None
    value = df.loc[idx, column]
    if pd.isna(value):
        return None, None
    return value, matched_time


def get_grand_ensemble_median_at_time(dict_ens_var, target_time):
    """Pools every ensemble member column across all model families for one
    variable's dict_ens[var_key] dict and returns the Grand Ensemble median
    (equal share per family, see equal_share_weights) at the nearest hour to
    target_time. Each model family finds its own nearest
    row independently (simpler than process_ensemble_data's shared-index
    concat approach above, since we only need one pooled number here, not
    a column-addressable DataFrame). Returns (median_value, matched_time)
    or (None, None).
    """
    pooled_values, pooled_families = [], []
    matched_time = None
    for family, df_m in dict_ens_var.items():
        if df_m is None or df_m.empty or 'time' not in df_m.columns:
            continue
        member_cols = [c for c in df_m.columns if c != 'time']
        if not member_cols:
            continue
        idx = (df_m['time'] - target_time).abs().idxmin()
        row_time = df_m.loc[idx, 'time']
        if abs(row_time - target_time) > VERIFICATION_MAX_GAP:
            continue
        if matched_time is None:
            matched_time = row_time
        row_vals = [v for v in df_m.loc[idx, member_cols].tolist() if pd.notna(v)]
        if row_vals:
            pooled_values.extend(row_vals)
            pooled_families.extend([family] * len(row_vals))

    if not pooled_values:
        return None, None
    values = np.array([pooled_values], dtype=float)
    hours = [(target_time - SKILL_STATE['ref']).total_seconds() / 3600] if SKILL_STATE['ref'] is not None else None
    weights = equal_share_weights(values, pooled_families, row_hours=hours)
    return float(weighted_quantile_rows(values, weights, 0.5)[0]), matched_time


def build_hourly_grid(df_det, hourly_summaries, start_time, hours=48):
    """Rows = models (deterministic first, then ensemble medians in ENS_ORDER),
    columns = `hours` consecutive hours starting at start_time (naive
    station-local, floored to the hour). Models with no data in the window are
    skipped. Returns a DataFrame indexed by model name with a time-labelled
    column per hour, or an empty DataFrame if nothing falls in the window."""
    series = {}
    for det_col in [c for c in df_det.columns if c != 'time']:
        series[det_col] = pd.Series(
            df_det[det_col].values, index=df_det['time'].dt.floor('h')
        )
    for ens_name in ENS_ORDER:
        if ens_name in hourly_summaries:
            df_sum = hourly_summaries[ens_name]
            series[ens_name] = pd.Series(
                df_sum['median'].values, index=df_sum['time'].dt.floor('h')
            )

    window = pd.date_range(start=start_time, periods=hours, freq='h')
    rows = {}
    for name, s in series.items():
        s = s[~s.index.duplicated(keep='first')].reindex(window)
        if s.notna().any():
            rows[name] = s
    return pd.DataFrame(rows).T


def station_now_local(dev_mode, utc_offset_seconds):
    """"Now" in the station's local time (API timestamps are naive local;
    Dev Mode's mock data uses this machine's clock)."""
    if dev_mode:
        return pd.Timestamp(datetime.now())
    return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)) + pd.Timedelta(seconds=utc_offset_seconds)


def clock_label(t):
    """6 AM -> "6a", 12 PM -> "12p" (compact block labels for the accumulation tab)."""
    return f"{(t.hour % 12) or 12}{'a' if t.hour < 12 else 'p'}"


def accumulation_blocks(df, start, window_h, n_blocks):
    """Per-block totals from an hourly frame (time + value columns). Hourly precipitation/snowfall at a timestamp
    is the amount that fell in the hour *ending* then, so block k covers stamps in (start + k*window, start + (k+1)*window].
    A block is NaN for a column unless every hour of it has data. Returns (block starts, DataFrame blocks x columns)."""
    cols = [c for c in df.columns if c != 'time']
    starts = [start + pd.Timedelta(hours=window_h * k) for k in range(n_blocks)]
    rows = []
    for s in starts:
        m = (df['time'] > s) & (df['time'] <= s + pd.Timedelta(hours=window_h))
        part = df.loc[m, cols]
        rows.append(part.sum(axis=0, min_count=1).where(part.notna().sum(axis=0) >= window_h))
    return starts, pd.DataFrame(rows, columns=cols).reset_index(drop=True)


def running_total(df, start):
    """Running total since start (same hour-ending convention); NaN where a column has no data."""
    cols = [c for c in df.columns if c != 'time']
    vals = df.loc[df['time'] > start, cols]
    out = vals.cumsum(skipna=True).where(vals.notna())
    return df.loc[df['time'] > start, 'time'].reset_index(drop=True), out.reset_index(drop=True)


def block_label(s, window_h):
    """"Mon 6a–12p" (adds the end day when a block crosses midnight)."""
    e = s + pd.Timedelta(hours=window_h)
    return f"{s:%a} {clock_label(s)}–{(e.strftime('%a ') if e.date() != s.date() else '')}{clock_label(e)}"


def block_total_table(df_det, dict_ens_all, start, window_h, n_blocks):
    """Block totals per model for the Hourly Grid: deterministic models, the median of each ensemble family's member
    totals and the Grand Ensemble (equal-share weighted) median. Returns a DataFrame, models x block labels."""
    starts, det_blocks = accumulation_blocks(df_det, start, window_h, n_blocks)
    rows = {c: det_blocks[c].to_numpy() for c in det_blocks.columns}
    for name in ENS_ORDER:
        if name != "Grand Ensemble" and name in dict_ens_all:
            rows[name] = accumulation_blocks(dict_ens_all[name], start, window_h, n_blocks)[1].median(axis=1).to_numpy()
    if "Grand Ensemble" in dict_ens_all:
        rows["Grand Ensemble"] = grand_stats(accumulation_blocks(dict_ens_all["Grand Ensemble"], start, window_h, n_blocks)[1])[0.5]
    return pd.DataFrame(rows, index=[block_label(s, window_h) for s in starts]).T.astype(float)


def block_exceedance(blocks, thresholds):
    """Grand Ensemble chance (%) per block of reaching each threshold: equal-share weighted share of members at or above it."""
    cols = list(blocks.columns)
    values = blocks.to_numpy(dtype=float)
    w = equal_share_weights(values, [grand_family_of(c) for c in cols])
    total = w.sum(axis=1)
    return {t: np.where(total > 0, 100 * (w * (np.nan_to_num(values, nan=-1) >= t)).sum(axis=1) / np.where(total > 0, total, 1), np.nan)
            for t in thresholds}


def run_forecast_value(df_runs, target_day, run_day, today, how):
    """One run's temperature forecast for a target day, from Previous Runs
    data (see fetch_previous_runs). The run made on run_day is read from
    column n{days between run and target}. how is "max" (daily high), "min"
    (daily low) or an int local hour. NaN outside 0..PREVIOUS_RUN_DAYS days,
    for future runs, or where data is missing."""
    n = (target_day - run_day).days
    col = f"n{n}"
    if n < 0 or n > PREVIOUS_RUN_DAYS or run_day > today or col not in df_runs.columns:
        return np.nan
    in_day = (df_runs['time'] >= target_day) & (df_runs['time'] < target_day + pd.Timedelta(days=1))
    values = df_runs.loc[in_day, ['time', col]].dropna()
    if values.empty:
        return np.nan
    if how == "max":
        return values[col].max()
    if how == "min":
        return values[col].min()
    at_hour = values.loc[values['time'].dt.hour == how, col]
    return at_hour.mean() if not at_hour.empty else np.nan


def parse_visibility_mi(v):
    """Statute miles from aviationweather.gov's visib value: a number, or text
    such as "10+", "1 1/2", "1/4" or "M1/4" (less than 1/4: counted as 1/4)."""
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    text = str(v).strip().lstrip("MP").rstrip("+")
    try:
        total = 0.0
        for part in text.split():
            if "/" in part:
                num, den = part.split("/")
                total += float(num) / float(den)
            else:
                total += float(part)
        return total
    except ValueError:
        return np.nan


@st.cache_data(ttl=600)
def _fetch_metar_history_cached(code, hours):
    res = requests.get("https://aviationweather.gov/api/data/metar",
                       params={"ids": code, "format": "json", "hours": hours}, timeout=15)
    res.raise_for_status()
    data = res.json()
    if not isinstance(data, list) or not data:
        raise ValueError("no recent observations")
    return data


def fetch_metar_history(code, utc_offset_seconds, hours=HAZARD_PAST_HOURS + 6):
    """Recent METARs/SPECIs for a station, one row per station-local hour:
    (DataFrame indexed by hour with wx (present weather), vis (statute miles,
    lowest report in the hour) and raw (latest report), error). Reports are
    placed by their report time, so a routine :51 ob belongs to the next hour,
    as in the hourly METAR convention. Failures return (None, message)."""
    try:
        data = _fetch_metar_history_cached(code.strip().upper(), hours)
        rows = []
        for ob in data:
            if ob.get("reportTime"):
                t = pd.to_datetime(ob["reportTime"], utc=True).tz_localize(None)
            elif ob.get("obsTime") is not None:
                t = pd.to_datetime(ob["obsTime"], unit="s")
            else:
                continue
            rows.append((t + pd.Timedelta(seconds=utc_offset_seconds), (ob.get("wxString") or "").strip(),
                         parse_visibility_mi(ob.get("visib")), ob.get("rawOb") or ""))
        rows.sort(key=lambda r: r[0])
        by_hour = {}
        for t, wx, vis, raw in rows:
            h = t.floor("h")
            cur = by_hour.setdefault(h, {"wx": [], "vis": np.nan, "raw": ""})
            cur["wx"] += [w for w in wx.split() if w not in cur["wx"]]
            cur["vis"] = vis if np.isnan(cur["vis"]) else (cur["vis"] if np.isnan(vis) else min(cur["vis"], vis))
            cur["raw"] = raw
        if not by_hour:
            raise ValueError("no usable observations")
        return pd.DataFrame({h: {"wx": " ".join(v["wx"]), "vis": v["vis"], "raw": v["raw"]} for h, v in by_hour.items()}).T.sort_index(), None
    except Exception as e:
        return None, str(e)


def observed_level(kind, wx, vis_mi):
    """Level of one observed hour on the tab's scale. Fog uses the same
    visibility tiers as the forecast rows (<= 1/4 mi dense, <= 1 mi fog,
    < 3 mi mist); drizzle / freezing drizzle: 2 = reported (DZ / FZDZ),
    1 = other weather reported, 0 = none."""
    if kind == "fog":
        if vis_mi is None or np.isnan(vis_mi):
            return 0.0
        return float(4 if vis_mi <= FOG_TIERS["dense_mi"] else 3 if vis_mi <= FOG_TIERS["fog_mi"]
                     else 1 if vis_mi < FOG_TIERS["mist_mi"] else 0)
    tokens = wx.split()
    target = "FZDZ" if kind == "fzdz" else "DZ"
    if any(target in t for t in tokens):
        return 2.0
    return 1.0 if tokens else 0.0


def build_observed_row(kind, window, anchor, obs):
    """The Observed (METAR) row for every column up to and including the
    anchor hour: {"x", "z", "text", "hover"}. z = -1 where no observation
    exists for that hour."""
    codes = ("FZDZ", "DZ", "FZRA", "SN", "RA", "PL", "FG", "BR", "HZ")
    out = {"x": [], "z": [], "text": [], "hover": []}
    for t in [t for t in window if t <= anchor]:
        out["x"].append(t)
        if obs is not None and t in obs.index:
            r = obs.loc[t]
            vis = r["vis"]
            out["z"].append(observed_level(kind, r["wx"], vis))
            out["text"].append(next((c for c in codes if any(c in tok for tok in r["wx"].split())), ""))
            vis_txt = "—" if vis is None or np.isnan(vis) else (f"{vis:g}+" if vis >= 10 else f"{vis:g}") + " mi"
            out["hover"].append(f"<b>Observed (METAR)</b> · {t:%a %b %d %I %p}<br>Weather: {r['wx'] or 'none reported'}"
                                f"<br>Visibility: {vis_txt}<br>{r['raw']}")
        else:
            out["z"].append(-1.0)
            out["text"].append("")
            out["hover"].append(f"<b>Observed (METAR)</b> · {t:%a %b %d %I %p}<br>no observation this hour")
    return out


def observed_summary(word, observed, overall, hit_level):
    """One line comparing the observed hours with the model Overall row: how
    many observed hours reported the hazard, and how many of those the
    Overall row flagged (Low or higher)."""
    z = np.array(observed["z"], dtype=float)
    seen = z >= 0
    hits = seen & (z >= hit_level)
    if not seen.any():
        return ""
    if not hits.any():
        return f"No {word} reported in the {int(seen.sum())} observed hours shown."
    over = np.nan_to_num(np.asarray(overall, dtype=float)[:len(z)], nan=0.0)
    return (f"METAR reported {word} in {int(hits.sum())} of {int(seen.sum())} observed hours shown; "
            f"the Overall row flagged {int((hits & (over >= 1)).sum())} of those (Low or higher).")


def render_hazard_heatmap(window, anchor, anchor_label, labels, z, hover, steps, level_names, cbar_title,
                          cell_text=None, observed=None, obs_steps=None, obs_dark_from=None):
    """Hazard heatmap shared by the Fog, Drizzle and Freezing Drizzle tabs:
    model rows over `window`, an optional Observed (METAR) row on top for the
    hours up to the anchor (the latest observation hour, also the first
    forecast hour), a shaded past, and a dashed line at the anchor."""
    def discrete(colors, lo=0):
        scale = []
        for i, c in enumerate(colors):
            scale += [(i / len(colors), c), ((i + 1) / len(colors), c)]
        return scale

    two = observed is not None
    fig = make_subplots(rows=2 if two else 1, cols=1, shared_xaxes=True,
                        row_heights=[1.0, float(len(labels))] if two else [1.0], vertical_spacing=0.03)
    main_row = 2 if two else 1
    extra = {"text": cell_text, "texttemplate": "%{text}", "textfont": dict(size=11)} if cell_text is not None else {}
    fig.add_trace(go.Heatmap(
        z=z, x=window, y=labels, zmin=-0.5, zmax=len(steps) - 0.5, colorscale=discrete(steps), xgap=1, ygap=3,
        customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        colorbar=dict(tickvals=list(range(len(steps))), ticktext=level_names, title=cbar_title,
                      **(dict(len=0.8, y=0, yanchor="bottom") if two else {})),
        **extra
    ), row=main_row, col=1)
    if two:
        # Level -1 (no observation that hour) is transparent.
        fig.add_trace(go.Heatmap(
            z=[observed["z"]], x=observed["x"], y=["Observed (METAR)"], zmin=-1.5, zmax=len(obs_steps) - 0.5,
            colorscale=discrete(["rgba(0, 0, 0, 0)"] + list(obs_steps)), showscale=False, xgap=1, ygap=3,
            text=[observed["text"]], texttemplate="%{text}", textfont=dict(size=8),
            customdata=[observed["hover"]], hovertemplate="%{customdata}<extra></extra>"
        ), row=1, col=1)
        for t, lvl, txt in zip(observed["x"], observed["z"], observed["text"]):
            if txt and lvl >= obs_dark_from:  # white label on the dark cells
                fig.add_annotation(x=t, y="Observed (METAR)", text=txt, showarrow=False, font=dict(color="white", size=8), row=1, col=1)
        fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.add_vrect(x0=window[0] - pd.Timedelta(minutes=30), x1=anchor, fillcolor="rgba(128, 128, 128, 0.07)",
                  line_width=0, layer="below", row="all", col=1)
    fig.add_shape(type="line", xref="x", yref="paper", x0=anchor, x1=anchor, y0=0, y1=1,
                  line=dict(color="rgba(128, 128, 128, 1)", width=2, dash="dash"))
    fig.add_annotation(x=anchor, y=1.0, yref="paper", text=f"◀ past  |  {anchor_label}  |  forecast ▶",
                       showarrow=False, yanchor="bottom", font=dict(size=12))
    for t in window:
        if t.hour == 0 and t != window[0]:
            edge = t - pd.Timedelta(minutes=30)
            fig.add_shape(type="line", xref="x", yref="paper", x0=edge, x1=edge, y0=0, y1=1,
                          line=dict(color="rgba(128, 128, 128, 0.9)", width=2))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=13))
    fig.update_xaxes(tickformat="%a %m/%d %I%p", dtick=6 * 3600 * 1000, tickangle=-45, showgrid=False,
                     automargin=True, row=main_row, col=1)
    fig.update_layout(height=140 + 55 * (len(labels) + (1 if two else 0)), margin=dict(l=10, r=10, t=36, b=10))
    return fig


@st.cache_data(ttl=600)
def _fetch_fog_domain_cached(base_url):
    res = requests.get(f"{base_url}/latest.json", timeout=20)
    res.raise_for_status()
    manifest = res.json()
    models = {}
    for name, info in manifest.get("models", {}).items():
        try:
            r = requests.get(f"{base_url}/{info['file']}", timeout=60)
            r.raise_for_status()
            z = np.load(io.BytesIO(r.content))
            models[name] = {k: z[k] for k in z.files}
        except Exception as e:
            manifest.setdefault("load_errors", {})[name] = str(e)[:200]
    if not models:
        raise ValueError("no fog-domain model files could be read")
    return {"manifest": manifest, "models": models}


def fetch_fog_domain(base_url=FOG_DOMAIN_URL):
    """Fog Domain extracts published by scripts/fog_domain.py:
    ({"manifest": {...}, "models": {name: {"lat", "lon", "valid_min", "<field>": (time, lat, lon) array}}}, error).
    Failures are returned, never cached."""
    try:
        return _fetch_fog_domain_cached(base_url), None
    except Exception as e:
        return None, str(e)


@st.cache_data(ttl=600)
def _fetch_domain_metars_cached():
    res = requests.get("https://aviationweather.gov/api/data/metar",
                       params={"bbox": ",".join(str(x) for x in FOG_DOMAIN_BBOX), "format": "json", "hours": 2}, timeout=30)
    res.raise_for_status()
    latest = {}
    for ob in res.json():
        sid, t = ob.get("icaoId"), ob.get("reportTime") or ""
        if sid and ob.get("lat") is not None and (sid not in latest or t > latest[sid]["time"]):
            latest[sid] = {"id": sid[1:] if len(sid) == 4 and sid.startswith("K") else sid, "lat": float(ob["lat"]), "lon": float(ob["lon"]),
                           "vis": parse_visibility_mi(ob.get("visib")), "wx": (ob.get("wxString") or "").strip(), "time": t}
    return list(latest.values())


def fetch_domain_metars():
    """Latest METAR per station inside the Fog Domain box: (list of dicts, error)."""
    try:
        return _fetch_domain_metars_cached(), None
    except Exception as e:
        return [], str(e)


@st.cache_data
def load_map_lines():
    """County borders and interstates for the Fog Domain map (scripts/build_map_lines.py), as plotly line traces."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "fog_map_lines.json")) as f:
            g = json.load(f)
    except (OSError, ValueError):
        return []

    def joined(lines):
        xs, ys = [], []
        for ln in lines:
            xs += [p[0] for p in ln] + [None]
            ys += [p[1] for p in ln] + [None]
        return xs, ys
    cx, cy = joined(g["counties"])
    ix, iy = joined([r["xy"] for r in g["interstates"]])
    return [go.Scatter(x=cx, y=cy, mode="lines", line=dict(color="rgba(70,70,70,0.45)", width=0.7), hoverinfo="skip", showlegend=False, name="Counties"),
            go.Scatter(x=ix, y=iy, mode="lines", line=dict(color="rgba(20,40,110,0.75)", width=1.2), hoverinfo="skip", showlegend=False, name="Interstates")]


def domain_metrics(d):
    """Display options for one model's extract: {label: key}, only for the fields it has."""
    out = {}
    if "vis_mi" in d:
        out["Fog level (visibility)"] = "level"
    if "p_vis_1mi" in d:
        out["Chance of visibility ≤ 1 mi"] = "p1"
    if "p_vis_qmi" in d:
        out["Chance of dense fog (≤ ¼ mi)"] = "pq"
    return out


def domain_levels(d, metric="level"):
    """Fog level (0-4) grids (time, lat, lon) for one model's extract, from
    visibility ("level") or from the chance of visibility under 1 mile ("p1") or
    1/4 mile ("pq"), which the probabilistic models provide."""
    if metric in ("p1", "pq"):
        p = d["p_vis_1mi" if metric == "p1" else "p_vis_qmi"].astype("float32")
        p[p == 255] = np.nan
        return pct_level(p)
    return vis_level(d["vis_mi"].astype("float32"))


def domain_fog_share(d):
    """Percent of the domain with fog per forecast hour: visibility <= 1 mi, or for
    models that only have probabilities, a 50% or better chance of that."""
    if "vis_mi" in d:
        return 100 * (d["vis_mi"].astype("float32") <= FOG_TIERS["fog_mi"]).mean(axis=(1, 2))
    p = d["p_vis_1mi"].astype("float32")
    return 100 * np.nanmean(np.where(p == 255, np.nan, p) >= 50, axis=(1, 2))


def site_fog_chance(spread, wind, site):
    """Calibrated chance (%) of fog at a site from the model's dew-point spread (F) and wind (mph) arrays."""
    spread = np.asarray(spread, dtype="float32")
    wind = np.asarray(wind, dtype="float32")
    tier = np.zeros(spread.shape, dtype=int)
    for t in (1, 2, 3):
        sp, wd = FOG_SITE_TIERS[t]
        tier = np.where((spread <= sp) & (wind <= wd), t, tier)
    chance = 100 * np.array(FOG_SITE_PROB[site])[tier]
    return np.where(np.isnan(spread) | np.isnan(wind), np.nan, chance)


def vis_level(vis_mi):
    """Fog level per hour from a visibility series (miles): >= 3 mi none,
    < 3 mi mist (low), <= 1 mi fog (high), <= 1/4 mi dense fog (dense likely).
    The fog and dense limits are inclusive, like the NWS definitions and the
    discrete METAR visibility steps. NaN stays NaN."""
    v = np.asarray(vis_mi, dtype=float)
    lvl = np.where(v <= FOG_TIERS["dense_mi"], 4, np.where(v <= FOG_TIERS["fog_mi"], 3,
                   np.where(v < FOG_TIERS["mist_mi"], 1, 0))).astype(float)
    return np.where(np.isnan(v), np.nan, lvl)


def pct_level(pct):
    """Fog level from a % of members/models: below the first band none, then
    low / moderate / high."""
    p = np.asarray(pct, dtype=float)
    lo, mid, hi = FOG_TIERS["pct_bands"]
    lvl = np.where(p >= hi, 3, np.where(p >= mid, 2, np.where(p >= lo, 1, 0))).astype(float)
    return np.where(np.isnan(p), np.nan, lvl)


def combine_fog_levels(rows):
    """Overall level per hour: rounded mean of the available rows, capped at
    high unless at least two rows say dense."""
    stack = np.vstack(rows)
    valid = ~np.isnan(stack)
    count = valid.sum(axis=0)
    mean = np.where(count > 0, np.nansum(np.where(valid, stack, 0), axis=0) / np.maximum(count, 1), np.nan)
    overall = np.floor(mean + 0.5)
    dense_votes = (stack == 4).sum(axis=0)
    overall = np.where(dense_votes >= 2, 4, np.minimum(overall, 3))
    return np.where(count > 0, overall, np.nan)


def fog_type(is_night, wind_mph):
    """Likely fog type for one hour: radiation (night, light wind), advection
    (5-15 mph), else unclear."""
    if np.isnan(wind_mph):
        return "Unclear"
    if is_night and wind_mph <= FOG_TIERS["radiation_wind_mph"]:
        return "Radiation"
    if FOG_TIERS["radiation_wind_mph"] < wind_mph <= FOG_TIERS["advection_wind_mph"]:
        return "Advection"
    return "Unclear"


def _on_window(df, col, window):
    """One column of a (time, ...) frame on an hourly window (NaN where missing)."""
    if df is None or col not in df.columns:
        return np.full(len(window), np.nan)
    s = pd.Series(df[col].to_numpy(dtype=float), index=pd.to_datetime(df['time']).dt.floor('h'))
    return s[~s.index.duplicated()].reindex(window).to_numpy()


def _members(df_var, param):
    """Ensemble member columns, with the control column (named after the
    variable) renamed "control" so members line up across variables."""
    return df_var.rename(columns={param: "control"}).set_index('time')


def build_fog_rows(window, fog, dict_det, dict_ens):
    """Hazards tab rows for an hourly window. Returns (rows, evidence):
    rows is an ordered {label: level array}; evidence is a dict of per-hour
    arrays/lists used for hover text and episode labels."""
    rows, ev = {}, {}
    det = fog.get("deterministic", {})
    if det.get("vis") is not None and "NBM Operational" in det["vis"].columns:
        ev["nbm_vis"] = _on_window(det["vis"], "NBM Operational", window)
        if not np.isnan(ev["nbm_vis"]).all():
            rows["NBM vis"] = vis_level(ev["nbm_vis"])
    if "GEFS" in fog:
        gv = fog["GEFS"]["vis"]
        cols = [c for c in gv.columns if c != 'time']
        mat = np.vstack([_on_window(gv, c, window) for c in cols])
        n_valid = (~np.isnan(mat)).sum(axis=0)
        ev["gefs_fog"] = (mat <= FOG_TIERS["fog_mi"]).sum(axis=0)
        ev["gefs_n"] = n_valid
        with np.errstate(invalid="ignore", divide="ignore"):
            pct_fog = np.where(n_valid > 0, 100 * ev["gefs_fog"] / n_valid, np.nan)
            pct_dense = np.where(n_valid > 0, 100 * (mat <= FOG_TIERS["dense_mi"]).sum(axis=0) / n_valid, np.nan)
        lvl = pct_level(pct_fog)
        rows["GEFS %"] = np.where(pct_dense >= FOG_TIERS["dense_member_pct"], 4, lvl)
    if "RRFS" in fog:
        ev["rrfs_vis"] = _on_window(fog["RRFS"]["vis"], "RRFS", window)
        if not np.isnan(ev["rrfs_vis"]).all():
            rows["RRFS vis"] = vis_level(ev["rrfs_vis"])

    # Signals: dew-point spread and wind from every model/member that has
    # both (WeatherNext has no dew point), each source an equal share.
    t_all, td_all, w_all = dict_det.get("temperature_2m"), dict_det.get("dew_point_2m"), dict_det.get("wind_speed_10m")
    spreads, winds, fams = [], [], []
    if t_all is not None and td_all is not None and w_all is not None:
        for model in [c for c in t_all.columns if c != 'time']:
            if model in td_all.columns and model in w_all.columns:
                spreads.append(_on_window(t_all, model, window) - _on_window(td_all, model, window))
                winds.append(_on_window(w_all, model, window))
                fams.append(model)
    for fam in [n for n in ENS_ORDER if n != "Grand Ensemble"]:
        frames = [dict_ens.get(v, {}).get(fam) for v in ("temperature_2m", "dew_point_2m", "wind_speed_10m")]
        if any(f is None for f in frames):
            continue
        t, td, w = (_members(f, p) for f, p in zip(frames, ("temperature_2m", "dew_point_2m", "wind_speed_10m")))
        for m in sorted(set(t.columns) & set(td.columns) & set(w.columns)):
            to_w = lambda df: _on_window(df.reset_index(), m, window)
            spreads.append(to_w(t) - to_w(td))
            winds.append(to_w(w))
            fams.append(fam)
    if spreads:
        spread_mat, wind_mat = np.vstack(spreads).T, np.vstack(winds).T  # (hours, sources)
        with np.errstate(invalid="ignore"):
            ok = (spread_mat <= FOG_TIERS["spread_f"]) & (wind_mat <= FOG_TIERS["wind_mph"])
        ok = np.where(np.isnan(spread_mat) | np.isnan(wind_mat), np.nan, ok.astype(float))
        weights = equal_share_weights(ok, fams)
        total = weights.sum(axis=1)
        pct = np.where(total > 0, 100 * np.nansum(np.nan_to_num(ok) * weights, axis=1) / np.where(total > 0, total, 1), np.nan)
        rows["Signals"] = pct_level(pct)
        ev["signals_pct"] = pct
        with warnings_ignored():
            ev["spread"] = np.nanmedian(spread_mat, axis=1)
            ev["wind"] = np.nanmedian(wind_mat, axis=1)
    if det.get("low_cloud") is not None:
        lc_cols = [c for c in det["low_cloud"].columns if c != 'time']
        if lc_cols:
            lc = np.vstack([_on_window(det["low_cloud"], c, window) for c in lc_cols])
            with warnings_ignored():
                ev["low_cloud"] = np.nanmedian(lc, axis=0)
    night = _on_window(det.get("is_day"), "is_day", window) == 0 if det.get("is_day") is not None \
        else np.array([(t.hour >= 19 or t.hour < 7) for t in window])
    ev["night"] = night

    if rows:
        rows["Overall"] = combine_fog_levels(list(rows.values()))
        wind = ev.get("wind", np.full(len(window), np.nan))
        ev["type"] = [fog_type(bool(n), w) if lvl >= 1 else "" for n, w, lvl in zip(night, wind, rows["Overall"])]
    return rows, ev


class warnings_ignored:
    """Context manager: silence RuntimeWarnings from all-NaN reductions."""
    def __enter__(self):
        import warnings
        self._cm = warnings.catch_warnings()
        self._cm.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)
    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


def fog_episodes(window, overall, types):
    """Contiguous hours at Low or above: [(start, end, peak level, dominant type)]."""
    episodes, start = [], None
    for i, lvl in enumerate(list(overall) + [np.nan]):
        if not np.isnan(lvl) and lvl >= 1:
            start = i if start is None else start
        elif start is not None:
            seg = range(start, i)
            peak = int(np.nanmax([overall[j] for j in seg]))
            # The episode's type is the one covering most of its hours;
            # otherwise "Unclear" (e.g. mostly daytime with a short night tail).
            kinds = [types[j] or "Unclear" for j in seg]
            kind = max(set(kinds), key=kinds.count)
            episodes.append((window[start], window[i - 1], peak, kind))
            start = None
    return episodes


def _hourly_on(times, values, window):
    """A series on an hourly window (NaN where missing); None -> all NaN."""
    if values is None:
        return np.full(len(window), np.nan)
    s = pd.Series(np.asarray(values, dtype=float), index=pd.to_datetime(times).floor('h'))
    return s[~s.index.duplicated()].reindex(window).to_numpy()


def _first_valid(*arrs):
    """Element-wise first non-NaN across arrays."""
    out = np.array(arrs[0], dtype=float)
    for a in arrs[1:]:
        out = np.where(np.isnan(out), a, out)
    return out


def drizzle_tiers(member, times, window):
    """Drizzle and freezing-drizzle tiers (0 none ... 3 high) per hour for one
    model or member, plus the evidence behind them.

    Drizzle: 3 = 2 m spread <= 1.5 F, RH >= 95% at 925 and 850 mb, light QPF;
    2 = spread <= 2 F, RH >= 95% at 925 and >= 90% at 850 mb, light QPF;
    1 = spread <= 2 F or RH >= 90% at 975/950 mb, with light QPF; else 0.
    Freezing drizzle needs a 2 m temperature <= fz_sfc_f and the tier-2
    moisture/QPF test, graded by the temperature at the top of the saturated
    column starting at the lowest saturated level >= 850 mb: warmer than -5 C
    is 3, -10 to -5 C is 2; a colder top, or only surface saturation with light
    QPF, is 1 (cold tops usually mean snow). Levels below ground are ignored.
    Tiers are NaN where the profile or QPF is missing."""
    T = DRIZZLE_TIERS
    g = lambda key: _hourly_on(times, member.get(key), window)
    n = len(window)
    sfc_p, t2m, td2m, precip = g("sfc_p"), g("t2m"), g("td2m"), g("precip")

    def rh_at(p):
        return np.where(sfc_p < p, np.nan, g(f"rh{p}")) if f"rh{p}" in member else np.full(n, np.nan)
    rh_low = _first_valid(rh_at(925), rh_at(900), rh_at(850))
    rh_mid = _first_valid(rh_at(850), rh_at(800))
    near = np.fmax(rh_at(975), rh_at(950))
    spread = t2m - td2m
    with np.errstate(invalid="ignore"):
        light = precip <= T["light_precip_in"]
        sfc_sat = (spread <= T["spread_f"])
        d3 = (spread <= T["spread_tight_f"]) & (rh_low >= T["rh_low"]) & (rh_mid >= T["rh_mid_tight"]) & light
        d2 = sfc_sat & (rh_low >= T["rh_low"]) & (rh_mid >= T["rh_mid"]) & light
        d1 = (sfc_sat | (near >= T["near_sfc_rh"])) & light
    known = ~np.isnan(rh_low) & ~np.isnan(precip)
    drizzle = np.where(known, np.select([d3, d2, d1], [3.0, 2.0, 1.0], 0.0), np.nan)

    # Top of the contiguous saturated column (temperature, C), levels from the surface up.
    levels = sorted((int(k[2:]) for k in member if k.startswith("rh") and f"t{k[2:]}" in member), reverse=True)
    started, ended, top_c = np.zeros(n, bool), np.zeros(n, bool), np.full(n, np.nan)
    for p in levels:
        rh, t = rh_at(p), g(f"t{p}")
        with np.errstate(invalid="ignore"):
            valid = ~np.isnan(rh) & ~np.isnan(t)
            sat = valid & (rh >= T["sat_rh"])
            begin = ~started & ~ended & sat & (p >= T["low_base_hpa"])
            cont = started & ~ended & sat
            top_c = np.where(begin | cont, (t - 32) * 5 / 9, top_c)
            ended = ended | (started & ~ended & valid & ~sat)
            started = started | begin
    with np.errstate(invalid="ignore"):
        sub = t2m <= T["fz_sfc_f"]
        base = sub & (rh_low >= T["rh_low"]) & (rh_mid >= T["rh_mid"]) & light
        fz3 = base & (top_c > T["fz_warm_top_c"])
        fz2 = base & (top_c > T["fz_cold_top_c"])
        fz1 = base | (sub & d1)
    fzdz = np.where(known & ~np.isnan(t2m), np.select([fz3, fz2, fz1], [3.0, 2.0, 1.0], 0.0), np.nan)
    return {"drizzle": drizzle, "fzdz": fzdz, "spread": spread, "rh_low": rh_low, "rh_mid": rh_mid, "top_c": top_c, "t2m": t2m, "precip": precip}


def prob_band(p):
    """Level 0-3 (None/Low/Moderate/High) from a mean chance; NaN stays NaN."""
    p = np.asarray(p, dtype=float)
    lvl = np.where(p >= PROB_BANDS[2], 3.0, np.where(p >= PROB_BANDS[1], 2.0, np.where(p >= PROB_BANDS[0], 1.0, 0.0)))
    return np.where(np.isnan(p), np.nan, lvl)


def build_drizzle_rows(window, inputs, kind):
    """Hazards rows for drizzle (kind "drizzle") or freezing drizzle ("fzdz").
    Deterministic rows show the model's tier. Ensemble rows and the Overall
    row average the per-tier chance (DRIZZLE_PROB; FZDZ_WEIGHT for freezing
    drizzle) over members / rows and band it. Returns (rows, hover) with
    hover[label] a list of per-hour text."""
    weights = np.array(FZDZ_WEIGHT if kind == "fzdz" else DRIZZLE_PROB)
    rows, hover, probs = {}, {}, {}
    fmt = lambda v, spec, suffix="": "—" if v is None or np.isnan(v) else f"{v:{spec}}{suffix}"
    for label, _slug, is_ens in DRIZZLE_SOURCES:
        src = inputs.get(label)
        if not src:
            continue
        ev = [drizzle_tiers(m, src["time"], window) for m in src["members"].values()]
        mat = np.vstack([e[kind] for e in ev])  # (members, hours)
        n_valid = (~np.isnan(mat)).sum(axis=0)
        if not n_valid.any():
            continue
        p_mat = np.where(np.isnan(mat), np.nan, weights[np.nan_to_num(mat).astype(int)])
        with warnings_ignored():
            prob = np.nanmean(p_mat, axis=0)
            med = lambda key: np.nanmedian(np.vstack([e[key] for e in ev]), axis=0)
            spread_m, rl_m, rm_m, top_m, t2m_m, pr_m = (med(k) for k in ("spread", "rh_low", "rh_mid", "top_c", "t2m", "precip"))
        key = f"{label} %" if is_ens else label
        rows[key] = prob_band(prob) if is_ens else mat[0]
        probs[key] = prob
        at_least_mod = (np.nan_to_num(mat) >= 2).sum(axis=0)
        text = []
        for i, t in enumerate(window):
            lvl = rows[key][i]
            parts = [f"<b>{key}</b> · {t:%a %b %d %I %p}", f"Level: {'—' if np.isnan(lvl) else DRIZZLE_LEVELS[int(lvl)]}"]
            if kind == "drizzle" and not np.isnan(prob[i]):
                parts.append(f"Chance of drizzle this hour: ~{100 * prob[i]:.0f}%")
            if is_ens and n_valid[i]:
                parts.append(f"{int(at_least_mod[i])} of {int(n_valid[i])} members at Moderate or higher")
            parts.append(f"2 m temp − dew point: {fmt(spread_m[i], '.1f', '°F')} · 2 m temp: {fmt(t2m_m[i], '.0f', '°F')}")
            parts.append(f"RH 925 mb: {fmt(rl_m[i], '.0f', '%')} · 850 mb: {fmt(rm_m[i], '.0f', '%')}")
            if kind == "fzdz":
                parts.append(f"Saturated-layer top: {fmt(top_m[i], '.0f', '°C')}")
            parts.append(f"Precip: {fmt(pr_m[i], '.3f', ' in/h')}")
            text.append("<br>".join(parts))
        hover[key] = text
    if rows:
        with warnings_ignored():
            overall_p = np.nanmean(np.vstack(list(probs.values())), axis=0)
        rows["Overall"] = prob_band(overall_p)
        text = []
        for i, t in enumerate(window):
            lvl = rows["Overall"][i]
            extra = f"<br>Average chance across the rows: ~{100 * overall_p[i]:.0f}%" if kind == "drizzle" and not np.isnan(overall_p[i]) else "<br>Average of the rows above"
            text.append(f"<b>Overall</b> · {t:%a %b %d %I %p}<br>Level: {'—' if np.isnan(lvl) else DRIZZLE_LEVELS[int(lvl)]}{extra}")
        hover["Overall"] = text
    return rows, hover


def grand_trend_value(df_daily, target_day, run_day, how):
    """Grand Ensemble daily high ("max") or low ("min") forecast for a target
    day from one archived run: {0.25, 0.5, 0.75} quantiles with equal share
    per model family (grand_stats). None if the run isn't archived."""
    rows = df_daily[(df_daily["run_day"] == run_day) & (df_daily["target_day"] == target_day)]
    if rows.empty:
        return None
    field = "tmax" if how == "max" else "tmin"
    members = pd.DataFrame([rows[field].to_numpy()], columns=(rows["family"] + "_" + rows["member"].astype(str)).tolist())
    stats = grand_stats(members)
    return {q: float(stats[q][0]) for q in (0.25, 0.5, 0.75)}


def format_value_with_unit(val, unit, signed=False):
    """°F gets no space (matches Tab 3's existing '74.0°F' convention);
    mph gets a space, since there's no existing precedent for it appearing
    inline with a value."""
    sep = "" if unit.startswith("°") else " "
    fmt = "{:+.1f}" if signed else "{:.1f}"
    return f"{fmt.format(val)}{sep}{unit}"

# ==============================================================================
# STREAMLIT UI & SIDEBAR
# ==============================================================================

st.title("🌤️ Multi-Model Ensemble Weather Consensus Dashboard")
st.markdown("Comparing deterministic operational runs against **197 probabilistic ensemble members** across European (ECMWF/EPS/AIFS), American (GFS/GEFS/NBM/RRFS), and AI (Google WeatherNext 2) forecasting systems.")

with st.sidebar:
    # Outside the form so switching views is instant.
    view = st.radio("View", ["Forecast", "Hazards", "Verification"], horizontal=True, key="view")
    st.header("⚙️ Location & Forecast Controls")
    
    with st.form("forecast_controls_form"):
        dev_mode = st.toggle("🛠️ Dev Mode (Use Offline Mock Data)", value=False)
        loc_mode = st.radio("Location Mode", ["Airport Code", "Manual Lat/Lon"], horizontal=True)
        
        if loc_mode == "Airport Code":
            airport_input = st.text_input("Airport Code (ICAO / IATA)", value="KCMH").strip().upper()
            
            # ---> AIRPORT CODE STRIPPER GOES HERE <---
            # Strips the 'K' if the user entered 4 letters (e.g. KCMH -> CMH)
            station_id = airport_input[1:] if len(airport_input) == 4 and airport_input.startswith("K") else airport_input
            
            auto_lat, auto_lon, station_name = get_coordinates_from_airport(airport_input)
            lat, lon = auto_lat, auto_lon
            st.caption(f"📍 **{station_name}** ({lat:.2f}°, {lon:.2f}°)")
        else:
            lat = st.number_input("Latitude", value=39.97, step=0.01, format="%.2f")
            lon = st.number_input("Longitude", value=-83.00, step=0.01, format="%.2f")
            
            # Default to CMH if they are entering coordinates manually
            station_id = "CMH" 
            
        forecast_days = st.slider("Forecast Horizon (Days)", min_value=3, max_value=14, value=7)
        
        if view == "Forecast":
            # One "Snowfall" entry; the ratio method is picked below the form (instant, the data for every method is already loaded).
            param_options = [k for k in WEATHER_VARS if k not in SNOW_DERIVED_VARS]
            param_options.insert(param_options.index("wind_speed_10m"), "snowfall")
            selected_var_key = st.selectbox(
                "Forecast Parameter",
                options=param_options,
                format_func=lambda x: "Snowfall" if x == "snowfall" else WEATHER_VARS[x]["label"],
                key="selected_var_key"
            )
        else:
            # Hazards view: no parameter choice; temperature keeps the shared
            # fetch/processing path happy (fog uses temp, dew point and wind).
            selected_var_key = "temperature_2m"
        
        submitted = st.form_submit_button("🚀 Load / Update Forecast", use_container_width=True)

    if selected_var_key == "snowfall":
        selected_var_key = st.radio(
            "Snowfall ratio", list(SNOW_DERIVED_VARS), index=list(SNOW_DERIVED_VARS).index("snowfall_10to1"),
            format_func=lambda k: SNOW_METHOD_LABELS[k], key="snow_method",
            help="How the model's liquid equivalent is turned into snow depth: a fixed ratio, Kuchera (warmest temperature in the column) "
                 "or Cobb (weighted by upward motion in saturated layers).")
    var_cfg = WEATHER_VARS[selected_var_key]

    # NCEI normals underlay: air temperature only, and only for stations that
    # have normals. Outside the form so it toggles instantly.
    normals_df, normals_hourly, show_normals = None, None, False
    if view == "Forecast" and selected_var_key == "temperature_2m":
        if dev_mode:
            normals_df, normals_hourly = generate_mock_normals(), generate_mock_hourly_normals()
        elif loc_mode == "Airport Code" and airport_input in NORMALS_STATIONS:
            normals_df = True  # placeholder until the toggle is on (fetched below)
        if normals_df is not None:
            show_normals = st.toggle("Show NCEI normals (1991–2020)", value=False, key="show_normals",
                                     help="Faint normal temperature with ±1σ / ±2σ bands behind the charts.")
            if show_normals and not dev_mode:
                try:
                    normals_df = fetch_daily_normals(NORMALS_STATIONS[airport_input])
                except Exception as e:
                    st.caption(f"NCEI normals unavailable: {e}")
                    show_normals = False
                else:
                    try:
                        normals_hourly = fetch_hourly_normals(NORMALS_STATIONS[airport_input])
                    except Exception as e:
                        st.caption(f"NCEI hourly normals unavailable (daily charts still use normals): {e}")
    if not show_normals:
        normals_df, normals_hourly = None, None

    # Skill-weighted Grand Ensemble (experiment): air temperature at stations with an archive of scored forecasts.
    # Outside the form so it toggles instantly; the family shares come from the archive's scores (see the Verification view).
    SKILL_STATE["shares"], SKILL_STATE["ref"] = None, None
    skill_note = None
    if view == "Forecast" and selected_var_key == "temperature_2m" and loc_mode == "Airport Code" and airport_input in ARCHIVE_STATIONS:
        if st.toggle("Weight Grand Ensemble by past skill", value=False, key="skill_weighted",
                     help="Instead of an equal share per family, weight EPS, AIFS, GEFS and WeatherNext by how well each has verified at this "
                          "airport (1 / error²), separately for days 1–2, 3–5 and 6+. Experimental; see the Verification view."):
            try:
                shares_df = skill_weights(fetch_archive_scores(airport_input))
                SKILL_STATE["shares"] = {b: shares_df[b].dropna().to_dict() for b in shares_df.columns}
                skill_note = shares_df
            except Exception as e:
                st.caption(f"Skill weights unavailable ({e}); using equal shares.")
    
    st.divider()
    if st.button("🔄 Force Clear Cache & Refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    tick_interval_hours = 12
    if view == "Forecast":
        st.divider()
        tick_interval_label = st.radio(
            "Hourly Chart Tick Interval",
            ["6 Hours", "12 Hours"],
            index=1,
            horizontal=True
        )
        tick_interval_hours = 6 if tick_interval_label == "6 Hours" else 12

if view == "Verification":
    render_verification(airport_input if loc_mode == "Airport Code" else None)
    st.stop()

# ==============================================================================
# ROUTING: DEV MODE VS LIVE FETCH
# ==============================================================================

if dev_mode:
    dict_det, dict_ens, det_run_cycles, run_cycles = generate_mock_data(days=forecast_days)
    fetch_time = "OFFLINE DEV MODE"
    det_err = None
    ens_errs = []
    utc_offset_seconds = 0  # Dev Mode's mock times use this machine's clock
    prev_runs, prev_runs_err = generate_mock_previous_runs(), None
    archive_daily = pd.DataFrame()
    fog_inputs, fog_errors = generate_mock_fog_inputs()
    drizzle_inputs, drizzle_errors = generate_mock_drizzle_inputs()
else:
    with st.spinner("Fetching multi-model ensemble payloads..."):
        # Snowfall inputs cost ~5x the rest of a load in Open-Meteo's rate-limit units, so they're fetched only for the snowfall view.
        want_snow = selected_var_key in SNOW_DERIVED_VARS
        dict_det, fetch_time, det_run_cycles, det_err, utc_offset_seconds = fetch_deterministic_data(lat, lon, days=forecast_days, include_snow=want_snow)
        dict_ens, run_cycles, ens_errs = fetch_ensemble_data(lat, lon, days=forecast_days, include_snow=want_snow)
        prev_runs, prev_runs_err = fetch_previous_runs(lat, lon)
        archive_station = airport_input if loc_mode == "Airport Code" else None
        archive_daily = (fetch_archive_daily(archive_station, utc_offset_seconds)
                         if archive_station in ARCHIVE_STATIONS else pd.DataFrame())
        # Hazards view only (several extra requests, the fog ones include a 31-member ensemble).
        fog_inputs, fog_errors = fetch_fog_inputs(lat, lon) if view == "Hazards" else ({}, [])
        # Only the Hazards view uses these (6 small requests, cached for an hour).
        drizzle_inputs, drizzle_errors = fetch_drizzle_inputs(lat, lon) if view == "Hazards" else ({}, [])

if not dev_mode and (det_err or dict_det[selected_var_key].empty):
    st.error(f"⚠️ Unable to fetch weather data from Open-Meteo. Details: `{det_err}`")
    st.info("💡 **Tip:** Switch on '🛠️ Dev Mode' in the sidebar to test layout & charts offline without hitting API rate limits.")
    st.stop()

if SKILL_STATE["shares"] is not None:
    SKILL_STATE["ref"] = station_now_local(dev_mode, utc_offset_seconds)   # lead times count from here

# Display Model Run Cycles in Sidebar
with st.sidebar:
    if skill_note is not None:
        st.caption("🎯 Grand Ensemble weighted by past skill (days 1–2): " + ", ".join(
            f"{f} {100 * v:.0f}%" for f, v in skill_note["day1-2"].sort_values(ascending=False).items()))
    st.caption(f"🕒 **Last API Fetch:** {fetch_time}")
    st.markdown("**Model Run Cycles Loaded:**")
    
    # Deterministic Operational Run Cycles
    for model_name, cycle_str in det_run_cycles.items():
        st.text(f"• {model_name:<18}: {cycle_str}")
        
    # Ensemble Run Cycles
    for model_name, cycle_str in run_cycles.items():
        st.text(f"• {model_name:<18}: {cycle_str}")

    st.caption(f"Build: {get_deployed_commit()}")

# Select Payload based on Dropdown
df_det_active = dict_det[selected_var_key].copy()
dict_ens_active = dict_ens[selected_var_key].copy()

# Process Data dynamically
hourly_summaries, daily_ens_highs, daily_ens_lows, daily_det_highs, daily_det_lows = process_ensemble_data(
    dict_ens_active,
    df_det_active,
    selected_var_key=selected_var_key
)

# ==============================================================================
# FORECAST VIEW: VERIFICATION PANEL + FORECAST TABS
# ==============================================================================

if view == "Forecast":
    # ==============================================================================
    # MODEL VERIFICATION: RIGHT NOW VS. LATEST METAR
    # ==============================================================================

    if dev_mode:
        with st.expander("✅ Model Verification vs. METAR", expanded=False):
            st.info("Model verification is unavailable in Dev Mode, which makes zero live API calls.")
    elif loc_mode != "Airport Code":
        with st.expander("✅ Model Verification vs. METAR", expanded=False):
            st.info("Model verification requires Airport Code location mode (a station is needed for a live observation).")
    elif var_cfg.get("verify", True) is False:
        with st.expander(f"✅ Model Verification vs. METAR — {station_name}", expanded=False):
            st.info(f"Verification isn't available for {var_cfg['label']}.")
    else:
        with st.expander(f"✅ Model Verification vs. METAR — {var_cfg['label']} at {station_name}", expanded=False):
            obs, obs_err = get_current_conditions(airport_input)
            if obs is None:
                st.info(f"No current METAR available for {airport_input} right now. ({obs_err})")
            else:
                obs_dt_utc = datetime.fromtimestamp(obs["obs_time"], tz=timezone.utc)
                obs_dt_local = (obs_dt_utc + pd.Timedelta(seconds=utc_offset_seconds)).replace(tzinfo=None)
                temp_c, dewp_c, wspd_kt, wgst_kt = obs["temp_c"], obs["dewp_c"], obs["wspd_kt"], obs["wgst_kt"]

                actual_val = None
                if selected_var_key == "temperature_2m" and temp_c is not None:
                    actual_val = temp_c * 9 / 5 + 32
                elif selected_var_key == "apparent_temperature" and None not in (temp_c, dewp_c, wspd_kt):
                    actual_val = calculate_apparent_temperature(temp_c, dewp_c, wspd_kt * 0.514444) * 9 / 5 + 32
                elif selected_var_key == "dew_point_2m" and dewp_c is not None:
                    actual_val = dewp_c * 9 / 5 + 32
                elif selected_var_key == "wind_speed_10m" and wspd_kt is not None:
                    actual_val = wspd_kt * 1.15078
                elif selected_var_key == "wind_gusts_10m" and wgst_kt is not None:
                    actual_val = wgst_kt * 1.15078

                if actual_val is None:
                    st.info(f"Current METAR for {airport_input} doesn't report {var_cfg['label']} right now.")
                else:
                    cols = st.columns(len(DET_MODEL_SLUGS) + 2)
                    cols[0].metric("METAR Actual", format_value_with_unit(actual_val, var_cfg["unit"]))

                    for i, model_name in enumerate(DET_MODEL_SLUGS, start=1):
                        val, _ = get_value_at_time(dict_det.get(selected_var_key, pd.DataFrame()), model_name, obs_dt_local)
                        if val is None:
                            cols[i].metric(model_name, "N/A")
                        else:
                            cols[i].metric(
                                model_name,
                                format_value_with_unit(val, var_cfg["unit"]),
                                format_value_with_unit(val - actual_val, var_cfg["unit"], signed=True),
                                delta_color="off"
                            )

                    ens_median, _ = get_grand_ensemble_median_at_time(dict_ens.get(selected_var_key, {}), obs_dt_local)
                    if ens_median is None:
                        cols[-1].metric("Grand Ensemble", "N/A")
                    else:
                        cols[-1].metric(
                            "Grand Ensemble",
                            format_value_with_unit(ens_median, var_cfg["unit"]),
                            format_value_with_unit(ens_median - actual_val, var_cfg["unit"], signed=True),
                            delta_color="off"
                        )

                    st.caption(f"METAR observed at {obs_dt_local.strftime('%a %I:%M %p')} local")

    # ==============================================================================
    # LAYER 4: PLOTLY VISUALIZATIONS
    # ==============================================================================

    # Say which models are missing from this view and why: a failed request (rate limit, timeout) versus a model that
    # simply doesn't provide this variable (e.g. AIFS and WeatherNext have no wind gusts).
    if not dev_mode:
        missing_det = [n for n in DET_MODEL_SLUGS if n not in df_det_active.columns]
        missing_ens = [n for n in ENS_FAMILIES if n not in dict_ens[selected_var_key]]
        failed, no_data = [], []
        for n in missing_ens:
            err = next((e for e in ens_errs if e.startswith(f"{n}:")), None)
            (failed if err else no_data).append(f"{n} ({err.split(': ', 1)[1]})" if err else n)
        no_data += missing_det
        if failed:
            st.warning("Not loaded this time: " + "; ".join(failed) + ". Reload (or Force Clear Cache & Refresh) to try again.")
        if no_data:
            snow_note = " Snowfall also needs upper-air fields some models lack." if selected_var_key in SNOW_DERIVED_VARS else ""
            st.caption(f"No data for {var_cfg['label']} from: {', '.join(no_data)}.{snow_note}")

    st.caption(
        "Grand Ensemble weights each ensemble family (EPS, AIFS, GEFS, WeatherNext) by its past skill at this airport "
        "(shares shown in the sidebar; days 1–2, 3–5 and 6+ each have their own), regardless of how many members it has."
        if SKILL_STATE["shares"] is not None else
        "Grand Ensemble gives each ensemble family (EPS, AIFS, GEFS, WeatherNext) an equal share, "
        "regardless of how many members it has."
    )
    if selected_var_key in SNOW_DERIVED_VARS:
        st.caption(
            "Snowfall uses each model's own snow liquid equivalent (Open-Meteo's 7:1 snowfall ÷ 7). "
            "7:1, 10:1 and 13:1 multiply it by that fixed ratio (13:1 is closer to the average observed U.S. ratio); Kuchera uses a ratio from the warmest temperature between the surface and 500 mb; "
            "Cobb weights a temperature-based ratio by upward motion in saturated layers, on 25 mb slices interpolated from "
            "Open-Meteo's pressure levels, falling back to Kuchera in hours with no saturated rising layer."
        )
        if selected_var_key not in SNOW_FIXED_RATIOS:
            needs = "upper-air temperatures" if selected_var_key == "snowfall_kuchera" else "full upper-air profiles"
            missing = [c for c in dict_det["snowfall_10to1"].columns if c != 'time' and c not in df_det_active.columns]
            missing += [n for n in dict_ens["snowfall_10to1"] if n not in dict_ens[selected_var_key]]
            if missing:
                st.caption(f"Not in this view (no {needs}): {', '.join(missing)}")

    show_accum = var_cfg.get("daily_agg") == "sum"   # precipitation and the snowfall variants
    tab_labels = ["📈 Hourly Time-Series", "📊 Daily Distribution Spread", "📋 Consensus Summary Table", "🔲 Hourly Grid", "📉 Trends"]
    if show_accum:
        tab_labels.append("💧 Accumulation")
    tabs = st.tabs(tab_labels)
    tab1, tab2, tab3, tab4, tab5 = tabs[:5]

    # --- TAB 1: HOURLY TIME-SERIES ---
    with tab1:
        fig_hourly = go.Figure()

        if normals_hourly is not None:
            # NCEI hourly normal underlay (measured 1991-2020 hourly normals, not
            # interpolated): a faint 10th-90th percentile band first so every
            # line draws over it.
            n_times = pd.DatetimeIndex(sorted(df_det_active['time'].dt.floor('h').unique()))
            n_norm, n_p10, n_p90 = normal_hourly(normals_hourly, n_times)
            ens_med = None
            if "Grand Ensemble" in hourly_summaries:
                gs = hourly_summaries["Grand Ensemble"]
                ens_med = pd.Series(gs['median'].values, index=gs['time'].dt.floor('h')).pipe(
                    lambda x: x[~x.index.duplicated()]).reindex(n_times).to_numpy()
            fig_hourly.add_trace(go.Scatter(x=n_times, y=n_p90, mode='lines', line=dict(width=0),
                                            hoverinfo='skip', showlegend=False, legendgroup="normals"))
            fig_hourly.add_trace(go.Scatter(x=n_times, y=n_p10, mode='lines', line=dict(width=0), fill='tonexty',
                                            fillcolor="rgba(128,128,128,0.14)", name="Normal 10th–90th percentile",
                                            hoverinfo='skip', legendgroup="normals"))
            dep = (ens_med - n_norm) if ens_med is not None else np.full(len(n_times), np.nan)
            fig_hourly.add_trace(go.Scatter(
                x=n_times, y=n_norm, mode='lines', name="NCEI normal", legendgroup="normals",
                line=dict(color="rgba(128,128,128,0.85)", width=1.5, dash='dot'),
                customdata=np.c_[dep, n_p10, n_p90],
                hovertemplate="<b>NCEI normal</b>: %{y:.0f} °F (10th–90th: %{customdata[1]:.0f}–%{customdata[2]:.0f})"
                              "<br>Grand Ens. median vs. normal: %{customdata[0]:+.0f}°<extra></extra>"
            ))
    
        # Render all available operational deterministic models
        for det_col in [c for c in df_det_active.columns if c != 'time']:
            color = model_color(det_col)
            fig_hourly.add_trace(go.Scatter(
                x=df_det_active['time'],
                y=df_det_active[det_col],
                mode='lines',
                name=det_col,
                line=dict(color=color, width=3),
                hovertemplate=f"%{{x|%a %b %d, %I:%M %p}}<br><b>{det_col}</b>: %{{y:.2f}} {var_cfg['unit']}<extra></extra>"
            ))
            
        for ens_name in ENS_ORDER:
            if ens_name in hourly_summaries:
                df_sum = hourly_summaries[ens_name]
                color = model_color(ens_name)
                width = 3.5 if ens_name == "Grand Ensemble" else 2
                dash = 'solid' if ens_name == "Grand Ensemble" else 'dash'
            
                fig_hourly.add_trace(go.Scatter(
                    x=df_sum['time'],
                    y=df_sum['median'],
                    mode='lines',
                    name=f"{ens_name} (Median)",
                    line=dict(color=color, width=width, dash=dash),
                    hovertemplate=f"%{{x|%a %b %d, %I:%M %p}}<br><b>{ens_name} (Median)</b>: %{{y:.2f}} {var_cfg['unit']}<extra></extra>"
                ))

        fig_hourly.update_layout(
            title=dict(text=f"Hourly {var_cfg['label']} Trajectory ({var_cfg['unit']})", font=dict(size=18)),
            xaxis=dict(
                title="Date / Time (Local)",
                tickformat="%a %m/%d %I%p",
                tickangle=-45,
                automargin=True,
                dtick=tick_interval_hours * 60 * 60 * 1000,
                **AXIS_STYLE
            ),
            yaxis=dict(title=f"{var_cfg['label']} ({var_cfg['unit']})", **AXIS_STYLE),
            hovermode="x unified",
            height=650,
            margin=dict(b=160),
            legend=dict(orientation="h", yanchor="bottom", y=-0.55, xanchor="center", x=0.5)
        )
        st.plotly_chart(fig_hourly, use_container_width=True)

        if selected_var_key in SNOW_DERIVED_VARS:
            with st.expander("Snowfall method spread (Grand Ensemble median)", expanded=False):
                sp_times, sp_totals = snow_method_spread(dict_ens)
                if len(sp_totals) >= 2:
                    stack = np.vstack(list(sp_totals.values()))
                    fig_sp = go.Figure()
                    fig_sp.add_trace(go.Scatter(x=sp_times, y=stack.max(axis=0), mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
                    fig_sp.add_trace(go.Scatter(x=sp_times, y=stack.min(axis=0), mode="lines", line=dict(width=0), fill="tonexty",
                                                fillcolor="rgba(128,128,128,0.25)", hoverinfo="skip", name="Range of methods"))
                    for i, (nm, y) in enumerate(sp_totals.items()):
                        fig_sp.add_trace(go.Scatter(x=sp_times, y=y, mode="lines", name=nm,
                                                    line=dict(width=2.5 if nm == "13:1" else 1.5, dash="solid" if ":" in nm else "dot",
                                                              color=["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#CC79A7"][i % 5])))
                    fig_sp.update_layout(title=dict(text="Storm-total snowfall by ratio method (Grand Ensemble median, cumulative)", font=dict(size=16)),
                                         yaxis=dict(title="Snowfall (in)", rangemode="tozero", **AXIS_STYLE), xaxis=dict(tickformat="%a %m/%d %I%p", **AXIS_STYLE),
                                         height=380, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"))
                    st.plotly_chart(fig_sp, use_container_width=True)
                    finals = {nm: float(y[-1]) for nm, y in sp_totals.items()}
                    st.caption("Totals over the whole forecast: " + " · ".join(f"{nm} {v:.1f} in" for nm, v in finals.items())
                               + f" — a spread of {max(finals.values()) - min(finals.values()):.1f} in from the ratio alone, before any forecast error in the model's liquid amount. "
                               "In western-U.S. snow-board data (Veals et al. 2025) Kuchera ran high and Cobb had almost no skill, while a plain 12-13:1 did about as well as the NWS forecast; "
                               "none of this has been checked against Ohio observations.")


    # --- TAB 2: DAILY DISTRIBUTION SPREAD ---
    def grand_box_trace(df_daily, dates, name, color, showlegend):
        """Grand Ensemble box from equal-share weighted stats (Plotly can't weight
        raw points, so the quartiles/whiskers are precomputed; no outlier dots)."""
        df_days = df_daily.loc[[d for d in dates if d in df_daily.index]]
        stats = grand_box_stats(df_days)
        return go.Box(
            x=list(df_days.index), name=name, marker_color=color, line=dict(width=2),
            whiskerwidth=0.8, legendgroup=name, offsetgroup=name, showlegend=showlegend, hoverinfo="y+name",
            **stats
        )


    with tab2:
        if var_cfg.get("daily_agg") is None:
            st.info(f"Daily distribution isn't tracked for {var_cfg['label']}.")
        else:
            dates = list(daily_det_highs.index)
            # Display labels add the day of week (e.g. "Tue 08/25"); the underlying
            # trace x-values stay as ISO date strings for correct grouping/sorting.
            date_labels = {d: pd.to_datetime(d).strftime('%a %m/%d') for d in dates}

            def add_daily_traces(fig, daily_ens, daily_det, row, showlegend):
                """One row of ensemble boxes + deterministic diamonds. Every trace
                is in its model's legendgroup, so a legend click or double-click
                hides/isolates that model in every row."""
                for ens_name in ENS_ORDER:
                    if ens_name not in daily_ens:
                        continue
                    df_m = daily_ens[ens_name]
                    color = model_color(ens_name)
                    if ens_name == "Grand Ensemble":
                        fig.add_trace(grand_box_trace(df_m, dates, ens_name, color, showlegend=showlegend), row=row, col=1)
                        continue
                    x_vals, y_vals = [], []
                    for date_str in dates:
                        if date_str in df_m.index:
                            vals = df_m.loc[date_str].values
                            x_vals.extend([date_str] * len(vals))
                            y_vals.extend(vals)
                    fig.add_trace(go.Box(
                        x=x_vals, y=y_vals, name=ens_name, marker_color=color, line=dict(width=2),
                        whiskerwidth=0.8, boxpoints='outliers', legendgroup=ens_name, offsetgroup=ens_name,
                        showlegend=showlegend, hoverinfo="y+name"
                    ), row=row, col=1)
                for det_col in daily_det.columns:
                    fig.add_trace(go.Scatter(
                        x=daily_det.index, y=daily_det[det_col], mode='markers', name=det_col,
                        legendgroup=det_col, showlegend=showlegend,
                        marker=dict(color=model_color(det_col), size=11, symbol='diamond', line=dict(width=1.5, color='black')),
                        hovertemplate=f"<b>{det_col}</b><br>%{{y:.1f}} " + var_cfg['unit'] + "<extra></extra>"
                    ), row=row, col=1)

            # Highs and (for two-sided variables like temperature) lows share one
            # figure, so the legend controls both charts.
            chart_a_title = var_cfg["chart_title"]
            has_lows = not daily_det_lows.empty
            titles = [f"{chart_a_title} ({var_cfg['unit']})"]
            y_titles = [f"{var_cfg['label']} ({var_cfg['unit']})"]
            if has_lows:
                titles.append(f"{chart_a_title.replace('High', 'Low')} ({var_cfg['unit']})")
                y_titles.append(f"Low {var_cfg['label']} ({var_cfg['unit']})")
            fig_daily = make_subplots(rows=len(titles), cols=1, subplot_titles=titles, vertical_spacing=0.12)
            add_daily_traces(fig_daily, daily_ens_highs, daily_det_highs, row=1, showlegend=True)
            if has_lows:
                add_daily_traces(fig_daily, daily_ens_lows, daily_det_lows, row=2, showlegend=False)

            for row, y_title in enumerate(y_titles, start=1):
                fig_daily.update_xaxes(
                    title_text="Calendar Day", type='category', categoryorder='array', categoryarray=dates,
                    tickvals=dates, ticktext=[date_labels[d] for d in dates], row=row, col=1, **AXIS_STYLE
                )
                fig_daily.update_yaxes(title_text=y_title, zeroline=False, row=row, col=1, **AXIS_STYLE)
            fig_daily.update_annotations(font=dict(size=18))  # subplot titles
            fig_daily.update_layout(
                boxmode='group',
                boxgap=0.3,
                boxgroupgap=0.08,
                height=1000 if has_lows else 520,
                hovermode="closest",
                margin=dict(t=110),
                legend=dict(orientation="h", yanchor="bottom", y=1.04 if has_lows else 1.08, xanchor="center", x=0.5)
            )
            if normals_df is not None:
                n_hi, n_lo, sd_hi, sd_lo = normal_daily(normals_df, dates)
                for row, (mid, sd, word) in enumerate([(n_hi, sd_hi, "high")] + ([(n_lo, sd_lo, "low")] if has_lows else []), start=1):
                    for k, alpha in ((2, 0.07), (1, 0.12)):
                        for i in range(len(dates)):
                            fig_daily.add_shape(type="rect", x0=i - 0.5, x1=i + 0.5, y0=mid[i] - k * sd[i], y1=mid[i] + k * sd[i],
                                                fillcolor=f"rgba(128,128,128,{alpha})", line=dict(width=0), layer="below", row=row, col=1)
                    for i in range(len(dates)):
                        fig_daily.add_shape(type="line", x0=i - 0.5, x1=i + 0.5, y0=mid[i], y1=mid[i], layer="below",
                                            line=dict(color="rgba(128,128,128,0.85)", width=1.5, dash="dot"), row=row, col=1)
                # Legend entries for the bands (shapes don't get any).
                for k, alpha in ((1, 0.12), (2, 0.07)):
                    fig_daily.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"Normal ±{k}σ",
                                                   marker=dict(size=12, symbol="square", color=f"rgba(128,128,128,{alpha + 0.15})")), row=1, col=1)
                fig_daily.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="NCEI normal",
                                               line=dict(color="rgba(128,128,128,0.85)", width=1.5, dash="dot")), row=1, col=1)
            st.plotly_chart(fig_daily, use_container_width=True)
            if normals_df is not None and "Grand Ensemble" in daily_ens_highs:
                def ge_median(daily_ens):
                    df_g = daily_ens["Grand Ensemble"]
                    return np.array([float(grand_stats(df_g.loc[[d]])[0.5][0]) if d in df_g.index else np.nan for d in dates])
                st.markdown("**Departure from normal — Grand Ensemble median** (orange warmer, blue colder; σ = NCEI standard deviation for that date)")
                st.caption("Highs")
                st.markdown(departure_chips_html([date_labels[d] for d in dates], ge_median(daily_ens_highs), n_hi, sd_hi), unsafe_allow_html=True)
                if has_lows and "Grand Ensemble" in daily_ens_lows:
                    st.caption("Lows")
                    st.markdown(departure_chips_html([date_labels[d] for d in dates], ge_median(daily_ens_lows), n_lo, sd_lo), unsafe_allow_html=True)

    # --- TAB 3: SUMMARY DATA TABLE & CSV DOWNLOAD ---
    with tab3:
        if var_cfg.get("daily_agg") is None:
            st.info(f"A daily summary table isn't available for {var_cfg['label']}.")
        else:
            summary_rows = []
            dates = list(daily_det_highs.index)
    
            for d in dates:
                date_obj = pd.to_datetime(d)
                row = {"Date": date_obj.strftime("%a %b %d, %Y")}
        
                # Populate deterministic run data dynamically
                for det_col in daily_det_highs.columns:
                    if selected_var_key in ("temperature_2m", "apparent_temperature") and det_col in daily_det_lows.columns and d in daily_det_lows.index:
                        low_val = daily_det_lows.loc[d, det_col]
                        high_val = daily_det_highs.loc[d, det_col]
                        row[f"{det_col} (L/H)"] = ("—" if pd.isna(low_val) or pd.isna(high_val)
                                                   else f"{low_val:.1f}° / {high_val:.1f}°F")
                    else:
                        v = daily_det_highs.loc[d, det_col]
                        row[det_col] = "—" if pd.isna(v) else round(v, 2)
                
                for ens_name in ["EPS", "AIFS", "GEFS", "WeatherNext"]:
                    if ens_name in daily_ens_highs and d in daily_ens_highs[ens_name].index:
                        high_vals = daily_ens_highs[ens_name].loc[d].values
                        if selected_var_key in ("temperature_2m", "apparent_temperature") and ens_name in daily_ens_lows and d in daily_ens_lows[ens_name].index:
                            low_vals = daily_ens_lows[ens_name].loc[d].values
                            row[f"{ens_name} Med (L/H)"] = f"{np.median(low_vals):.1f}° / {np.median(high_vals):.1f}°F"
                        else:
                            row[f"{ens_name} Median"] = round(float(np.median(high_vals)), 2)
                
                if "Grand Ensemble" in daily_ens_highs and d in daily_ens_highs["Grand Ensemble"].index:
                    # Equal share per model family (see equal_share_weights).
                    g_hi = {k: float(v[0]) for k, v in grand_stats(daily_ens_highs["Grand Ensemble"].loc[[d]]).items()}
                    if selected_var_key in ("temperature_2m", "apparent_temperature") and "Grand Ensemble" in daily_ens_lows and d in daily_ens_lows["Grand Ensemble"].index:
                        g_lo_med = float(grand_stats(daily_ens_lows["Grand Ensemble"].loc[[d]])[0.5][0])
                        row["Grand Ens Med (L/H)"] = f"{g_lo_med:.1f}° / {g_hi[0.5]:.1f}°F"
                        row["High IQR Spread"] = f"{g_hi[0.25]:.1f}° to {g_hi[0.75]:.1f}°F"
                    else:
                        row["Grand Ens Median"] = round(g_hi[0.5], 2)
                        row["Consensus IQR"] = f"{g_hi[0.25]:.2f} to {g_hi[0.75]:.2f} {var_cfg['unit']}"
            
                summary_rows.append(row)
        
            df_summary_table = pd.DataFrame(summary_rows)
    
            st.subheader(f"Daily Consensus Summary Table ({var_cfg['unit']})")
            st.dataframe(df_summary_table, use_container_width=True, hide_index=True)
    
            csv = df_summary_table.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Daily Summary CSV",
                data=csv,
                file_name=f"weather_consensus_{selected_var_key}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )


    # --- TAB 4: HOURLY GRID ---
    with tab4:
        GRID_HOURS = 48
        grid_cfg = var_cfg.get("grid")
        unit = var_cfg["unit"]

        if grid_cfg is None:
            st.info(f"An hourly grid isn't available for {var_cfg['label']}.")
        else:
            st.subheader(f"Hourly {var_cfg['label']} Grid ({unit})")
            st.caption(
                f"Next {GRID_HOURS} hours, station-local time. Ensemble families show the median. "
                "One color scale is shared across all models."
                + (" Values are a running total from the current hour." if grid_cfg.get("cumulative") else "")
            )

            color_by_departure = False
            if normals_hourly is not None:
                color_by_departure = st.radio(
                    "Color cells by", ["Temperature", "Departure from normal (°F)"], horizontal=True, key="grid_color_mode"
                ) != "Temperature"
            grid_start = station_now_local(dev_mode, utc_offset_seconds).floor('h')

            df_grid = build_hourly_grid(df_det_active, hourly_summaries, grid_start, hours=GRID_HOURS)
            if grid_cfg.get("cumulative") and not df_grid.empty:
                df_grid = df_grid.cumsum(axis=1)
            decimals = grid_cfg.get("decimals", 0)
            cell_font = dict(size=10 if decimals else 11)

            def format_cell(v):
                """Short labels that fit the narrow hourly cells: whole numbers
                from 10 up, "0" for zero, and no leading zero below 1 (".25")."""
                if np.isnan(v):
                    return ""
                if decimals == 0 or abs(v) >= 10:
                    return f"{v:.0f}"
                text = f"{v:.{decimals}f}"
                if float(text) == 0:
                    return "0"
                return text.replace("0.", ".", 1) if abs(v) < 1 else text

            def format_cells(values):
                return [[format_cell(v) for v in row] for row in np.asarray(values, dtype=float)]

            if df_grid.empty:
                st.info(f"No {var_cfg['label'].lower()} data is available for the next {GRID_HOURS} hours.")
            else:
                times = list(df_grid.columns)
                models = list(df_grid.index)
                z = df_grid.values.astype(float)

                # Models that returned nothing for this variable (e.g. AIFS and
                # WeatherNext for gusts): say so rather than dropping them silently.
                missing = [n for n in list(DET_MODEL_SLUGS) + ENS_ORDER if n not in models]
                if missing and not dev_mode:
                    st.caption(f"No data for this variable from: {', '.join(missing)}")

                # make_subplots lets the spread row use its own (neutral) color
                # scale without sharing the variable's one.
                show_spread = len(models) > 1
                fig_grid = make_subplots(
                    rows=2 if show_spread else 1, cols=1, shared_xaxes=True,
                    row_heights=[len(models) + (1 if normals_hourly is not None else 0), 1.2] if show_spread else [1],
                    vertical_spacing=0.04
                )
                # Optional NCEI hourly-normal row on top (same temperature scale), and an
                # optional departure-from-normal (°F) coloring.
                z_show, y_show, hover_dep = z, models, None
                z_color, scale, zmin, zmax, cbar_title = z, grid_cfg["colorscale"], None, None, unit
                if normals_hourly is not None:
                    n_row, n_p10, n_p90 = normal_hourly(normals_hourly, pd.DatetimeIndex(times))
                    z_show = np.vstack([n_row, z])
                    y_show = ["NCEI normal"] + models
                    z_color = z_show
                    dev = z_show - n_row

                    def dep_note(i, j):
                        if i == 0:
                            return f"<br>10th–90th percentile: {n_p10[j]:.0f}–{n_p90[j]:.0f} {unit}"
                        outside = " (outside the normal 10th–90th range)" if (z_show[i, j] < n_p10[j] or z_show[i, j] > n_p90[j]) else ""
                        return f"<br>Normal {n_row[j]:.0f} · {dev[i, j]:+.0f}°{outside}"
                    hover_dep = [[f"{y_show[i]}<br>{times[j]:%a %b %d, %I:%M %p}<br><b>{z_show[i, j]:.0f} {unit}</b>" + dep_note(i, j)
                                  for j in range(len(times))] for i in range(len(y_show))]
                    if color_by_departure:
                        z_color = dev
                        scale = [[0, "#2166AC"], [0.25, "#92C5DE"], [0.5, "#F7F7F7"], [0.75, "#F4A582"], [1, "#B2182B"]]
                        lim = max(10.0, float(np.ceil(np.nanmax(np.abs(dev)) / 5) * 5))
                        zmin, zmax, cbar_title = -lim, lim, "°F vs. normal"
                if zmin is None:
                    zmin = grid_cfg.get("zmin", float(np.nanmin(z_color)))
                    zmax = max(float(np.nanmax(z_color)), float(grid_cfg.get("zmax_floor", -np.inf)))
                fig_grid.add_trace(go.Heatmap(
                    x=times, y=y_show, z=z_color, text=format_cells(z_show),
                    colorscale=scale, zmin=zmin, zmax=zmax,
                    xgap=1, ygap=1,
                    texttemplate="%{text}", textfont=cell_font,
                    colorbar=dict(title=cbar_title, len=0.8, y=1, yanchor="top"),
                    **({"customdata": hover_dep, "hovertemplate": "%{customdata}<extra></extra>"} if hover_dep is not None else
                       {"hovertemplate": f"%{{y}}<br>%{{x|%a %b %d, %I:%M %p}}<br><b>%{{z:.{decimals + 1}f}} {unit}</b><extra></extra>"})
                ), row=1, col=1)

                if show_spread:
                    spread = np.nanmax(z, axis=0) - np.nanmin(z, axis=0)
                    fig_grid.add_trace(go.Heatmap(
                        x=times, y=["Spread (max − min)"], z=[spread], text=format_cells([spread]),
                        colorscale="Greys", zmin=0,
                        zmax=max(float(np.nanmax(spread)), float(grid_cfg["spread_floor"])),
                        xgap=1, ygap=1,
                        texttemplate="%{text}", textfont=cell_font,
                        showscale=False,
                        hovertemplate=f"Model spread<br>%{{x|%a %b %d, %I:%M %p}}<br><b>%{{z:.{decimals + 1}f}} {unit}</b><extra></extra>"
                    ), row=2, col=1)

                fig_grid.update_yaxes(autorange="reversed", showline=False, showgrid=False, tickfont=dict(size=12))
                fig_grid.update_xaxes(
                    tickformat="%a %m/%d %I%p", tickangle=-45, automargin=True,
                    dtick=3 * 60 * 60 * 1000, showgrid=False, showline=False
                )
                if show_spread:
                    fig_grid.update_xaxes(showticklabels=False, row=1, col=1)

                # Thin divider at each local midnight (cell edge = half an hour before).
                for t in times:
                    if t.hour == 0 and t != times[0]:
                        edge = t - pd.Timedelta(minutes=30)
                        fig_grid.add_shape(
                            type="line", xref="x", yref="paper", x0=edge, x1=edge, y0=0, y1=1,
                            line=dict(color="rgba(128, 128, 128, 0.9)", width=2)
                        )

                fig_grid.update_layout(
                    height=110 + 42 * (len(models) + (1 if show_spread else 0) + (1 if normals_hourly is not None else 0)) + 90,
                    margin=dict(l=10, r=10, t=20, b=10)
                )
                st.plotly_chart(fig_grid, use_container_width=True)

                # Fixed-length block totals (same block length and start hour as the Accumulation tab, which holds the controls).
                if grid_cfg.get("cumulative"):
                    g_window = st.session_state.get("acc_window", 6)
                    g_first = station_now_local(dev_mode, utc_offset_seconds).ceil('h')
                    g_start = g_first + pd.Timedelta(hours=st.session_state.get("acc_offset", 0))
                    g_blocks = max(2, min(int(np.ceil(GRID_HOURS / g_window)), 8))
                    bt = block_total_table(df_det_active, dict_ens_active, g_start, g_window, g_blocks)
                    bt = bt.loc[[m for m in models if m in bt.index] + (["Grand Ensemble"] if "Grand Ensemble" in bt.index and "Grand Ensemble" not in models else [])]
                    if not bt.empty and bt.notna().any().any():
                        zb = bt.values.astype(float)
                        fig_blk = go.Figure(go.Heatmap(
                            x=list(bt.columns), y=list(bt.index), z=zb, text=format_cells(zb),
                            texttemplate="%{text}", textfont=dict(size=13), colorscale=grid_cfg["colorscale"], zmin=0,
                            zmax=max(float(np.nanmax(zb)), float(grid_cfg.get("zmax_floor", 0)), 1e-9), xgap=2, ygap=1,
                            colorbar=dict(title=f"{g_window}-h total ({unit})", len=0.8, y=1, yanchor="top"),
                            hovertemplate=f"%{{y}}<br>%{{x}}<br><b>%{{z:.{decimals + 1}f}} {unit}</b><extra></extra>"))
                        fig_blk.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(size=12))
                        fig_blk.update_xaxes(side="top", showgrid=False)
                        fig_blk.update_layout(title=dict(text=f"{g_window}-hour block totals from {g_start:%a %b %d %I %p} ({unit})", font=dict(size=16)),
                                              height=150 + 38 * len(bt), margin=dict(l=10, r=10, t=90, b=10))
                        st.plotly_chart(fig_blk, use_container_width=True)
                        st.caption("Totals for fixed blocks; change the block length and start hour in the 💧 Accumulation tab. Ensemble families show the median of their members' block totals.")


    # --- TAB 5: TRENDS (TEMPERATURE) ---
    with tab5:
        st.subheader("Temperature Trends")
        st.caption(
            f"How each model's temperature forecast has changed over the last {PREVIOUS_RUN_DAYS} days of runs. "
            "Always air temperature, regardless of the sidebar variable. A run's forecast for a day comes from "
            "Open-Meteo's Previous Runs data: the forecast made N days before each hour, N = days between run and target."
        )
        if not prev_runs:
            st.info(f"Previous-run data isn't available right now. ({prev_runs_err})")
        else:
            today = station_now_local(dev_mode, utc_offset_seconds).normalize()
            day_lbl = lambda d: d.strftime("%a %m/%d")
            target_days = [today + pd.Timedelta(days=i) for i in range(7)]
            run_days = [today - pd.Timedelta(days=i) for i in range(PREVIOUS_RUN_DAYS - 1, -1, -1)]
            has_ens_trend = not archive_daily.empty

            c1, c2 = st.columns([2, 1])
            value_mode = c1.radio("Value", ["High", "Low", "Specific hour"], horizontal=True, key="trend_value")
            how = {"High": "max", "Low": "min"}.get(value_mode)
            if how is None:
                how = c2.selectbox("Local hour", list(range(24)), index=16, key="trend_hour",
                                   format_func=lambda hr: pd.Timestamp(2000, 1, 1, hr).strftime("%I %p").lstrip("0"))
            value_lbl = {"max": "HIGH", "min": "LOW"}.get(how) or pd.Timestamp(2000, 1, 1, how).strftime("%I %p").lstrip("0")
            ens_ok = has_ens_trend and how in ("max", "min")

            # A. Trend grid: target days x runs, with change vs. the previous run.
            model_options = list(prev_runs) + (["Grand Ensemble"] if ens_ok else [])
            trend_model = st.selectbox("Model", model_options, key="trend_model")

            def trend_cell(target_day, run_day):
                if trend_model == "Grand Ensemble":
                    stats = grand_trend_value(archive_daily, target_day, run_day, how)
                    return np.nan if stats is None else stats[0.5]
                return run_forecast_value(prev_runs[trend_model], target_day, run_day, today, how)

            z = np.array([[trend_cell(d, r) for r in run_days] for d in target_days], dtype=float)
            delta = z[:, -1] - z[:, -2]
            arrows = ["" if np.isnan(v) else ("▲" if v > 0.5 else "▼" if v < -0.5 else "•") + f"{abs(v):.0f}" for v in delta]
            fig_trend = make_subplots(rows=1, cols=2, column_widths=[0.88, 0.12], shared_yaxes=True, horizontal_spacing=0.01)
            fig_trend.add_trace(go.Heatmap(
                z=z, x=[day_lbl(r) for r in run_days], y=[day_lbl(d) for d in target_days],
                text=[["" if np.isnan(v) else f"{v:.0f}" for v in row] for row in z], texttemplate="%{text}",
                textfont=dict(size=14), colorscale=WEATHER_VARS["temperature_2m"]["grid"]["colorscale"],
                xgap=2, ygap=2, colorbar=dict(title="°F", x=1.02),
                hovertemplate="Target %{y}<br>Run %{x}<br><b>%{z:.1f}°F</b><extra></extra>"
            ), 1, 1)
            fig_trend.add_trace(go.Heatmap(
                z=delta[:, None], x=["Δ vs prev run"], y=[day_lbl(d) for d in target_days],
                text=[[a] for a in arrows], texttemplate="%{text}", textfont=dict(size=14),
                colorscale="RdBu_r", zmid=0, zmin=-6, zmax=6, showscale=False, xgap=2, ygap=2,
                hovertemplate="%{y}: %{z:+.1f}°F vs previous run<extra></extra>"
            ), 1, 2)
            fig_trend.update_yaxes(autorange="reversed", title_text="Target day", row=1, col=1)
            fig_trend.update_xaxes(side="top", row=1, col=1)
            fig_trend.update_xaxes(side="top", row=1, col=2)
            fig_trend.update_layout(
                title=dict(text=f"{trend_model} forecast {value_lbl} (°F) by run date (columns, latest at right)", font=dict(size=18)),
                height=440, margin=dict(t=110, l=10, r=10, b=10)
            )
            st.plotly_chart(fig_trend, use_container_width=True)

            st.divider()

            # B. dprog/dt: one target day, every model's forecast by run date.
            dprog_days = [today + pd.Timedelta(days=i) for i in range(1, 8)]
            target = st.selectbox("Target day", dprog_days, index=2, format_func=day_lbl, key="trend_target")
            dprog_runs = [target - pd.Timedelta(days=n) for n in range(PREVIOUS_RUN_DAYS, -1, -1)
                          if target - pd.Timedelta(days=n) <= today]
            x_lbls = [day_lbl(r) for r in dprog_runs]
            fig_dprog = go.Figure()
            if ens_ok:
                ens = [grand_trend_value(archive_daily, target, r, how) for r in dprog_runs]
                pts = [(x, e) for x, e in zip(x_lbls, ens) if e is not None]
                if pts:
                    xs = [x for x, _ in pts]
                    fig_dprog.add_trace(go.Scatter(
                        x=xs + xs[::-1], y=[e[0.75] for _, e in pts] + [e[0.25] for _, e in pts][::-1],
                        fill="toself", line=dict(width=0), mode="lines",
                        fillcolor="rgba(255, 255, 255, 0.15)" if is_dark_theme() else "rgba(0, 0, 0, 0.15)",
                        name="Grand Ensemble IQR", hoverinfo="skip"
                    ))
                    fig_dprog.add_trace(go.Scatter(
                        x=xs, y=[e[0.5] for _, e in pts], mode="lines+markers", name="Grand Ensemble (Median)",
                        line=dict(color=model_color("Grand Ensemble"), width=3, dash="dash"),
                        hovertemplate="Grand Ensemble<br>Run %{x}: <b>%{y:.0f}°F</b><extra></extra>"
                    ))
            for model_name, df_runs in prev_runs.items():
                fig_dprog.add_trace(go.Scatter(
                    x=x_lbls, y=[run_forecast_value(df_runs, target, r, today, how) for r in dprog_runs],
                    mode="lines+markers", name=model_name,
                    line=dict(color=model_color(model_name), width=3), marker=dict(size=9),
                    hovertemplate=f"{model_name}<br>Run %{{x}}: <b>%{{y:.0f}}°F</b><extra></extra>"
                ))
            fig_dprog.update_layout(
                title=dict(text=f"Forecast {value_lbl} for {target:%a %m/%d} by run date", font=dict(size=18)),
                # Pin run-date order: the ensemble trace can start later than the
                # deterministic ones, which would otherwise append early runs at the end.
                xaxis=dict(title="Run date", type="category", categoryorder="array", categoryarray=x_lbls, **AXIS_STYLE),
                yaxis=dict(title="Temperature (°F)", **AXIS_STYLE),
                height=450, hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_dprog, use_container_width=True)
            if has_ens_trend and not ens_ok:
                st.caption("The Grand Ensemble trend covers daily highs and lows only (the archive doesn't keep hourly members).")
            elif not has_ens_trend and not dev_mode and loc_mode == "Airport Code" and airport_input in ARCHIVE_STATIONS:
                st.caption("The Grand Ensemble trend will appear once the daily forecast archive has a run or two of history.")


    # --- TAB 6: ACCUMULATION (PRECIPITATION AND SNOWFALL) ---
    if show_accum:
        with tabs[5]:
            st.subheader(f"{var_cfg['label']} accumulation")
            dec = var_cfg.get("grid", {}).get("decimals", 2)
            unit = var_cfg["unit"]
            now_acc = station_now_local(dev_mode, utc_offset_seconds)
            first_start = now_acc.ceil('h')                      # the next hour on the clock
            data_end = df_det_active['time'].max()
            for _n, _d in dict_ens_active.items():
                if _n != "Grand Ensemble":
                    data_end = max(data_end, _d['time'].max())
            max_offset = int(max(0, min(120, (data_end - first_start) / pd.Timedelta(hours=1) - 3)))
            c1, c2 = st.columns([1, 3])
            with c1:
                window_h = st.radio("Block length", [3, 6, 12, 24], index=1, horizontal=True, format_func=lambda h: f"{h} h", key="acc_window")
            with c2:
                if st.session_state.get("acc_offset") not in range(max_offset + 1):
                    st.session_state["acc_offset"] = 0              # first visit: the next upcoming hour
                offset = st.select_slider("Start of the first block", options=list(range(max_offset + 1)), key="acc_offset",
                                          format_func=lambda k: f"{(first_start + pd.Timedelta(hours=k)):%a %b %d %I %p} ({'next hour' if k == 0 else f'+{k} h'})")
            start = first_start + pd.Timedelta(hours=offset)
            n_blocks = max(3, int(np.ceil(72 / window_h)))
            n_blocks = min(n_blocks, int(((data_end - start) / pd.Timedelta(hours=1)) // window_h) or 1)
            starts, det_blocks = accumulation_blocks(df_det_active, start, window_h, n_blocks)

            labels = [block_label(s, window_h) for s in starts]

            # Ensemble blocks (members) and per-family medians; Grand Ensemble summarized with equal-share weights.
            fam_blocks, fam_cum, fam_times = {}, {}, None
            for name in ENS_ORDER:
                if name == "Grand Ensemble" or name not in dict_ens_active:
                    continue
                _, fam_blocks[name] = accumulation_blocks(dict_ens_active[name], start, window_h, n_blocks)
            grand_df = dict_ens_active.get("Grand Ensemble")
            if grand_df is not None:
                _, grand_blocks = accumulation_blocks(grand_df, start, window_h, n_blocks)
                g = grand_stats(grand_blocks)
                grand_med, grand_q25, grand_q75 = g[0.5], g[0.25], g[0.75]
                cum_t, grand_cum = running_total(grand_df, start)
                gcum = grand_stats(grand_cum)
            fig_acc = make_subplots(rows=2, cols=1, vertical_spacing=0.18, row_heights=[0.5, 0.5],
                                    subplot_titles=(f"{window_h}-hour totals ({unit})", f"Running total from {start:%a %b %d %I %p} ({unit})"))
            if grand_df is not None:
                fig_acc.add_trace(go.Bar(x=labels, y=grand_med, name="Grand Ensemble (median)", marker_color=model_color("Grand Ensemble"), legendgroup="Grand Ensemble",
                                         error_y=dict(type="data", symmetric=False, array=np.nan_to_num(grand_q75 - grand_med), arrayminus=np.nan_to_num(grand_med - grand_q25), thickness=1.5),
                                         hovertemplate="%{x}<br><b>Grand Ensemble</b> median %{y:." + str(dec) + "f} " + unit + "<extra>IQR as error bar</extra>"), row=1, col=1)
            for col in [c for c in det_blocks.columns]:
                fig_acc.add_trace(go.Bar(x=labels, y=det_blocks[col], name=col, marker_color=model_color(col), legendgroup=col,
                                         hovertemplate="%{x}<br><b>" + col + "</b> %{y:." + str(dec) + "f} " + unit + "<extra></extra>"), row=1, col=1)
            det_t, det_cum = running_total(df_det_active, start)
            for col in det_cum.columns:
                fig_acc.add_trace(go.Scatter(x=det_t, y=det_cum[col], mode="lines", name=col, line=dict(color=model_color(col), width=3), legendgroup=col, showlegend=False,
                                             hovertemplate="%{x|%a %I %p}<br><b>" + col + "</b> %{y:." + str(dec) + "f} " + unit + "<extra></extra>"), row=2, col=1)
            for name, fb in fam_blocks.items():
                t_f, cum_f = running_total(dict_ens_active[name], start)
                fig_acc.add_trace(go.Scatter(x=t_f, y=cum_f.median(axis=1), mode="lines", name=f"{name} (median)", line=dict(color=model_color(name), width=2, dash="dash"),
                                             legendgroup=name, hovertemplate="%{x|%a %I %p}<br><b>" + name + "</b> median %{y:." + str(dec) + "f} " + unit + "<extra></extra>"), row=2, col=1)
            if grand_df is not None:
                fig_acc.add_trace(go.Scatter(x=cum_t, y=gcum[0.75], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False), row=2, col=1)
                fig_acc.add_trace(go.Scatter(x=cum_t, y=gcum[0.25], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(128,128,128,0.2)",
                                             name="Grand Ensemble IQR", hoverinfo="skip"), row=2, col=1)
                fig_acc.add_trace(go.Scatter(x=cum_t, y=gcum[0.5], mode="lines", name="Grand Ensemble (median)", line=dict(color=model_color("Grand Ensemble"), width=3.5),
                                             legendgroup="Grand Ensemble", showlegend=False,
                                             hovertemplate="%{x|%a %I %p}<br><b>Grand Ensemble</b> median %{y:." + str(dec) + "f} " + unit + "<extra></extra>"), row=2, col=1)
            for s in starts:   # block edges on the running-total panel
                fig_acc.add_vline(x=s, line=dict(color="rgba(128,128,128,0.45)", width=1, dash="dot"), row=2, col=1)
            fig_acc.update_layout(barmode="group", height=820, margin=dict(l=10, r=10, t=60, b=10), hovermode="closest",
                                  legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
            fig_acc.update_yaxes(rangemode="tozero", **AXIS_STYLE)
            fig_acc.update_xaxes(**AXIS_STYLE)
            fig_acc.update_xaxes(tickformat="%a %I%p", tickangle=-45, row=2, col=1)
            st.plotly_chart(fig_acc, use_container_width=True)

            # Table of block totals for every model, plus the Grand Ensemble's chance of reaching a few amounts.
            table = {"Total": {}}
            rows = {}
            for col in det_blocks.columns:
                rows[col] = det_blocks[col].to_numpy()
            for name, fb in fam_blocks.items():
                rows[f"{name} (median)"] = fb.median(axis=1).to_numpy()
            if grand_df is not None:
                rows["Grand Ensemble (median)"] = grand_med
            df_tab = pd.DataFrame(rows, index=labels).T.astype(float)
            df_tab["Total"] = df_tab.sum(axis=1, min_count=1).where(df_tab.notna().all(axis=1))
            st.dataframe(df_tab.map(lambda v: "—" if pd.isna(v) else f"{v:.{dec}f}"), use_container_width=True)
            if grand_df is not None:
                thresholds = (1, 3, 6) if var_cfg["label"].startswith("Snowfall") else (0.1, 0.25, 0.5)
                ex = block_exceedance(grand_blocks, thresholds)
                df_ex = pd.DataFrame({f"≥ {t:g} {unit}": v for t, v in ex.items()}, index=labels).T.astype(float)
                st.caption("Grand Ensemble chance of reaching each amount within a block (each ensemble family an equal share):")
                st.dataframe(df_ex.map(lambda v: "—" if pd.isna(v) else f"{v:.0f}%"), use_container_width=True)
            st.caption(f"Blocks are fixed {window_h}-hour windows starting at the hour you pick; the first is the next full hour by default. "
                       "A value stamped 7 PM is the amount that fell from 6 to 7 PM, so the 7 PM–1 AM block adds the stamps 8 PM through 1 AM. "
                       "A model that ends before a block does (RRFS, for example) shows a dash for it rather than a partial total.")


# ==============================================================================
# HAZARDS VIEW (fog, fog domain map, drizzle, freezing drizzle)
# ==============================================================================

if view == "Hazards":
    # --- HAZARDS VIEW: FOG TAB ---
    # Shared timeline for all three tabs: 12 h back from the latest observation
    # hour (which is also the first forecast column) and HAZARD_HOURS ahead.
    now_hour = station_now_local(dev_mode, utc_offset_seconds).floor('h')
    obs_df, obs_err = None, None
    if dev_mode:
        obs_df = generate_mock_metar_history(now_hour)
    elif loc_mode == "Airport Code":
        obs_df, obs_err = fetch_metar_history(airport_input, utc_offset_seconds)
    else:
        obs_err = "the Observed row needs an airport code"
    has_obs = obs_df is not None and len(obs_df) > 0
    anchor = obs_df.index.max() if has_obs else now_hour
    anchor_label = f"latest obs {anchor:%I %p}" if has_obs else f"now {anchor:%I %p}"
    window = pd.date_range(anchor - pd.Timedelta(hours=HAZARD_PAST_HOURS), anchor + pd.Timedelta(hours=HAZARD_HOURS), freq='h')
    ai = HAZARD_PAST_HOURS  # index of the anchor column; forecast periods are listed from here on
    past_note = ("Columns before the dashed line show each model's most recent run (not the forecast made earlier). "
                 "The Observed row is the station's METARs: " if has_obs else "")
    fog_tab, domain_tab, drizzle_tab, fzdz_tab = st.tabs(["🌫️ Fog", "🗺️ Fog Domain", "🌦️ Drizzle", "🧊 Freezing Drizzle"])
    with fog_tab:
        st.subheader(f"Fog Potential — {HAZARD_PAST_HOURS} h back, next {HAZARD_HOURS} h")
        st.caption(
            f"Visibility tiers: mist < {FOG_TIERS['mist_mi']:g} mi, fog ≤ {FOG_TIERS['fog_mi']:g} mi, "
            f"dense ≤ {FOG_TIERS['dense_mi']:g} mi (NWS Dense Fog Advisory). "
            f"GEFS % = share of members with fog; Signals = share of models/members with dew-point spread ≤ "
            f"{FOG_TIERS['spread_f']:g}°F and wind ≤ {FOG_TIERS['wind_mph']:g} mph (each model family an equal share). "
            "Overall = average of the rows; dense only when two rows agree."
        )
        fog_rows, fog_ev = build_fog_rows(window, fog_inputs, dict_det, dict_ens)
        missing_rows = [r for r in ("NBM vis", "GEFS %", "RRFS vis", "Signals") if r not in fog_rows]
        if not fog_rows:
            st.info("No fog inputs are available for this location right now.")
        else:
            labels = list(fog_rows)
            z = np.vstack([fog_rows[r] for r in labels])

            def fmt(v, spec, suffix=""):
                return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:{spec}}{suffix}"

            hover = []
            for r in labels:
                row_text = []
                for i, t in enumerate(window):
                    lvl = fog_rows[r][i]
                    parts = [f"<b>{r}</b> · {t:%a %b %d %I %p}", f"Level: {'—' if np.isnan(lvl) else FOG_LEVELS[int(lvl)]}"]
                    if "spread" in fog_ev:
                        parts.append(f"Dew-point spread (median): {fmt(fog_ev['spread'][i], '.1f', '°F')}")
                        parts.append(f"Wind (median): {fmt(fog_ev['wind'][i], '.0f', ' mph')}")
                    if "low_cloud" in fog_ev:
                        parts.append(f"Low cloud (median): {fmt(fog_ev['low_cloud'][i], '.0f', '%')}")
                    if "nbm_vis" in fog_ev:
                        parts.append(f"NBM vis: {fmt(fog_ev['nbm_vis'][i], '.2f', ' mi')}")
                    if "rrfs_vis" in fog_ev:
                        parts.append(f"RRFS vis: {fmt(fog_ev['rrfs_vis'][i], '.2f', ' mi')}")
                    if "gefs_n" in fog_ev and fog_ev["gefs_n"][i]:
                        parts.append(f"GEFS: {int(fog_ev['gefs_fog'][i])} of {int(fog_ev['gefs_n'][i])} members ≤ {FOG_TIERS['fog_mi']:g} mi")
                    if fog_ev.get("type") and fog_ev["type"][i]:
                        parts.append(f"Likely type: {fog_ev['type'][i]}")
                    row_text.append("<br>".join(parts))
                hover.append(row_text)
            cell_text = [[(fog_ev["type"][i][:1] if r == "Overall" and fog_ev.get("type") and fog_ev["type"][i] not in ("", "Unclear") else "")
                          for i in range(len(window))] for r in labels]

            # Discrete 5-step scale: none (faint gray) -> dense (deep red). The
            # Observed row uses the same scale, from METAR visibility.
            steps = ["rgba(128, 128, 128, 0.12)", "#FFE08A", "#FDAE61", "#F46D43", "#B2182B"]
            observed = build_observed_row("fog", window, anchor, obs_df) if has_obs else None
            fig_fog = render_hazard_heatmap(window, anchor, anchor_label, labels, z, hover, steps, FOG_LEVELS, "Fog",
                                            cell_text=cell_text, observed=observed, obs_steps=steps, obs_dark_from=3)
            st.plotly_chart(fig_fog, use_container_width=True)
            st.caption("Overall row letters: R = likely radiation fog (night, light wind), A = likely advection fog (5–15 mph).")

            if has_obs:
                st.caption(past_note + "fog colors use the forecast scale (dense ≤ ¼ mi, fog ≤ 1 mi, mist < 3 mi). "
                           + observed_summary("fog (visibility ≤ 1 mi)", observed, fog_rows["Overall"][:ai + 1], 3))
            episodes = fog_episodes(window[ai:], fog_rows["Overall"][ai:], fog_ev.get("type", [""] * len(window))[ai:])
            if episodes:
                st.markdown("**Fog potential periods**")
                for start, end, peak, kind in episodes:
                    span = f"{start:%a %I %p}" if start == end else f"{start:%a %I %p} – {end:%a %I %p}"
                    st.markdown(f"- {span}: peak **{FOG_LEVELS[peak]}**" + (f", likely {kind.lower()}" if kind != "Unclear" else ""))
            else:
                st.markdown("No fog potential flagged in the next 72 hours.")

        notes = []
        if missing_rows:
            notes.append(f"Not shown (no data for this location/time): {', '.join(missing_rows)}.")
        if fog_errors:
            notes.append("Source errors: " + "; ".join(fog_errors))
        if obs_err and not has_obs:
            notes.append(f"Observations unavailable: {obs_err}.")
        if notes:
            st.caption(" ".join(notes))
        st.caption(
            "These models are 3–25 km grids and fog is notoriously hard to forecast; treat a flag as a prompt to "
            "check soundings and observations, not a forecast."
        )

    # --- HAZARDS VIEW: DRIZZLE AND FREEZING DRIZZLE TABS ---
    def render_drizzle_tab(kind):
        T = DRIZZLE_TIERS
        freezing = kind == "fzdz"
        st.subheader(f"{'Freezing Drizzle' if freezing else 'Drizzle'} Potential — {HAZARD_PAST_HOURS} h back, next {HAZARD_HOURS} h")
        if freezing:
            st.caption(
                f"Each model/member needs a surface at or below {T['fz_sfc_f']:g}°F (models run slightly warm near freezing), a saturated low layer "
                f"(RH ≥ {T['rh_low']:g}% at 925 mb and ≥ {T['rh_mid']:g}% at 850 mb) and light model precip (≤ {T['light_precip_in']:g} in/h). It is then graded by the "
                f"temperature at the top of the saturated layer: warmer than {T['fz_warm_top_c']:g}°C is High, {T['fz_cold_top_c']:g} to {T['fz_warm_top_c']:g}°C Moderate; "
                "a colder top, or only a saturated surface, is Low (cold tops usually mean snow instead). Deterministic rows show the model's tier; "
                "EPS/AIFS/GEFS and Overall average over members/rows. Freezing drizzle is rare, so read these as ingredients, not a probability."
            )
        else:
            st.caption(
                f"Each model/member is scored on a saturated surface (2 m temp − dew point ≤ {T['spread_f']:g}°F), a moist low layer "
                f"(RH ≥ {T['rh_low']:g}% at 925 mb, ≥ {T['rh_mid']:g}% at 850 mb) and light model precip (≤ {T['light_precip_in']:g} in/h). "
                f"Over 4 winters of GFS vs. KCMH METARs, hours rated Low / Moderate / High had drizzle reported about "
                f"{100 * DRIZZLE_PROB[1]:.0f}% / {100 * DRIZZLE_PROB[2]:.0f}% / {100 * DRIZZLE_PROB[3]:.0f}% of the time (about 1% of all hours). "
                "Deterministic rows show the model's tier; EPS/AIFS/GEFS and Overall average that chance over members/rows. "
                "Real forecasts will do worse than that calibration; it used the models' own short-range data."
            )
        rows, hover_by_row = build_drizzle_rows(window, drizzle_inputs, kind)
        if not rows:
            st.info("No low-level profile data is available for this location right now.")
        else:
            labels = list(rows)
            z = np.vstack([rows[r] for r in labels])
            hover = [hover_by_row[r] for r in labels]
            steps = (["rgba(128, 128, 128, 0.12)", "#F3C9DD", "#DF65B0", "#980043"] if freezing
                     else ["rgba(128, 128, 128, 0.12)", "#C6DBEF", "#6BAED6", "#08519C"])
            dark = "#4A0D2B" if freezing else "#0B2545"
            observed = build_observed_row(kind, window, anchor, obs_df) if has_obs else None
            fig = render_hazard_heatmap(window, anchor, anchor_label, labels, z, hover, steps, DRIZZLE_LEVELS,
                                        "Freezing drizzle" if freezing else "Drizzle", observed=observed,
                                        obs_steps=["rgba(128, 128, 128, 0.12)", "#E9D8A6", dark], obs_dark_from=2)
            st.plotly_chart(fig, use_container_width=True)

            word = "freezing drizzle" if freezing else "drizzle"
            if has_obs:
                st.caption(past_note + f"dark = {'FZDZ' if freezing else 'DZ'} reported, tan = other weather reported, gray = none. "
                           + observed_summary(f"{'FZDZ' if freezing else 'DZ'} ({word})", observed, rows["Overall"][:ai + 1], 2))
            episodes = fog_episodes(window[ai:], rows["Overall"][ai:], [""] * (len(window) - ai))
            if episodes:
                st.markdown(f"**{word.capitalize()} potential periods**")
                for start, end, peak, _kind in episodes:
                    span = f"{start:%a %I %p}" if start == end else f"{start:%a %I %p} – {end:%a %I %p}"
                    st.markdown(f"- {span}: peak **{DRIZZLE_LEVELS[peak]}**")
            else:
                st.markdown(f"No {word} potential flagged in the next 72 hours.")
        notes = []
        if drizzle_errors:
            notes.append("Source errors: " + "; ".join(drizzle_errors))
        if obs_err and not has_obs:
            notes.append(f"Observations unavailable: {obs_err}.")
        if not dev_mode:
            notes.append("RRFS and GFS resolve 975/950/900 mb; ECMWF and the ensembles only 1000/925/850/700 mb, "
                         "so their shallow layers are crude (RRFS is also limited to its first ~3.5 days).")
        if notes:
            st.caption(" ".join(notes))
        st.caption(
            "Models handle drizzle poorly (it forms in layers they barely resolve and the QPF is tiny). "
            "Treat a flag as a prompt to check soundings, ceilings and observations, not a forecast."
        )

    with drizzle_tab:
        render_drizzle_tab("drizzle")
    with fzdz_tab:
        render_drizzle_tab("fzdz")

    # --- HAZARDS VIEW: FOG DOMAIN TAB ---
    with domain_tab:
        st.subheader("Fog Domain — central Ohio and the surrounding river valleys")
        if dev_mode and "FOG_DOMAIN_URL" not in os.environ:  # Dev Mode uses mock data unless a data location is given explicitly
            domain_data, domain_err = generate_mock_fog_domain(), None
            domain_obs, domain_obs_err = generate_mock_domain_metars(), None
        else:
            domain_data, domain_err = fetch_fog_domain()
            domain_obs, domain_obs_err = fetch_domain_metars()
        if domain_err or not domain_data:
            st.info("The Fog Domain data isn't available yet. It is published by the 'Fog domain extract' GitHub Action "
                    f"(NBM, RRFS, REFS and GFS cropped to this area).{' Details: ' + domain_err if domain_err else ''}")
        else:
            man, mods = domain_data["manifest"], domain_data["models"]
            names = [n for n in FOG_DOMAIN_ORDER if n in mods] + [n for n in mods if n not in FOG_DOMAIN_ORDER]
            label = lambda n: man.get("models", {}).get(n, {}).get("label", n.upper())
            c1, c2 = st.columns(2)
            with c1:
                model = st.radio("Model", names, format_func=label, horizontal=True, key="dom_model")
            d = mods[model]
            has_p = "p_vis_1mi" in d
            metrics = domain_metrics(d)
            with c2:
                metric_label = st.radio("Show", list(metrics), horizontal=True, key=f"dom_metric_{model}")
            metric = metrics[metric_label]
            lat, lon = d["lat"], d["lon"]
            times_local = pd.to_datetime(d["valid_min"].astype("int64") * 60, unit="s") + pd.Timedelta(seconds=utc_offset_seconds)
            levels = domain_levels(d, metric)
            now_local = station_now_local(dev_mode, utc_offset_seconds)
            upcoming = [i for i, t in enumerate(times_local) if t >= now_local.floor('h')]
            default_i = upcoming[0] if upcoming else 0
            extent = domain_fog_share(d)
            peak_i = int(np.argmax(extent[default_i:]) + default_i) if default_i < len(extent) else default_i
            sc1, sc2 = st.columns([5, 1])
            with sc2:
                st.button("⏩ Peak fog hour", key=f"dom_peak_{model}", use_container_width=True, help=f"Jump to {times_local[peak_i]:%a %b %d %I %p}, when {extent[peak_i]:.0f}% of the area has fog (visibility ≤ 1 mi{'' if 'vis_mi' in d else ', or a 50%+ chance of it'})",
                          on_click=lambda: st.session_state.update({f"dom_hour_{model}": peak_i}), disabled=extent[peak_i] < 0.05)
            with sc1:
                hour_key = f"dom_hour_{model}"
                if st.session_state.get(hour_key) not in range(len(times_local)):
                    st.session_state[hour_key] = default_i  # first visit (or a new run with a different length): start at "now"
                ti = st.select_slider("Valid time (local)", options=list(range(len(times_local))),
                                      format_func=lambda i: f"{times_local[i]:%a %b %d %I %p}", key=hour_key)
            info = man.get("models", {}).get(model, {})
            st.caption(f"{label(model)} run {info.get('cycle_utc', '?')} · published {man.get('generated_utc', '?')} · "
                       f"grid {len(lat)}×{len(lon)} at {man.get('domain', {}).get('step', '?')}° · dots are the latest METARs "
                       "(same color scale, from reported visibility; gray = no fog). Thin gray lines are county borders, blue lines interstates.")

            steps = ["rgba(128, 128, 128, 0.12)", "#FFE08A", "#FDAE61", "#F46D43", "#B2182B"]
            colorscale = []
            for k, c in enumerate(steps):
                colorscale += [(k / len(steps), c), ((k + 1) / len(steps), c)]
            at = lambda f: d[f][ti].astype("float32") if f in d else np.full(levels[ti].shape, np.nan)
            hov_fields = [("vis_mi", "Visibility %.1f mi"), ("p_vis_qmi", "Chance vis ≤ ¼ mi %.0f%%"), ("p_vis_1mi", "Chance vis ≤ 1 mi %.0f%%"),
                          ("spread_f", "Temp − dew point %.1f°F"), ("wind_mph", "Wind %.0f mph")]
            hov_fields = [(f, t) for f, t in hov_fields if f in d]
            custom = np.dstack([at(f) for f, _t in hov_fields])
            custom = np.where(custom >= 255, np.nan, custom)
            hover = "<br>".join(t.replace("%.1f", "%{customdata[" + str(i) + "]:.1f}").replace("%.0f%%", "%{customdata[" + str(i) + "]:.0f}%").replace("%.0f", "%{customdata[" + str(i) + "]:.0f}")
                                for i, (_f, t) in enumerate(hov_fields)) + "<br>%{x:.2f}, %{y:.2f}<extra></extra>"
            fig_map = go.Figure(go.Heatmap(
                z=levels[ti], x=lon, y=lat, zmin=-0.5, zmax=4.5, colorscale=colorscale, customdata=custom, hovertemplate=hover,
                colorbar=dict(tickvals=list(range(5)), ticktext=FOG_LEVELS, title="Fog", len=0.8)
            ))
            for tr in load_map_lines():
                fig_map.add_trace(tr)
            obs_in = [o for o in domain_obs if FOG_DOMAIN_BBOX[0] <= o["lat"] <= FOG_DOMAIN_BBOX[2] and FOG_DOMAIN_BBOX[1] <= o["lon"] <= FOG_DOMAIN_BBOX[3]]
            if obs_in:
                lv = [observed_level("fog", o["wx"], o["vis"]) for o in obs_in]
                fig_map.add_trace(go.Scatter(
                    x=[o["lon"] for o in obs_in], y=[o["lat"] for o in obs_in], mode="markers",
                    marker=dict(size=[5 if l == 0 else 9 + 3 * l for l in lv], color=[steps[int(l)] if l > 0 else "rgba(150,150,150,0.8)" for l in lv],
                                line=dict(color="black", width=1 if any(lv) else 0.5)),
                    text=[f"<b>{o['id']}</b><br>Visibility {'—' if o['vis'] is None or np.isnan(o['vis']) else format(o['vis'], 'g')} mi"
                          f"<br>Weather: {o['wx'] or 'none'}<br>{o['time']}" for o in obs_in],
                    hovertemplate="%{text}<extra></extra>", showlegend=False))
            site_ids = {sid for sid, *_ in FOG_SITES}
            lab = [o for o in obs_in if o["id"] in site_ids]
            if lab:
                fig_map.add_trace(go.Scatter(x=[o["lon"] for o in lab], y=[o["lat"] for o in lab], mode="text", text=[o["id"] for o in lab],
                                             textposition="top center", textfont=dict(size=10), hoverinfo="skip", showlegend=False))
            fig_map.update_layout(height=700, margin=dict(l=10, r=10, t=10, b=10),
                                  xaxis=dict(title="Longitude", range=[float(lon.min()), float(lon.max())], showgrid=False),
                                  yaxis=dict(title="Latitude", range=[float(lat.min()), float(lat.max())], showgrid=False,
                                             scaleanchor="x", scaleratio=1 / np.cos(np.radians(39.8))))
            st.plotly_chart(fig_map, use_container_width=True)
            if domain_obs_err:
                st.caption(f"Observations unavailable: {domain_obs_err}")

            # Share of the domain with fog (visibility <= 1 mi), every model, with the selected time marked.
            fig_ext = go.Figure()
            for n in names:
                dn = mods[n]
                tl = pd.to_datetime(dn["valid_min"].astype("int64") * 60, unit="s") + pd.Timedelta(seconds=utc_offset_seconds)
                pct = domain_fog_share(dn)
                color = model_color(FOG_DOMAIN_MODELS[n]) if n in FOG_DOMAIN_MODELS else None
                fig_ext.add_trace(go.Scatter(x=tl, y=pct, mode="lines+markers", name=label(n) + ("" if "vis_mi" in dn else " (≥50% chance)"),
                                             line=dict(color=color, width=2, dash="dot" if n == "refs" else "solid"), marker=dict(size=4)))
            fig_ext.add_vline(x=times_local[ti], line=dict(color="rgba(128,128,128,0.9)", width=2, dash="dash"))
            fig_ext.update_layout(title=dict(text="Share of the domain with fog (visibility ≤ 1 mi, or a 50%+ chance for probability-only models)", font=dict(size=16)),
                                  yaxis=dict(title="% of grid cells", rangemode="tozero", **AXIS_STYLE),
                                  xaxis=dict(tickformat="%a %m/%d %I%p", **AXIS_STYLE), height=300, margin=dict(l=10, r=10, t=50, b=10),
                                  legend=dict(orientation="h", y=1.15, x=0.5, xanchor="center"))
            st.plotly_chart(fig_ext, use_container_width=True)

            # One row per site over time, from the selected model's nearest grid cell.
            rows_lbl, rows_z, rows_txt = [], [], []
            for sid, sname, la, lo in FOG_SITES:
                y, x = int(np.abs(lat - la).argmin()), int(np.abs(lon - lo).argmin())
                rows_lbl.append(f"{sid} {sname}")
                rows_z.append(levels[:, y, x])
                rows_txt.append([f"<b>{sid} {sname}</b> · {t:%a %b %d %I %p}"
                                 + (f"<br>Visibility {d['vis_mi'][k, y, x]:.1f} mi" if "vis_mi" in d else "")
                                 + (f"<br>Chance vis ≤ ¼ mi {int(d['p_vis_qmi'][k, y, x])}%" if "p_vis_qmi" in d and d['p_vis_qmi'][k, y, x] != 255 else "")
                                 + (f"<br>Chance vis ≤ 1 mi {int(d['p_vis_1mi'][k, y, x])}%" if has_p and d['p_vis_1mi'][k, y, x] != 255 else "")
                                 for k, t in enumerate(times_local)])
            fig_sites = go.Figure(go.Heatmap(z=np.vstack(rows_z), x=times_local, y=rows_lbl, zmin=-0.5, zmax=4.5, colorscale=colorscale, xgap=1, ygap=2,
                                             customdata=rows_txt, hovertemplate="%{customdata}<extra></extra>",
                                             colorbar=dict(tickvals=list(range(5)), ticktext=FOG_LEVELS, title="Fog", len=0.8)))
            fig_sites.update_yaxes(autorange="reversed", showgrid=False)
            fig_sites.update_xaxes(tickformat="%a %m/%d %I%p", dtick=6 * 3600 * 1000, tickangle=-45, showgrid=False)
            fig_sites.add_vline(x=times_local[ti], line=dict(color="rgba(128,128,128,0.9)", width=2, dash="dash"))
            fig_sites.update_layout(title=dict(text=f"{label(model)} fog level by site", font=dict(size=16)), height=120 + 26 * len(FOG_SITES),
                                    margin=dict(l=10, r=10, t=50, b=10))
            st.plotly_chart(fig_sites, use_container_width=True)

            # Site-calibrated chance of fog from temperature-dew point spread and wind (every site has its own history).
            if "spread_f" in d and "wind_mph" in d:
                cal_z, cal_txt = [], []
                for sid, sname, la, lo in FOG_SITES:
                    y, x = int(np.abs(lat - la).argmin()), int(np.abs(lon - lo).argmin())
                    ch = site_fog_chance(d["spread_f"][:, y, x], d["wind_mph"][:, y, x], sid)
                    cal_z.append(ch)
                    cal_txt.append([f"<b>{sid} {sname}</b> · {t:%a %b %d %I %p}<br>Fog chance {c:.0f}%<br>"
                                    f"Temp − dew point {float(d['spread_f'][k, y, x]):.1f}°F · wind {float(d['wind_mph'][k, y, x]):.0f} mph<br>"
                                    f"Normal fog hours: {FOG_SITE_CLIMO[sid][0]:.1f}% of the year"
                                    for k, (t, c) in enumerate(zip(times_local, ch))])
                fig_cal = go.Figure(go.Heatmap(z=np.vstack(cal_z), x=times_local, y=rows_lbl, zmin=0, zmax=35, colorscale="YlOrRd", xgap=1, ygap=2,
                                               customdata=cal_txt, hovertemplate="%{customdata}<extra></extra>",
                                               colorbar=dict(title="Fog chance %", len=0.8)))
                fig_cal.update_yaxes(autorange="reversed", showgrid=False)
                fig_cal.update_xaxes(tickformat="%a %m/%d %I%p", dtick=6 * 3600 * 1000, tickangle=-45, showgrid=False)
                fig_cal.add_vline(x=times_local[ti], line=dict(color="rgba(128,128,128,0.9)", width=2, dash="dash"))
                fig_cal.update_layout(title=dict(text=f"{label(model)} site-calibrated fog chance", font=dict(size=16)), height=120 + 26 * len(FOG_SITES),
                                      margin=dict(l=10, r=10, t=50, b=10))
                st.plotly_chart(fig_cal, use_container_width=True)
                st.caption("Chance that visibility is ≤ 1 mi (or fog is reported) at each site, from how often that happened in 2022–26 hours with the same "
                           "dew-point spread and wind. Some sites (Newark, Columbus/St Univ, Marion, Jackson) fog in far more often than others when the "
                           "ingredients line up. Model dew-point spread is a bit looser than observed, so the top tier is a little conservative.")
            if man.get("errors"):
                st.caption("Last extract errors: " + "; ".join(f"{k}: {v}" for k, v in man["errors"].items()))
        st.caption("Fog is hard for any model: visibility is a model diagnostic (GFS is coarse, ~25 km; NBM is a blend; RRFS is 3 km; REFS gives chances "
                   "from a small ensemble), not a forecast of "
                   "individual valleys. Treat the map as a guide to where and when fog is plausible, and check the sites and observations.")

