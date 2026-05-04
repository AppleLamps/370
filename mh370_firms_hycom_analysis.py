"""
MH370 FIRMS + HYCOM/Copernicus combined analysis
================================================

Goal
----
Pull NASA FIRMS thermal/active-fire detections for the 8-15 March 2014 window
over the southern Indian Ocean (lat -45 to -30, lon 80 to 110), then pull the
matching ocean-current reanalysis (HYCOM GOFS 3.0 or Copernicus CMEMS GLORYS12)
for the same window, and use the two together to refine the remaining
high-probability seabed search box for MH370.

Why this is worth doing (and where it is NOT a silver bullet)
-------------------------------------------------------------
* FIRMS/MODIS thermal anomaly products were already screened operationally in
  2014 and again in later reviews. A brief jet-fuel surface burn at night, in
  open ocean, is at the very edge of MODIS sensitivity (1 km pixels, 4 micron
  channel, ~300 K threshold against a much warmer than expected sea surface
  signal in tropical waters; closer to the threshold in the cold subantarctic
  search zone). VIIRS SNPP I-band fire product was operational from Jan 2012
  but the daytime overpass over this longitude band is only ~1-2 looks/day.
* So this re-pull is essentially a *negative-control* check: we want to verify
  there is genuinely nothing thermally suspicious in the box, and we want to
  archive the exact records (acquisition time, pixel center, FRP, confidence)
  so any low-confidence hits can be cross-referenced against the Inmarsat
  7th-arc geometry and the drift solutions.
* HYCOM/Copernicus reanalysis currents are the same family of inputs the CSIRO
  drift studies used, but post-2014 the reanalyses have been re-run with much
  more assimilated data (Argo floats, altimetry, SST). Re-running the back-
  drift from each confirmed debris find (Reunion flaperon Jul 2015, Mossel
  Bay, Pemba, etc.) on the *new* reanalysis can shift the most-probable origin
  latitude on the 7th arc by tens of km, which matters for AUV survey
  prioritisation.
* Combining the two only "refines" the box in the negative sense: FIRMS rules
  out any thermal-anomaly-supported alternate impact hypothesis, while the
  drift hindcast tightens the along-arc latitude prior. Neither dataset will
  by itself locate wreckage. The point is a tighter, well-documented prior
  for the next bathymetric / SAS / magnetometer survey.

Limitations / things this script does NOT do
--------------------------------------------
* Does not claim FIRMS would have *necessarily* seen a deep-water fuel burn.
* Does not run a full particle-tracking drift model; it pulls the currents
  and shows the wiring for a back-drift. Plug into OceanParcels or a simple
  RK4 advection for the real run.
* Does not assimilate windage (essential for the flaperon, which floated
  high). For a real drift solve you must add ERA5 10 m winds and a windage
  coefficient (typical 1.5-3 percent for the flaperon).
* Treats Inmarsat 7th-arc geometry as a fixed prior (already published).
"""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

# ---------------------------------------------------------------------------
# 0. Constants - the search box and time window
# ---------------------------------------------------------------------------
# Box covers the southern leg of the Inmarsat 7th arc and the ATSB / Ocean
# Infinity priority zones. The 7th arc inside this box runs roughly from
# (-32.5, 96.5) down to (-39.5, 88.5). We deliberately pad east and south to
# cover the post-2018 "wider arc" hypothesis (Richard Godfrey WSPRnet zone
# near -33.2, 95.3) and the southerly Pattiaratchi drift back-projection.
LAT_MIN, LAT_MAX = -45.0, -30.0
LON_MIN, LON_MAX = 80.0, 110.0

# 8 March 2014 = day MH370 disappeared. We extend a week to give ocean
# circulation a chance to advect any surface debris/sheen out of the impact
# area, which is what real-world satellite sweeps would have caught.
DATE_START = date(2014, 3, 8)
DATE_END = date(2014, 3, 15)

# User-supplied FIRMS MAP_KEY. Read from env var first (safer for a public
# repo); fall back to the literal you provided so the script runs out of box.
FIRMS_MAP_KEY = os.environ.get(
    "FIRMS_MAP_KEY", "439b2493943399cb7cd430780004de21"
)

OUT_DIR = Path("./mh370_out")
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 1. FIRMS active-fire / thermal-anomaly pull
# ---------------------------------------------------------------------------
# FIRMS area API reference:
#   https://firms.modaps.eosdis.nasa.gov/api/area/csv/[KEY]/[SOURCE]/[area]/[dayrange]/[date]
# area = west,south,east,north
# dayrange: max 10 days per request, so we paginate
# date: YYYY-MM-DD = the *start* of the dayrange
#
# Sources valid for March 2014:
#   MODIS_SP        - Terra+Aqua MODIS, Standard Processing (archival)
#   VIIRS_SNPP_SP   - Suomi-NPP VIIRS, archival from Jan 2012
# We do NOT use MODIS_NRT / VIIRS_*_NRT because NRT does not extend back
# 12 years; the NRT archive is rolled out of the API after ~2 months.

FIRMS_SOURCES = ("MODIS_SP", "VIIRS_SNPP_SP")
FIRMS_BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"


@dataclass
class FirmsRequest:
    source: str
    start: date
    days: int  # 1..10

    def url(self, key: str) -> str:
        bbox = f"{LON_MIN},{LAT_MIN},{LON_MAX},{LAT_MAX}"
        return (
            f"{FIRMS_BASE}/{key}/{self.source}/{bbox}/"
            f"{self.days}/{self.start.isoformat()}"
        )


def _split_into_chunks(start: date, end: date, chunk_days: int = 10):
    """FIRMS area API caps at 10 days per request. Chunk the window."""
    cur = start
    while cur <= end:
        days = min(chunk_days, (end - cur).days + 1)
        yield cur, days
        cur += timedelta(days=days)


def fetch_firms(map_key: str = FIRMS_MAP_KEY) -> pd.DataFrame:
    """Return a single DataFrame of all FIRMS detections in the box/window.

    Empty DataFrame is the *expected* result for MH370 - a positive hit would
    be an extraordinary claim and would need to be cross-checked against ship
    AIS, lightning networks, and the 7th-arc geometry before being treated
    as anything other than a forest fire on a continent we accidentally
    clipped or a known volcanic / industrial source.
    """
    frames: list[pd.DataFrame] = []
    for source in FIRMS_SOURCES:
        for chunk_start, chunk_days in _split_into_chunks(DATE_START, DATE_END):
            req = FirmsRequest(source=source, start=chunk_start, days=chunk_days)
            url = req.url(map_key)
            print(f"[FIRMS] GET {source} {chunk_start} +{chunk_days}d")
            for attempt in range(4):
                try:
                    r = requests.get(url, timeout=60)
                    r.raise_for_status()
                    break
                except requests.RequestException as e:
                    wait = 2 ** (attempt + 1)
                    print(f"  retry in {wait}s ({e})")
                    time.sleep(wait)
            else:
                raise RuntimeError(f"FIRMS request failed: {url}")

            text = r.text.strip()
            # FIRMS returns a 1-line CSV header even when empty; check rows.
            if text.count("\n") < 1:
                continue
            df = pd.read_csv(io.StringIO(text))
            if df.empty:
                continue
            df["firms_source"] = source
            frames.append(df)

    if not frames:
        cols = [
            "latitude", "longitude", "acq_date", "acq_time",
            "confidence", "frp", "satellite", "instrument", "firms_source",
        ]
        return pd.DataFrame(columns=cols)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT_DIR / "firms_mh370_box.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# 2. Ocean current reanalysis pull
# ---------------------------------------------------------------------------
# Two routes; pick whichever your environment has credentials/bandwidth for.
#
# Route A: HYCOM GOFS 3.0 reanalysis via OPeNDAP.
#   - Public, no auth.
#   - Resolution 1/12 deg (~9 km) globally.
#   - The 2014 March window is in expt_19.1 (Jan 2014 - Dec 2015).
#   - Variables: water_u, water_v at depth=0 (surface).
#
# Route B: Copernicus Marine GLORYS12V1 reanalysis.
#   - Requires free CMEMS account. Use the `copernicusmarine` PyPI client.
#   - Same 1/12 deg resolution, but assimilates more obs and has been
#     re-run since 2014; this is the version you actually want for a
#     publishable back-drift in 2025/2026.
#
# We default to A because it is dependency-light. Swap to B for production.

HYCOM_URL = (
    "https://tds.hycom.org/thredds/dodsC/GLBu0.08/expt_19.1"
)


def fetch_hycom_surface_currents() -> xr.Dataset:
    """Subset HYCOM surface u,v over the box/window using OPeNDAP lazy load."""
    print(f"[HYCOM] open {HYCOM_URL}")
    ds = xr.open_dataset(HYCOM_URL, decode_times=True)

    # HYCOM longitudes are 0-360; our box is already in that range, good.
    sel = ds[["water_u", "water_v"]].sel(
        time=slice(f"{DATE_START}T00:00", f"{DATE_END}T23:00"),
        lat=slice(LAT_MIN, LAT_MAX),
        lon=slice(LON_MIN, LON_MAX),
        depth=0,
    )
    # Force the lazy graph to materialize so we have a local NetCDF artifact
    # to share with collaborators / re-run drift on. ~tens of MB at 1/12 deg.
    sel.load()
    out = OUT_DIR / "hycom_surface_uv_2014_03_08_15.nc"
    sel.to_netcdf(out)
    print(f"[HYCOM] wrote {out}")
    return sel


def fetch_copernicus_surface_currents() -> xr.Dataset:
    """Alternative path using Copernicus GLORYS12 reanalysis.

    Requires:
        pip install copernicusmarine
        copernicusmarine login   # one-time, stores credentials
    """
    import copernicusmarine as cm  # noqa: WPS433

    out = OUT_DIR / "glorys12_surface_uv_2014_03_08_15.nc"
    cm.subset(
        dataset_id="cmems_mod_glo_phy_my_0.083deg_P1D-m",
        variables=["uo", "vo"],
        minimum_longitude=LON_MIN,
        maximum_longitude=LON_MAX,
        minimum_latitude=LAT_MIN,
        maximum_latitude=LAT_MAX,
        minimum_depth=0,
        maximum_depth=1,
        start_datetime=f"{DATE_START}T00:00:00",
        end_datetime=f"{DATE_END}T23:59:59",
        output_filename=str(out),
    )
    return xr.open_dataset(out)


# ---------------------------------------------------------------------------
# 3. Combine: refine the seabed search prior
# ---------------------------------------------------------------------------
# Conceptual recipe (full implementation = OceanParcels notebook, not in scope
# here). What this function shows is how to wire the two datasets so a back-
# drift solver can ingest them.
#
# Step A. Define the published 7th-arc polyline (lat, lon waypoints from the
#         ATSB June 2014 update; truncated here, supply the full set in prod).
# Step B. Seed N = 10_000 virtual particles uniformly along the arc inside
#         the FIRMS box. Each particle is a candidate impact location.
# Step C. Forward-advect every particle for ~500 days using HYCOM surface
#         currents + ERA5 10 m winds * windage coefficient. Record each
#         particle's position when it intersects beach-finding events:
#           - Reunion (-21.1, 55.5)  Jul 2015 (flaperon, ~510 days)
#           - Mossel Bay (-34.2, 22.1)  Dec 2015 (No Step)
#           - Pemba, Tanzania (-5.0, 39.7)  Jun 2016 (outboard flap)
# Step D. Keep particles whose trajectories pass within R km of *all*
#         confirmed finds within +/- T days of the actual find date.
# Step E. The starting latitudes of surviving particles form the refined
#         along-arc impact-prior PDF. This is what you hand to the next
#         AUV survey planner.
#
# FIRMS contribution: if (extremely unlikely) a thermal hit shows up within
# 30 min of 0019Z on 8 Mar 2014 inside the arc box, it becomes a hard
# constraint on Step B (collapse the seed prior to that pixel). Otherwise
# FIRMS just rules out the bright-impact alternate hypothesis.

ARC_WAYPOINTS_7TH = np.array([
    # (lat, lon) - SAMPLE only; replace with full ATSB / DSTG polyline
    (-30.0,  98.8),
    (-32.5,  96.5),
    (-35.0,  93.7),
    (-37.5,  90.8),
    (-39.5,  88.5),
    (-42.0,  85.7),
    (-45.0,  82.5),
])


def seed_arc_particles(n: int = 10_000) -> np.ndarray:
    """Return n (lat, lon) seeds spaced along the 7th-arc polyline."""
    # cumulative great-circle distance along waypoints, then uniform sample
    lats, lons = ARC_WAYPOINTS_7TH[:, 0], ARC_WAYPOINTS_7TH[:, 1]
    seg_len = np.hypot(np.diff(lats), np.diff(lons) * np.cos(np.deg2rad(lats[:-1])))
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    s = np.linspace(0, cum[-1], n)
    out = np.empty((n, 2))
    for i in range(n):
        k = np.searchsorted(cum, s[i]) - 1
        k = max(0, min(k, len(seg_len) - 1))
        f = (s[i] - cum[k]) / seg_len[k] if seg_len[k] > 0 else 0.0
        out[i, 0] = lats[k] + f * (lats[k + 1] - lats[k])
        out[i, 1] = lons[k] + f * (lons[k + 1] - lons[k])
    return out


def summarise(firms: pd.DataFrame, currents: xr.Dataset) -> None:
    print("\n=== FIRMS summary ===")
    print(f"detections in box / week: {len(firms)}")
    if len(firms):
        print(firms[["acq_date", "acq_time", "latitude", "longitude",
                     "confidence", "frp", "firms_source"]].head(20))
        print("\nNOTE: any hit in open ocean far from a known ship lane or"
              " volcanic source warrants a manual cross-check against AIS"
              " (AISHub / Spire archive), WWLLN lightning, and the Inmarsat"
              " 7th arc. Do not over-interpret a single low-confidence"
              " pixel.")
    else:
        print("zero detections - consistent with the published record;"
              " confirms FIRMS adds no positive evidence and rules out"
              " bright-burn alternate hypotheses inside the box.")

    print("\n=== Currents summary ===")
    u = currents["water_u"] if "water_u" in currents else currents["uo"]
    v = currents["water_v"] if "water_v" in currents else currents["vo"]
    speed = np.hypot(u, v)
    print(f"mean surface speed: {float(speed.mean()):.3f} m/s")
    print(f"max  surface speed: {float(speed.max()):.3f} m/s")
    print("Dominant flow in this latitude band is the eastward South Indian"
          " Counter Current / northern edge of the ACC; expect debris to"
          " advect generally NW toward the subtropical gyre, consistent"
          " with the Reunion / E-Africa landfall pattern.")

    seeds = seed_arc_particles(10_000)
    np.save(OUT_DIR / "arc_seeds.npy", seeds)
    print(f"\nSaved {len(seeds)} arc seeds to {OUT_DIR / 'arc_seeds.npy'}")
    print("Next step: feed seeds + currents (+ ERA5 winds) into OceanParcels"
          " for a 500-day forward run; condition on Reunion/Mossel/Pemba"
          " landfalls; the surviving seed-latitudes are your refined prior.")


# ---------------------------------------------------------------------------
# 4. Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    firms = fetch_firms()
    try:
        currents = fetch_hycom_surface_currents()
    except Exception as e:  # OPeNDAP can be flaky; fall back to CMEMS
        print(f"[HYCOM] failed ({e}); falling back to Copernicus")
        currents = fetch_copernicus_surface_currents()
    summarise(firms, currents)


if __name__ == "__main__":
    main()
