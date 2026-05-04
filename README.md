# MH370 FIRMS + HYCOM analysis

Public-data investigation toolkit for the disappearance of Malaysia Airlines
Flight MH370 (8 March 2014). Pulls NASA FIRMS thermal/active-fire detections
and HYCOM (or Copernicus GLORYS12) ocean-current reanalysis for the southern
Indian Ocean priority box, and wires them into the standard back-drift
recipe used to refine the along-arc seabed-search prior.

This is an evidence-based, skeptical workflow. Expected FIRMS result inside
the box for 8-15 Mar 2014 is **zero relevant detections**; the script's job
is to (a) document that negative result rigorously, (b) archive the matching
ocean-current fields, and (c) seed virtual particles along the published
Inmarsat 7th arc so a particle-tracking solver can refine the impact prior.

## Run

```
pip install requests pandas numpy xarray netCDF4
export FIRMS_MAP_KEY=<your key>
python mh370_firms_hycom_analysis.py
```

For the Copernicus path:

```
pip install copernicusmarine
copernicusmarine login
```

## What it does NOT do

- Does not run the full 500-day OceanParcels back-drift (that is the
  follow-on notebook).
- Does not include ERA5 windage, which is essential for high-floating
  debris like the Reunion flaperon.
- Does not assert FIRMS would necessarily have caught a deep-water fuel
  burn at night - MODIS 4 micron sensitivity is at threshold for that
  scenario.

## Additional public-data next steps worth pursuing

1. **CTBTO IMS hydrophone re-analysis.** Stations HA01 (Cape Leeuwin) and
   H08 (Diego Garcia) recorded the ocean acoustic field continuously
   through Mar 2014. Curtin University already published a candidate
   signal at 0130Z on 8 Mar; re-running the 6-hour window on H08 with
   modern matched-field processing and the latest SOFAR ray-tracing
   (post-2014 sound-speed climatologies) could either retire or sharpen
   that lead. Data is requestable from the CTBTO virtual Data Exploitation
   Centre with a research justification.
2. **AIS gap mining.** Spire and AISHub have full historical AIS for the
   southern Indian Ocean. Cross-correlating ship positions on 7-9 Mar 2014
   with the arc box could surface a vessel that was within VHF / visual
   range of the impact and never reported anything. Worth checking against
   crew log requests for the few ships that were in-box.
3. **Sentinel-1 / TerraSAR-X archive sweep for slick signatures.** Surface
   fuel slicks have a multi-day SAR signature (smooth water = low
   backscatter). Sentinel-1 was not yet flying in Mar 2014 but TerraSAR-X
   and Radarsat-2 were; their commercial archives may hold passes that
   were never tasked-and-checked over this exact box.
4. **Re-interrogate Inmarsat BFO with 2025-era atmospheric models.** The
   BFO derivation depended on satellite oscillator temperature and
   tropospheric path delay assumptions that have since been refined.
   A re-fit could shrink the cross-arc uncertainty.
5. **Targeted magnetometer pass on Godfrey WSPRnet candidate.** The
   WSPRnet "anomalous propagation" claim near -33.2, 95.3 is contested,
   but the proposed box is small enough (~50 x 50 km) that a single AUV
   magnetometer line at 5-knot tow would either confirm a ferrous
   anomaly cluster or close out the hypothesis cheaply.
