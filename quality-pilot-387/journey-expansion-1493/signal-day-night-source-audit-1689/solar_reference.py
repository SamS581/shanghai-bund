"""Approximate astronomical solar direction (local frame +X east,+Z south,+Y up).
NOAA-style equation-of-time/declination approximation; not photo exposure fit."""
import math,json
from datetime import date
from pathlib import Path
O=Path(__file__).resolve().parent
lat=31.235905985995;lon=121.48679536233;tz=8
t=9+3/60;N=date(2026,11,20).timetuple().tm_yday;g=2*math.pi/365*(N-1+(t-12)/24)
E=229.18*(.000075+.001868*math.cos(g)-.032077*math.sin(g)-.014615*math.cos(2*g)-.040849*math.sin(2*g))
d=.006918-.399912*math.cos(g)+.070257*math.sin(g)-.006758*math.cos(2*g)+.000907*math.sin(2*g)-.002697*math.cos(3*g)+.00148*math.sin(3*g)
ha=math.radians((t*60+E+4*lon-60*tz)/4-180);L=math.radians(lat)
east=-math.cos(d)*math.sin(ha);north=math.cos(L)*math.sin(d)-math.sin(L)*math.cos(d)*math.cos(ha);up=math.sin(L)*math.sin(d)+math.cos(L)*math.cos(d)*math.cos(ha)
az=math.degrees(math.atan2(east,north))%360;alt=math.degrees(math.asin(up))
out={'dateLocal':'2026-11-20 09:03 UTC+8','referenceLatLon':[lat,lon],'approxSolarAzimuthClockwiseFromNorthDegrees':az,'approxSolarElevationDegrees':alt,'unitDirectionFromGroundToSunLocalXYZ':[east,up,-north],'unitDirectionFromGroundToSunBlenderXYZ':[east,north,up],'limits':'Analytical solar position approximation, not a fit to image illumination. Actual day2026 photos verify sunny weather and low oblique morning sun; glare/exposure not used as radiometry.'}
(O/'same-date-solar-reference-public.json').write_text(json.dumps(out,indent=2));print(out)
