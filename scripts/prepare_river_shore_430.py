"""Extend the existing 241-row riverbank extract using the full same official
OpenStreetMap water way 71118583 (ODbL). No invented geography outside the
polygon; endpoint continuation remains explicitly unmodeled."""
import json,math,numpy as np,xml.etree.ElementTree as ET
from pathlib import Path
p=Path('quality-pilot-387/shoreline-430');m=json.load(open('bund-repo/data/bund-osm.json'));la,lo=m['origin'];root=ET.parse(p/'river-way-71118583.osm').getroot();nodes={n.attrib['id']:[(float(n.attrib['lon'])-lo)*111320*math.cos(math.radians(la)),(la-float(n.attrib['lat']))*111125] for n in root.findall('node')};w=root.find('way');assert w.attrib['id']=='71118583';r=np.array([nodes[n.attrib['ref']] for n in w.findall('nd')]);assert np.allclose(r[0],r[-1])
def cross(z):
 x1,z1=r[:-1].T;x2,z2=r[1:].T;ok=((z1<=z)&(z<z2))|((z2<=z)&(z<z1));return sorted((x1[ok]+(x2[ok]-x1[ok])*(z-z1[ok])/(z2[ok]-z1[ok])).tolist())
rows=[]
for z in np.arange(math.ceil(r[:,1].min()/3)*3,math.floor(r[:,1].max()/3)*3+1,3.):
 x=cross(z)
 if len(x)<2:continue
 rows.append([float(z),float(x[0]),float(x[-1]),len(x)])
err=[]
for z,a,b in m['shoreline']:
 x=cross(z);err.extend([abs(x[0]-a),abs(x[-1]-b)])
report={'source':'OpenStreetMap contributors, ODbL 1.0','sourceURL':'https://api.openstreetmap.org/api/0.6/way/71118583/full','wayVersion':int(w.attrib['version']),'originalNodes':len(r),'bankRows':len(rows),'mappedRangeZ':[rows[0][0],rows[-1][0]],'priorRows':len(m['shoreline']),'priorBankMedianAbsoluteM':float(np.median(err)),'priorBankMaxAbsoluteM':float(np.max(err)),'limits':'Actual full river polygon sampled into west/east outermost boundaries; narrow dock cutouts simplified. Land material, exact seawall height and inland landscaping inferred.'}
(p/'banks.json').write_text(json.dumps({'rows':rows,'report':report},indent=2));print(report,flush=True)
