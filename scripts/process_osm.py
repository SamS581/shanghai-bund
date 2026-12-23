"""Generate the ODbL scene extract from two OSM API XML files. No third-party Python packages."""
import json, math, sys, xml.etree.ElementTree as ET
from pathlib import Path

ORIGIN = (31.23970, 121.48613)
METRES_N = 111_125
METRES_E = 111_320 * math.cos(math.radians(ORIGIN[0]))
def project(lat, lon):
    return [round((lon-ORIGIN[1])*METRES_E, 2), round((ORIGIN[0]-lat)*METRES_N,2)]
def parse(file):
    root=ET.parse(file).getroot()
    nodes={n.attrib['id']:project(float(n.attrib['lat']),float(n.attrib['lon'])) for n in root.findall('node')}
    def tags(el): return {t.attrib['k']:t.attrib['v'] for t in el.findall('tag')}
    ways={w.attrib['id']:(tags(w),[nodes.get(n.attrib['ref']) for n in w.findall('nd')]) for w in root.findall('way')}
    for r in root.findall('relation'):
        t=tags(r)
        if 'building' not in t: continue
        for m in r.findall('member'):
            if m.attrib['role']=='outer' and m.attrib['ref'] in ways:
                wt, ring = ways[m.attrib['ref']]
                ways[m.attrib['ref']]=({**wt,**t},ring)
    return root,ways
def intersections(ring,z):
    xs=[]
    for (x1,z1),(x2,z2) in zip(ring,ring[1:]):
        if (z1<=z<z2) or (z2<=z<z1):
            xs.append(x1+(x2-x1)*(z-z1)/(z2-z1))
    return sorted(xs)
def number(v):
    try: return float(v.split()[0])
    except (AttributeError,ValueError,IndexError): return None
def building_records(ways,shore):
    out=[]
    for id,(t,ring) in ways.items():
        if 'building' not in t or t['building']=='no' or len(ring)<4 or None in ring or ring[0]!=ring[-1]: continue
        ring=ring[:-1]
        x=sum(p[0] for p in ring)/len(ring); z=sum(p[1] for p in ring)/len(ring)
        if shore=='west' and not(-420<x<45 and -520<z<520): continue
        if shore=='east' and not(370<x<1750 and -850<z<850): continue
        h=468 if id=='40778038' else number(t.get('height')); levels=number(t.get('building:levels'))
        if not h and not levels and shore=='east': h=12; source_override='estimated'
        else: source_override=None
        source=source_override or ('published architectural height' if id=='40778038' else 'height' if h else 'levels' if levels else 'estimated')
        h=h or (levels*3.7 if levels else 15)
        if h<3: continue
        if shore=='east' and h<12: continue
        out.append(dict(id=id,name=t.get('name:en',t.get('name','')),ring=ring,height=round(h,2),heightSource=source))
    return out
west_root,west=parse(sys.argv[1]); east_root,east=parse(sys.argv[2])
river=west['71118583'][1]
assert None not in river
samples=[]
# The river polygon crosses this local north-south strip twice. Ignore narrow dock cutouts.
for z in range(-720,721,6):
    xs=intersections(river,z)
    if len(xs)<2: raise RuntimeError(f'River section missing at {z}')
    samples.append([z,round(xs[0],2),round(xs[-1],2)])
data=dict(origin=ORIGIN,source='OpenStreetMap contributors — ODbL 1.0',riverWay='71118583',
          shoreline=samples,west=building_records(west,'west'),east=building_records(east,'east'))
Path('data/bund-osm.json').write_text(json.dumps(data,separators=(',',':'),ensure_ascii=False)+'\n')
print(len(data['west']),len(data['east']),len(samples))
