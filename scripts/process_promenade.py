"""Extract the actual OSM pedestrian multipolygon and adjacent road cross-sections.
Input: same western OSM API XML as scripts/process_osm.py. Derived data ODbL.
"""
import sys,math,json,xml.etree.ElementTree as E
from pathlib import Path
r=E.parse(sys.argv[1]).getroot();origin=(31.2397,121.48613);mx=111320*math.cos(math.radians(origin[0]))
nodes={x.get('id'):[round((float(x.get('lon'))-origin[1])*mx,2),round((origin[0]-float(x.get('lat')))*111125,2)] for x in r.findall('node')}
ways={w.get('id'):({t.get('k'):t.get('v') for t in w.findall('tag')},[nodes.get(a.get('ref')) for a in w.findall('nd')]) for w in r.findall('way')}
rel=next(v for v in r.findall('relation') if v.get('id')=='2142077')
outer=ways['160033684'][1]
inners=[(m.get('ref'),ways[m.get('ref')][1]) for m in rel.findall('member') if m.get('role')=='inner' and m.get('ref') in ways and None not in ways[m.get('ref')][1]]
road=[(id,p) for id,(t,p) in ways.items() if t.get('name:en')=='East Zhongshan No. 1 Road' and t.get('tunnel')!='yes']
def intersect(ring,z):
 out=[]
 for a,b in zip(ring,ring[1:]):
  if not a or not b:continue
  if min(a[1],b[1])<=z<max(a[1],b[1]):out.append(a[0]+(z-a[1])*(b[0]-a[0])/(b[1]-a[1]))
 return sorted(out)
def subtract(intervals,holes):
 for a,b in holes:
  result=[]
  for l,h in intervals:
   if b<=l or a>=h:result.append((l,h));continue
   if a>l:result.append((l,a))
   if b<h:result.append((b,h))
  intervals=result
 return intervals
rows=[]
for z in range(-450,451,3):
 xs=intersect(outer,z)
 if len(xs)<2:continue
 ranges=list(zip(xs[::2],xs[1::2]))
 for id,ring in inners:
  x=intersect(ring,z);ranges=subtract(ranges,zip(x[::2],x[1::2]))
 # Keep the continuous, broad river-facing pedestrian corridor for walking.
 east=max(ranges,key=lambda a:a[1]) if ranges else (xs[-2],xs[-1])
 centers=sorted(x for _,p in road for x in intersect(p,z))
 # At junctions, many segments cross; select the nearest two west of promenade
 # and use their center lines. Approx. 3 lanes * 3.2m each direction.
 west=[x for x in centers if x<xs[-1]-6]
 if len(west)>=2:
  c1,c2=west[-2],west[-1]
 elif len(west)==1:c1,c2=west[0]-8,west[0]
 else:c1,c2=xs[0]-13,xs[0]-5
 rows.append([z,*[round(v,2) for v in (xs[0],xs[-1],east[0],east[1],c1,c2)]])
for row in rows:
 if -200<=row[0]<=200 and row[4]-row[3]<9:print('narrow route at',row)
data={'source':'OpenStreetMap contributors, ODbL 1.0','relation':'2142077','outerWay':'160033684','roadWays':[id for id,_ in road],'columns':['z','outerWest','outerEast','walkWest','walkEast','roadWestCenter','roadEastCenter'],'rows':rows,'holes':[{'id':id,'ring':ring[:-1]} for id,ring in inners if min(p[1] for p in ring)<450 and max(p[1] for p in ring)>-450]}
Path('data/promenade-osm.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
print(len(rows),'sections',len(data['holes']),'holes')
