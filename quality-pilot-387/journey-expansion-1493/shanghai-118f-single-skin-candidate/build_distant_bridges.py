"""Distant landmark geometry for the Shanghai 118F horizon.
These are approximate non-navigable visual bridge candidates; published spans,
mapped outlines and documented bridge type anchor shape. No surveyed details.
"""
import numpy as np,math,json,xml.etree.ElementTree as ET
from pathlib import Path
D=Path(__file__).resolve().parent;g=json.load(open(D.parent/'journey-map-plan-1493-public.json'))['originWGS84']
def xz(lat,lon):return np.array([(lon-g['lon'])*g['metersPerDegLon'],(g['lat']-lat)*g['metersPerDegLat']])
def norm(a):return a/np.linalg.norm(a)
V=[];F=[];M=[];B=[]
def mesh(v,f,m,b):
 off=len(V);V.extend(v); F.extend([tuple(off+i for i in q) for q in f]);M.extend([m]*len(f));B.extend([b]*len(f))
def prism(p,q,s,t,m,b):
    # p q axis endpoints, cross-sectional width s & thickness t
    a=norm(q-p)
    x=norm(np.cross(a,np.array([0.,1,0.])) if abs(a[1])<.98 else np.cross(a,np.array([1.,0,0.])))
    y=norm(np.cross(a,x))
    x*=s/2;y*=t/2
    v=[p-x-y,p+x-y,p+x+y,p-x+y,q-x-y,q+x-y,q+x+y,q-x+y]
    faces=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    f=[(a,b,c) for a,b,c,d in faces]+[(a,c,d) for a,b,c,d in faces]
    vv=np.asarray(v);tr=vv[np.asarray(f)]-vv.mean(0);vol=np.sum(np.einsum('ij,ij->i',tr[:,0],np.cross(tr[:,1],tr[:,2])))/6
    if vol<0:f=[q[::-1] for q in f]
    mesh(vv,f,m,b)
def rod(a,b,r,m,k,n=8):
    axis=norm(b-a);u=norm(np.cross(axis,np.array([0.,1,0.])) if abs(axis[1])<.98 else np.cross(axis,np.array([1.,0,0.])));v=np.cross(axis,u)
    vv=[a+r*(math.cos(2*np.pi*i/n)*u+math.sin(2*np.pi*i/n)*v)for i in range(n)]+[b+r*(math.cos(2*np.pi*i/n)*u+math.sin(2*np.pi*i/n)*v)for i in range(n)]+[a,b]
    ff=[]
    for i in range(n):
      j=(i+1)%n;ff.extend([(i,j,n+j),(i,n+j,n+i),(2*n,j,i),(2*n+1,n+i,n+j)])
    mesh(vv,ff,m,k)
# 0 asphalt,1 concrete,2 grey bridge deck/girders,3 pale cable,4 painted arch steel,5 rail.
specs={
 'yangpu':{'id':'729895039','span':602,'width':30.35,'towerHeight':208,'deckY':49.0,'cablesEachSideEachPlane':32,'type':'inverted-Y cable-stayed','source':['https://shmc.tongji.edu.cn/iabse/list.htm','https://www.chinasmcc.com/en/scg_jsen_clp/2021-06-03/454E8BCE1A744F3195BB0CFF6154C8CF.htm','https://liveshanghai.com/en/places/topic-yangpu-bridge/']},
 'nanpu':{'id':'729895038','span':423,'width':30.0,'towerHeight':150,'deckY':45.0,'cablesEachSideEachPlane':22,'type':'H-pylon cable-stayed','source':['https://shmc.tongji.edu.cn/iabse/list.htm','https://gfzpublic.gfz.de/pubman/item/item_412890_5/component/file_412896/IUGG_GA_IAG_Symposia_Workshops_2007.pdf','https://lepetitjournal.com/shanghai/a-voir-a-faire/lupu-yangpu-nanpu-waibaiduvous-avez-devine-zoom-sur-quatre-grands-ponts-de-shanghai-45425']},
 'lupu':{'id':'729895037','span':550,'width':41.0,'archTopHeight':100,'deckY':43.5,'type':'steel tied double arch','source':['https://esales.baosteel.com/portal/download/manual/Bridge.pdf','https://www.mdpi.com/2072-4292/15/14/3503','https://www.mdpi.com/2072-4292/9/9/897','https://ptmc.tongji.edu.cn/yyljsen/article/abstract/200706003']}}
out={}
for k,(name,e) in enumerate(specs.items()):
 xml=D/(name+'-bridge-osm.osm');r=ET.parse(xml);nd={x.attrib['id']:xz(float(x.attrib['lat']),float(x.attrib['lon']))for x in r.findall('node')}
 p=np.asarray([nd[x.attrib['ref']]for x in r.find('way').findall('nd')])
 if np.allclose(p[0],p[-1]):p=p[:-1]
 c=p.mean(0);u=np.linalg.svd(p-c)[2][0]; v=np.array([-u[1],u[0]])
 a=(p-c)@u;b=(p-c)@v;c=c+u*(a.min()+a.max())/2+v*(b.min()+b.max())/2
 length=float(np.ptp(a)); width=e['width'];span=e['span'];deck=e['deckY'];ground=-3.43;water=-5.56;maxT=e.get('towerHeight',e.get('archTopHeight'))
 def P(s,t,y):
  z=c+u*s+v*t;return np.array([z[0],y,z[1]])
 def Dk(s):return deck-7*max(0,(abs(s)-span/2)/(length/2-span/2))
 def beam(p,q,w,h,m):prism(p,q,w,h,m,k)
 def cable(p,q,r=.12,m=3):rod(p,q,r,m,k)
 # continuous deck and stainless rails; side slopes bounded by outline extents.
 stations=np.linspace(-length/2,length/2,60)
 # no bridge collisions with boats or walk claim, only distant view
 for s,t in zip(stations[:-1],stations[1:]):
  beam(P(s,0,Dk(s)-1.3),P(t,0,Dk(t)-1.3),width,2.6,(7 if name=="nanpu" else 2))
  beam(P(s,0,Dk(s)+.015),P(t,0,Dk(t)+.015),width-.6,.11,0)
  for side in [-1,1]:beam(P(s,side*(width/2-.3),Dk(s)+.65),P(t,side*(width/2-.3),Dk(t)+.65),.25,1.1,5)
  # thin central road median
  beam(P(s,0,Dk(s)+.38),P(t,0,Dk(t)+.38),.7,.65,5)
 if name!='lupu':
  top=ground+e['towerHeight']
  for sign in [-1,1]:
   s0=sign*span/2
   # tower piers estimated concrete profiles
   if name=='yangpu':
    # paired legs converge above roadway into documented inverted Y.
    for side in [-1,1]:
      beam(P(s0,side*(width/2+2.1),ground),P(s0,side*(width/2+1.8),deck),8.0,7.7,6)
      beam(P(s0,side*(width/2+1.8),deck),P(s0,side*2.8,deck+.52*(top-deck)),6.3,7.0,6)
    beam(P(s0,0,deck+.52*(top-deck)),P(s0,0,top),6.0,5.4,6)
    beam(P(s0,-width/2-1.9,deck-.8),P(s0,width/2+1.9,deck-.8),5.5,5.0,6)
   else:
    for side in [-1,1]:beam(P(s0,side*(width/2+2.0),ground),P(s0,side*(width/2+2.0),top),6.5,5.9,1)
    beam(P(s0,-width/2-2,deck+.53*(top-deck)),P(s0,width/2+2,deck+.53*(top-deck)),5.4,6.5,1)
    beam(P(s0,-width/2-2,deck-.8),P(s0,width/2+2,deck-.8),5.4,5.0,1)
   count=e['cablesEachSideEachPlane']
   for plane in [-1,1]:
    for direction in [-1,1]:
      available=(span/2-8) if direction==-sign else (length/2-span/2-9)
      for j in range(count):
       f=(j+.9)/(count+.5);ss=s0+direction*(7+f*available)
       # fan anchorage spreads through upper tower region, exact anchor spacing unknown
       z=deck+(top-deck)*(.71+.25*f);t=(plane*2 if name=='yangpu' else plane*(width/2+1.4))
       cable(P(s0,t,z),P(ss,plane*(width/2-1),Dk(ss)+.5),.14)
   # side emergency/approach piers; map extent only
   for f in [.56,.92]:
    ss=sign*(span/2+(length/2-span/2)*f)
    for side in [-1,1]:beam(P(ss,side*width*.22,ground),P(ss,side*width*.22,Dk(ss)-2.7),5.2,4.8,1)
 else:
  top=water+e['archTopHeight']; spring=water+12
  def arch(s):return spring+(top-spring)*(1-(2*s/span)**2)
  def aw(s):return width*.47-(width*.12)*(1-(2*s/span)**2)
  q=np.linspace(-span/2,span/2,81)
  for side in [-1,1]:
    for s,t in zip(q[:-1],q[1:]):beam(P(s,side*aw(s),arch(s)),P(t,side*aw(t),arch(t)),4.5,6.0,4)
    for ss in np.linspace(-span/2+10,span/2-10,39):
      if arch(ss)>deck+1:cable(P(ss,side*aw(ss),arch(ss)-1),P(ss,side*width*.44,deck+.4),.22)
      else:beam(P(ss,side*aw(ss),arch(ss)),P(ss,side*width*.44,deck-2.7),1.9,2.0,4)
  for ss in np.linspace(-span/2+25,span/2-25,13):beam(P(ss,-aw(ss),arch(ss)),P(ss,aw(ss),arch(ss)),2.8,2.4,4)
  for sign in [-1,1]:
   for side in [-1,1]:
    for ss in [sign*span/2,sign*(span/2+(length/2-span/2)*.7)]:
     beam(P(ss,side*width*.32,ground),P(ss,side*width*.32,Dk(ss)-2.7),6.3,5.5,1)
 C=polyC=np.load(D/'shanghai-118f-nav-candidate.npz')['outer_boundary'].mean(0);dd=c-C;rang=float(np.linalg.norm(dd))
 out[name]={**e,'mapWayURL':f'https://www.openstreetmap.org/way/{e["id"]}','mappedFootprintWidthPcaM':float(np.ptp(b)),'mappedLengthPcaM':length,'centerXZ':c.tolist(),'axisXZ':u.tolist(),'towerSpanM':span,'cameraDeckCenterBearingDegTrue':float(np.degrees(np.arctan2(dd[0],-dd[1]))%360),'cameraHorizontalDistanceM':rang,'approxAngleBelowEyeHorizonToTowerTopDeg':float(np.degrees(np.arctan2(544.22-(ground+maxT),rang))),'uncertainties':'Published main span, tower/arch height and broad bridge type. Pylon profiles, piers, cable anchorage, deck elevation/dimensions where unclear, appearance and side road approach intentionally approximate. Map outline may omit part of full bridge and cannot validate precise tower placement.'}
v=np.asarray(V,np.float32);f=np.asarray(F,np.int32);m=np.asarray(M,np.int16);b=np.asarray(B,np.int16)
np.savez_compressed(D/'distant-river-bridges-mesh.npz',vertices=v,triangles=f,material_ids=m,bridge_ids=b)
a=v[f];areas=.5*np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1);ed=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);_,ct=np.unique(np.sort(ed,axis=1),axis=0,return_counts=True)
rep={'bridgeCandidates':out,'counts':{'vertices':len(v),'triangles':len(f),'nondegenerate':int((areas>1e-7).sum()),'edgeCountsAllTwo':bool(np.all(ct==2)),'byBridge':{name:int((b==i).sum()) for i,name in enumerate(out)}},'mapAttribution':'© OpenStreetMap contributors, Open Database License 1.0; three exact full ways acquired via API. If distributed, include applicable attribution and ODbL data requirements.','materialSlots':{'0':'asphalt grey','1':'light muted concrete','2':'dark grey girders','3':'pale cable','4':'white arch painted steel','5':'grey rail/median','6':'muted dark crimson Yangpu painted pylons','7':'muted dark red Nanpu girder underside'},'appearanceEvidence':'Verified licensed photos: Gribeco 2007 Yangpu red pylons with pale fan cables; Nanpu 2022 light grey H pylons with red steel deck underside; Glabb 2025 Lupu white arch. See bridge-reference-public.json. No photo pixels applied.', 'limits':'Distant appearance-only geometric candidate, no close-range recreation, no navigation, no render or existing scene occlusion tests, no photo textures. Actual full-scene render and visibility required before selection.'}
(D/'distant-river-bridges-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
assert (areas>1e-7).all() and (ct==2).all()
