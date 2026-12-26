"""Candidate geometry only: exact seam inclusion, clear SWFC aperture above
97F roof from both faces, support and roof top, height criteria. No scene render."""
from pathlib import Path
import numpy as np,json,math
D=Path(__file__).resolve().parent
R=json.load(open(D/'twin-upper-roofs-public.json'))
def dist_to_edges(q,p):
 a=np.asarray(p);b=np.roll(a,-1,axis=0);d=b-a
 t=np.clip(np.einsum('ij,ij->i',d,q-a)/np.einsum('ij,ij->i',d,d),0,1)
 return np.linalg.norm(q-a-d*t[:,None],axis=1).min()
def rays(mesh,tower):
 v=mesh['vertices'].astype(float);f=mesh['triangles'];m=mesh['material_ids'];g=mesh['group_ids'];k=mesh['tower_ids']==tower
 T=v[f[k]];A=T[:,0];E1=T[:,1]-A;E2=T[:,2]-A;M=m[k];G=g[k]
 def hit(origin,dir):
  d=np.array(dir);d=d/np.linalg.norm(d);h=np.cross(d,E2);a=np.einsum('ij,ij->i',E1,h)
  with np.errstate(divide='ignore',invalid='ignore'):
   s=origin-A;u=np.einsum('ij,ij->i',s,h)/a;q=np.cross(s,E1);w=np.einsum('ij,j->i',q,d)/a;t=np.einsum('ij,ij->i',E2,q)/a
   valid=(np.abs(a)>1e-9)&(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)&(t>1e-5)&np.isfinite(t)
  if not valid.any():return None
  t[~valid]=np.inf;i=int(np.argmin(t));return int(M[i]),int(G[i]),float(t[i])
 return hit
out={}
for n,r in R['variants'].items():
 m=np.load(D/('upper-roofs-'+n+'.npz'));v=m['vertices'];f=m['triangles'];g=m['group_ids'];t=m['tower_ids']
 out[n]={}
 for tid,key,group in [(0,'jin',10),(1,'swfc',100)]:
  a=r[key];old=np.array(a['seamRing']);yy=a['seamWorldY'];u=v[np.unique(f[g==group])];q=np.unique(u[np.isclose(u[:,1],yy,atol=1e-4)][:,[0,2]],axis=0).astype(float)
  # include actual old seam corners and all sampled candidate ring points except central cap center.
  dc=np.linalg.norm(q-old.mean(0),axis=1);q=q[dc>dc.max()*.5]
  corners=np.max([np.min(np.linalg.norm(q-p,axis=1))for p in old])
  gaps=np.max([dist_to_edges(z,old)for z in q])
  vv=v[np.unique(f[t==tid])];top=float(vv[:,1].max());error=abs(top-a['topWorldY'])
  out[n][key]={'seamSampleCount':len(q),'candidateToOldSeamMaxM':float(gaps),'oldSeamCornerToCandidateMaxM':float(corners),'topHeightWorldY':top,'topHeightTargetErrorM':error}
  assert gaps<.005 and corners<.005 and error<.002
 S=r['swfc'];cc=np.array(S['centerXZ']);theta=np.radians(S['axisAngleXZDeg']);U=np.array([np.cos(theta),np.sin(theta)]);N=np.array([-np.sin(theta),np.cos(theta)])
 p=lambda u,v,y:np.array([*([]),0]) # overwritten
 def P(u,w,y):q=cc+U*u+N*w;return np.array([q[0],y,q[1]])
 ray=rays(m,1);y0=S['lowerBridgeRoofMaxWorldY'];y1=S['apertureTopWorldY'];clear=0;nr=0
 # opening guaranteed central clear width above lower glazed bridge, including both directions.
 for y in np.linspace(y0+1.5,y1-1.5,5):
  for u in np.linspace(-16,16,9):
   for sign in [-1,1]:
    d=P(u,-sign*30,y)-P(u,sign*30,y);h=ray(P(u,sign*30,y),d);nr+=1;clear+=h is None
 # Verify both solid outer side piers exist by intersecting near longitudinal tips.
 hits=0;npier=0
 for y in np.linspace(y0+1.5,y1-1.5,5):
  for u in [-28,28]:
   for sign in [-1,1]:
    d=P(u,-sign*30,y)-P(u,sign*30,y);h=ray(P(u,sign*30,y),d);npier+=1;hits+=h is not None
 # Downward approach through aperture (below crossbar) meets the 97F roof,
 # not an invented opaque pane spanning the aperture top.
 roof=0;nroof=0
 for u in np.linspace(-18,18,13):
  for w in [-2.5,0,2.5]:
   z=ray(P(u,w,y1-2),[0,-1,0]);nroof+=1;roof+=z is not None and z[1] in (133,134,131,132)
 # Roof crest supports downward rays along channel. No full scene geometry test.
 crest=0;ncrest=0
 for u in [-20,-12,-6,0,6,12,20]:
  for w in [-2,0,2]:
   z=ray(P(u,w,S['topWorldY']+5),[0,-1,0]);ncrest+=1;crest+=z is not None
 out[n]['swfc'].update({'clearApertureBothDirectionRays':clear,'clearApertureTestCount':nr,'pylonFirstHitRays':hits,'pylonTestCount':npier,'lower97BridgeRoofHitRays':roof,'lower97BridgeRoofTestCount':nroof,'crestDownwardFirstHits':crest,'crestTestCount':ncrest})
 assert clear==nr and hits==npier and roof==nroof and crest==ncrest
# Compare actual geographic relative bearings from Shanghai deck center, without claiming source calibration.
D0=np.load(D.parent/'shanghai-118f-single-skin-candidate'/'shanghai-118f-nav-candidate.npz')['outer_boundary'].mean(0)
for n,r in R['variants'].items():
 res={}
 for key in ['jin','swfc']:
  d=np.array(r[key]['centerXZ'])-D0;dist=float(np.linalg.norm(d));az=float(np.degrees(np.arctan2(d[0],-d[1]))%360);elev=float(np.degrees(np.arctan2(r[key]['topWorldY']-544.22,dist)));res[key]={'azimuthDegTrueFromDeckCenter':az,'distanceM':dist,'tipElevationDeg':elev}
 d=abs((res['jin']['azimuthDegTrueFromDeckCenter']-res['swfc']['azimuthDegTrueFromDeckCenter']+180)%360-180)
 out[n]['bearingGeometry']=res;out[n]['relativeAzimuthGapDeg']=d
(D/'roof-geometry-audit-public.json').write_text(json.dumps({'variants':out,'limits':'Geometry-only tests on isolated candidate. Does not establish photographic realism, as-built dimensions, real scene visibility or exact camera pose.'},indent=2))
print(json.dumps(out,indent=2))
