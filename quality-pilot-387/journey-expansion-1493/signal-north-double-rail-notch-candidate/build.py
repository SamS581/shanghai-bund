"""Bounded north recessed double rail from same calibrated panoramic views. No source pixels embedded, not a walkable path."""
from pathlib import Path
import numpy as np,json,xml.etree.ElementTree as ET
from PIL import Image,ImageDraw
D=Path(__file__).resolve().parent;J=D.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));f=np.array(cfg['targetXYZ'])-cfg['actualWalkingHeightCameraXYZ'];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def proj(P,i):
 d=P-C[i];return np.column_stack([449.5+600*d@r/(d@f),449.5-600*d@u/(d@f)]),d@f
O=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84'];scale=np.array([O['metersPerDegLon'],-O['metersPerDegLat']]);origin=np.array([O['lon'],O['lat']]);R=ET.parse(J/'map/journey-corridor.osm').getroot();N={n.get('id'):(np.array([float(n.get('lon')),float(n.get('lat'))])-origin)*scale for n in R.findall('node')};way=R.find("way[@id='160033684']");bank=np.array([N[n.get('ref')]for n in way.findall('nd')])

from scipy.optimize import least_squares
yaw=np.deg2rad(42.);fy=f[1];fh=f.copy();fh[1]=0.;fh/=np.linalg.norm(fh);f=np.sqrt(1-fy*fy)*(np.cos(yaw)*fh-np.sin(yaw)*r)+np.array([0,fy,0]);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# nearest map vertex68 segment anchor; fitted notch central rail may be INLAND.
A=np.array([210.,516.])
top={62:[[515,745],[545,754],[575,763],[605,771],[635,779],[665,786],[695,795],[725,803],[755,812],[785,820]],63:[[420,637],[440,640],[460,644],[480,647],[500,650],[520,654],[535,656]],64:[[390,613],[405,616],[420,618],[435,620],[448,622]],65:[[310,604],[323,606],[338,608],[350,610],[365,612],[380,612]],66:[[257,600],[270,603],[285,605],[298,606]]}
low={63:[[440,671],[460,676],[500,684],[520,688],[535,690]],64:[[390,642],[405,643],[420,645],[435,648],[448,651]],65:[[310,631],[323,630],[338,633],[350,635],[365,638],[380,639]],66:[[257,624],[270,626],[285,629],[298,631]]}
foot={63:[[440,683],[460,687],[500,695],[520,699],[535,702]],64:[[390,647],[405,651],[420,653],[435,656],[448,659]],65:[[310,634],[323,637],[338,640],[350,642],[365,646],[380,647]],66:[[257,630],[270,632],[285,635],[298,637]]}
# Common 3D straight line, grid marks from visible top and lower curb.
def line(z,i,yy,dx=0):
 th,off=z[:2];d=np.array([np.cos(th),np.sin(th)]);n=np.array([-d[1],d[0]]);p=A+(off+dx)*n
 Q=np.array([[p[0],yy,p[1]],[p[0]+7*d[0],yy,p[1]+7*d[1]]]);a,b=proj(Q,i)[0];v=b-a
 return a,np.array([-v[1],v[0]])/np.linalg.norm(v)
def fun(z,ids):
 e=[]
 for i in ids:
  for y,o,dx in zip(z[2:],(top,low,foot),(0,0,.17)):
   if i not in o:continue
   a,n=line(z,i,y,dx);e.extend((np.array(o[i])-a)@n)
 return np.array(e)
for ids,res in [([63,64,65],[62,66]),([62,63,65],[64,66]),([62,63,64],[65,66])]:
 for loss in ['linear','soft_l1']:
  z=least_squares(lambda z:fun(z,ids),[1.,0,-2,-2.8,-3],bounds=([.3,-20,-6,-7,-8],[1.8,20,2,1,0]),loss=loss,f_scale=1.2).x
  print('train',ids,loss,z,'med',np.median(abs(fun(z,ids))),'res',[(i,np.median(abs(fun(z,[i]))),np.max(abs(fun(z,[i]))))for i in res])
z=least_squares(lambda z:fun(z,[62,63,64]),[1.,0,-2,-2.8,-3],bounds=([.3,-20,-6,-7,-8],[1.8,20,2,1,0]),loss='linear').x
th,off,*ys=z;dd=np.array([np.cos(th),np.sin(th)]);nn=np.array([-dd[1],dd[0]]);P=A+off*nn
def st(x,i,p=P,dx=dd,y=ys[0]):
 Q=np.array([p[0],y,p[1]])-C[i];d3=np.array([dx[0],0,dx[1]]);a=(x-449.5)/600;return (a*Q@f-Q@r)/(d3@r-a*d3@f)
for i,o in top.items():print('span',i,min(st(x,i)for x,y in o),max(st(x,i)for x,y in o))
def bd(q):
 a=np.diff(bank,axis=0);t=np.clip(np.sum((q-bank[:-1])*a,axis=1)/np.sum(a*a,axis=1),0,1);p=bank[:-1]+t[:,None]*a;i=int(np.argmin(np.linalg.norm(p-q,axis=1)));return i,float(np.linalg.norm(q-p[i])),p[i]
print('front axis',P,dd,nn,'bank',bd(P))
rear={62:[[515,728],[545,737],[605,752],[635,759],[665,767],[695,775],[725,782],[755,790],[785,797]],63:[[420,631],[440,635],[460,639],[480,642],[500,645],[520,648],[535,651]],64:[[390,609],[405,611],[420,613],[435,615],[448,617]],65:[[310,600],[323,602],[338,604],[350,606],[365,607],[380,608]],66:[[257,596],[270,599],[285,601],[298,602]]}
def fr(zR,ids):
 zr=[zR[0],zR[1]];E=[]
 for i in ids:
  q,n=line(zr,i,zR[2],0);E.extend((np.array(rear[i])-q)@n)
 return np.array(E)
zr=least_squares(lambda z:fr(z,[62,63,64]),[th,off-.3,ys[0]],bounds=([.3,-20,-6],[1.8,20,2]),loss='linear').x
thR,oR,yR=zr;dR=np.array([np.cos(thR),np.sin(thR)]);nR=np.array([-dR[1],dR[0]]);pr=A+oR*nR
print('rear fit',zr,pr,'train',np.median(abs(fr(zr,[62,63,64]))),'res',[np.median(abs(fr(zr,[i])))for i in [65,66]],'plan offset',np.dot(pr-P,nn),'bank',bd(pr))
# Exact bank line and separate inward setbacks. Reparameterize at mapped segment midpoint.
bankA=bank[68];bankD=bank[69]-bankA;bankD/=np.linalg.norm(bankD);bankN=np.array([-bankD[1],bankD[0]])
def fitfixed(off,rearO=False):
 p=bankA+off*bankN
 def err(y,i,o,dx=0):
  q=proj(np.array([[p[0]+35*bankD[0]+dx*bankN[0],y,p[1]+35*bankD[1]+dx*bankN[1]],[p[0]+55*bankD[0]+dx*bankN[0],y,p[1]+55*bankD[1]+dx*bankN[1]]]),i)[0];v=q[1]-q[0];N=np.array([-v[1],v[0]])/np.linalg.norm(v);return (np.array(o[i])-q[0])@N
 def fun0(Y,ids):
  E=[]
  for i in ids:
   for j,o in enumerate([rear] if rearO else [top,low,foot]):
    if i in o:E.extend(err(Y[j],i,o,0 if j!=2 else .17))
  return np.array(E)
 init=[ys[0]] if rearO else ys
 yy=least_squares(lambda y:fun0(y,[62,63,64]),init,loss='linear').x
 print('fixed',rearO,off,yy,'train',np.median(abs(fun0(yy,[62,63,64]))),'reserve',[(i,np.median(abs(fun0(yy,[i]))),np.max(abs(fun0(yy,[i]))))for i in [65,66]])
 return yy
for off in [.15,.4,.55,.7]:fitfixed(off)
for off in [.02,.15,.3]:fitfixed(off,True)
yyF=fitfixed(.55);yyR=fitfixed(.02,True)
pF=bankA+.55*bankN;pR=bankA+.02*bankN
fs={i:[st(x,i,pF,bankD,yyF[0])for x,y in o]for i,o in top.items()}
rs={i:[st(x,i,pR,bankD,yyR[0])for x,y in o]for i,o in rear.items()}
for i in [62,63,64,65,66]:print('map spans',i,[min(fs[i]),max(fs[i])],[min(rs[i]),max(rs[i])])
# Map position prior 7.77m central start in same segment.
old=json.load(open(J/'signal-east-bank-railing-candidate/signal-east-bank-rail-public.json'))
print('prior start/end mapped stations',[(np.array(q)-bankA)@bankD for q in old['supportedRailPathXZ']])
# Exact mapped shoreline variant: front inset0.55m, rear only20mm inside bank.
# No unseen deck area or diagonal turns fabricated.
s0=46.11;s1=48.90
pF=bankA+.55*bankN;pR=bankA+.02*bankN;yT,yL,yB=yyF;yRT=yyR[0]
assert s0>=min(min(fs[i])for i in [62,63,64]) and s1<=max(max(fs[i])for i in [62,63,64])
assert s0>=min(min(rs[i])for i in [62,63,64]) and s1<=max(max(rs[i])for i in [62,63,64])
MAT=[
 {'name':'dark charcoal thick front handrail and post','rgb':[.042,.049,.054],'roughness':.39,'metallic':.65},
 {'name':'slender dark horizontal steel wire','rgb':[.14,.145,.145],'roughness':.42,'metallic':.65},
 {'name':'visible gray stone plinth','rgb':[.39,.40,.38],'roughness':.86,'metallic':0.},
 {'name':'visible pale gray coping','rgb':[.48,.48,.45],'roughness':.84,'metallic':0.},
 {'name':'rear slender painted metal rail','rgb':[.15,.16,.145],'roughness':.49,'metallic':.58}
]
V=[];F=[];M=[];UV=[];parts=[]
def box(p,a,b,y0,y1,o0,o1,m,label):
 def point(s,y,q):
  xz=p+s*bankD+q*bankN;return [xz[0],y,xz[1]]
 v=np.array([point(s,y,q)for y in (y0,y1)for s,q in [(a,o0),(b,o0),(b,o1),(a,o1)]],float)
 faces=[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
 t=np.array([(f[0],f[j],f[j+1])for f in faces for j in range(1,len(f)-1)],int);q=v-v.mean(0);norm=np.cross(q[t[:,1]]-q[t[:,0]],q[t[:,2]]-q[t[:,0]]);rev=np.einsum('ij,ij->i',norm,q[t].mean(1))<0;t[rev]=t[rev,::-1]
 ed=np.r_[t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]];k=np.ravel_multi_index((np.minimum(ed[:,0],ed[:,1]),np.maximum(ed[:,0],ed[:,1])),(len(v),len(v)));_,inv,count=np.unique(k,return_inverse=True,return_counts=True);assert (count==2).all() and (np.bincount(inv,weights=np.where(ed[:,0]<ed[:,1],1,-1))==0).all()
 assert np.einsum('ij,ij->i',q[t[:,0]],np.cross(q[t[:,1]],q[t[:,2]])).sum()>0
 off=len(V);V.extend(v.tolist());F.extend((t+off).tolist());M.extend([m]*len(t));UV.extend([np.column_stack([(v[k][:,[0,2]]-bankA)@bankD,v[k][:,1]-yB]).tolist()for k in t]);parts.append(label)
def save(name):
 v=np.array(V,np.float32);f=np.array(F,np.int32);m=np.array(M,np.int16);uv=np.array(UV,np.float32);A=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1);assert A.min()>1e-8
 np.savez_compressed(D/name,V=v,F=f,M=m,UV=uv);r=dict(vertices=len(v),triangles=len(f),closedComponents=len(parts),boundsXYZ=[v.min(0).tolist(),v.max(0).tolist()],minTriangleDoubleAreaM2=float(A.min()));V.clear();F.clear();M.clear();UV.clear();parts.clear();return r
# Actual front guard structure: thick cap, several visible horizontal dark
# rods, gray plinth. Front rail panel posts lean in source close views; their
# exact out-of-plane angle is not surveyed, retained nominal vertical.
box(pF,s0,s1,yT-.025,yT+.025,-.045,.045,0,'thick front dark cap')
box(pF,s0,s1,yL-.018,yL+.018,-.025,.025,0,'lowest observed metal line')
for j in range(1,7):
 y=yT+(yL-yT)*j/7
 box(pF,s0,s1,y-.007,y+.007,-.012,.012,1,'front visible horizontal rod')
for st0 in np.linspace(s0+.03,s1-.03,4):
 box(pF,st0-.035,st0+.035,yL-.01,yT+.01,-.04,.04,0,'front nominal dark post')
front=save('north-notch-front-guard-unselected.npz')
box(pF,s0,s1,yB,yL-.038,-.13,.17,2,'front visible low gray stone plinth')
box(pF,s0,s1,yL-.038,yL+.006,-.14,.18,3,'front visible coping')
curb=save('north-notch-front-curb-unselected.npz')
# Rear source-visible *upper* rail and slim posts; lower part hidden by
# front structure or water-side geometry. No invented lower deck/ground.
box(pR,s0,s1,yRT-.016,yRT+.016,-.012,.012,4,'rear observed thin upper rail')
for st0 in np.arange(s0+.03,s1-.02,.30):
 box(pR,st0-.014,st0+.014,yRT-.33,yRT+.007,-.013,.013,4,'rear visible upper post section')
rearMesh=save('north-notch-rear-upper-rim-only-unselected.npz')
# Persist exact projection errors for independently reserved photographs.
def fixed_report(off,yy,obs):
 p=bankA+off*bankN
 ans={}
 for i in [62,63,64,65,66]:
  e=[]
  for j,o in enumerate(obs):
   if i not in o:continue
   dx=.17 if j==2 else 0;y=yy[j];Q=np.array([[p[0]+35*bankD[0]+dx*bankN[0],y,p[1]+35*bankD[1]+dx*bankN[1]],[p[0]+55*bankD[0]+dx*bankN[0],y,p[1]+55*bankD[1]+dx*bankN[1]]]);a,b=proj(Q,i)[0];v=b-a;n0=np.array([-v[1],v[0]])/np.linalg.norm(v);e.extend(((np.array(o[i])-a)@n0).tolist())
  ans[str(i)]=e
 return ans
eF=fixed_report(.55,yyF,[top,low,foot]);eR=fixed_report(.02,yyR,[rear])
def stats(e):
 return {'trainMedianAbsPx':float(np.median(abs(np.array([x for i in [62,63,64]for x in e[str(i)]])))),'reserveByCamera':{str(i):dict(medianAbsPx=float(np.median(abs(np.array(e[str(i)])))),maxAbsPx=float(np.max(abs(np.array(e[str(i)])))))for i in [65,66]}}
report=dict(status='unselected short north recessed double rail visual candidate only; no full deck or guard safety/route claim',
 sourceMap='© OpenStreetMap contributors ODbL1.0 way160033684 segment68',
 exactBankSegmentXZ=bank[68:70].tolist(),mapStationRangeM=[s0,s1],lengthM=s1-s0,sourcePerspective={'F':600,'W':900,'H':900,'yawLeftDeg':42,'cameraCalibration':'1559 corrected C/R, 1666 direction delta rotated left 42deg; same original panorama views'},
 front=dict(inlandSetbackM=.55,topY=float(yT),lowestMetalY=float(yL),curbFootY=float(yB),pathXZ=[(pF+s0*bankD).tolist(),(pF+s1*bankD).tolist()],trainingObservationRangeByCamera={str(i):[float(min(v)),float(max(v))]for i,v in fs.items()},projectionStats=stats(eF),errors=eF),
 rear=dict(inlandSetbackM=.02,topY=float(yRT),pathXZ=[(pR+s0*bankD).tolist(),(pR+s1*bankD).tolist()],trainingObservationRangeByCamera={str(i):[float(min(v)),float(max(v))]for i,v in rs.items()},projectionStats=stats(eR),errors=eR),
 priorCentralRailStartMapStationM=float((np.array(old['supportedRailPathXZ'][0])-bankA)@bankD),unbuiltGapM=float((np.array(old['supportedRailPathXZ'][0])-bankA)@bankD-s1),explicitGapReason='Actual lamp piers and diagonal turns visible north42 camera photos; no independent exact turn/ground connection validated. No fake continuity.',
 trainCameras=[62,63,64],sameFeatureReserveCameras=[65,66],materials=MAT,meshes={'front':front,'frontCurb':curb,'rearUpperOnly':rearMesh},
 limitations=['Front and rear line placements constrained to mapped shoreline. No measurements of unseen rear lower support or exact panel count; rear component intentionally upper visible line and short posts only.','Only 2.79m straight supported central notch, no extension of surrounding deck or stairs; both diagonal returns unmodeled. Entire camera network pose uncertainty remains.','No copied source imagery, no scene edits and no actual render.'])
(D/'north-notch-double-rail-public.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items()if k not in ('front','rear','materials','limitations')},indent=2))
