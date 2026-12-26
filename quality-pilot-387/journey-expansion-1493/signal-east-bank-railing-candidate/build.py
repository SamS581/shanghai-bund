"""Bank-constrained 7.77m dark Bund railing, near Signal Plaza east-facing views.
No source imagery embedded; calibrated line evidence + exact OSM shoreline.
Local mesh diagnostic only, not real grade/access certification or route extension.
"""
from pathlib import Path
import json,numpy as np,xml.etree.ElementTree as ET
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;J=D.parent
a=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=a['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'))
f=np.array(cfg['targetXYZ'])-cfg['actualWalkingHeightCameraXYZ'];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def project(P,i):
 d=P-C[i];return np.array([449.5+600*d@r/(d@f),299.5-600*d@u/(d@f)])
# Actual photographed unobscured dark minima from local horizontal bars.
top={63:[[280,508],[300,508],[320,507],[340,506],[360,506],[380,505],[400,505]],64:[[165,492],[180,491],[210,491],[230,490],[260,490],[280,489],[420,487],[440,486],[455,486],[475,486]],65:[[15,498],[35,497],[55,497],[70,496],[90,496],[108,496],[145,495],[280,492],[300,492],[320,492],[340,492]],66:[[110,503],[130,503],[150,502],[170,502],[190,502],[205,502]]}
low={63:[[280,544],[300,543],[320,543],[340,542],[360,541],[380,540],[400,540]],64:[[165,525],[180,524],[210,523],[260,522],[280,522],[420,518],[440,518],[455,518],[475,518]],65:[[15,532],[35,532],[55,531],[70,531],[90,530],[108,529],[145,529],[280,525],[300,525],[320,524],[340,524]],66:[[110,537],[130,536],[150,536],[170,535],[190,535],[205,535]]}
foot={63:[[280,556],[300,555],[320,554],[340,553],[360,553],[380,552],[400,551]],64:[[165,535],[180,535],[210,534],[260,534],[280,533],[420,528],[440,527],[455,527],[475,527]],65:[[15,543],[35,542],[55,542],[70,541],[90,540],[108,539],[145,539],[280,535],[300,534],[320,534],[340,534]],66:[[110,547],[130,547],[150,546],[170,545],[190,545],[205,545]]}
train=[63,65,66];reserve=[64]
A=np.array(json.load(open(J/'signal-measured-east-lamp-candidate/east-visible-lamp-public.json'))['pointsWorldXYZ']['shaftFootOnPier'])[[0,2]]
O=json.load(open(J/'journey-map-plan-1493-public.json'))['originWGS84'];scale=np.array([O['metersPerDegLon'],-O['metersPerDegLat']]);origin=np.array([O['lon'],O['lat']]);root=ET.parse(J/'map/journey-corridor.osm').getroot();N={n.get('id'):(np.array([float(n.get('lon')),float(n.get('lat'))])-origin)*scale for n in root.findall('node')}
way=root.find("way[@id='160033684']");bank=np.array([N[n.get('ref')]for n in way.findall('nd')]);nodes=[n.get('ref')for n in way.findall('nd')]
d=np.diff(bank,axis=0);t=np.clip(np.sum((A-bank[:-1])*d,axis=1)/np.sum(d*d,axis=1),0,1);q=bank[:-1]+t[:,None]*d;idx=int(np.argmin(np.linalg.norm(q-A,axis=1)));B=q[idx];axis=d[idx]/np.linalg.norm(d[idx]);normal=np.array([-axis[1],axis[0]])
# Negative image-only offset had put the reconstructed lamps and rails outside
# bank. Exact bank line is primary plan constraint. 15cm inward is a nominal
# rail centreline setback, not geodetic survey. The visible curb front line is
# modeled 17cm farther inward.
p=B+.15*normal;theta=float(np.arctan2(axis[1],axis[0]));off=float(np.dot(p-A,normal))
def P(s,y,dx=0):
 zz=p+s*axis+dx*normal
 return np.array([zz[0],y,zz[1]])
def line(y,i,dx=0):
 a0=project(P(0,y,dx),i);b=project(P(10,y,dx),i);v=b-a0;return a0,np.array([-v[1],v[0]])/np.linalg.norm(v)
def err(y,obs,i,dx=0):
 a,n=line(y,i,dx)
 return (np.array(obs[i])-a)@n
def fun(y,ids):
 return np.concatenate([err(y0,obs,i,dx)for i in ids for y0,obs,dx in zip(y,(top,low,foot),(0,0,.17))])
ys=least_squares(lambda y:fun(y,train),[-2,-2.7,-2.9],loss='soft_l1',f_scale=.8).x
yt,yl,yf=ys
# Preserve conservative limits directly supported by visible top-rail pixels:
def station(x,i,y):
 Q=P(0,y)-C[i];d=np.array([axis[0],0,axis[1]]);alpha=(x-449.5)/600
 return (alpha*Q@f-Q@r)/(d@r-alpha*d@f)
ranges={str(i):[float(min(station(x,i,yt)for x,y in top[i])),float(max(station(x,i,yt)for x,y in top[i]))]for i in train+reserve}
s0=-8.67;s1=-.90
assert s0>=min(v[0]for k,v in ranges.items()if int(k) in train)-.01 and s1<=max(v[1]for k,v in ranges.items()if int(k) in train)+.01
# The imaged feature is straight, image plan geometry not extended beyond span.
# Existing source64 is retained as a disjoint development check, not holdout photo.
lineErrors={str(i):{name:[float(e)for e in err(y,obs,i,dx)]for name,y,obs,dx in zip(('top','lowestMetal','curbFoot'),ys,(top,low,foot),(0,0,.17))}for i in train+reserve}
MAT=[
 {'name':'dark charcoal rectangular steel cap and post','rgb':[.045,.050,.052],'roughness':.39,'metallic':.68},
 {'name':'thin dark horizontal metal infill','rgb':[.115,.119,.12],'roughness':.42,'metallic':.68},
 {'name':'stone curb body','rgb':[.40,.40,.375],'roughness':.88,'metallic':0.},
 {'name':'slightly lighter curb cap','rgb':[.49,.48,.45],'roughness':.83,'metallic':0.}
]
V=[];F=[];M=[];UV=[];parts=[]
def add(v,faces,mat,label):
 v=np.asarray(v,float);t=np.array([(face[0],face[j],face[j+1])for face in faces for j in range(1,len(face)-1)],int)
 e=np.sort(np.r_[t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]],axis=1);assert np.all(np.unique(e,axis=0,return_counts=True)[1]==2)
 q=v-v.mean(0);vol=np.einsum('ij,ij->i',q[t[:,0]],np.cross(q[t[:,1]],q[t[:,2]])).sum()/6
 assert abs(vol)>1e-10
 if vol<0:t=t[:,::-1];vol=-vol
 uv=[]
 for ids in t:
  q=v[ids]
  uv.append(np.column_stack([(q[:,[0,2]]-p)@axis,q[:,1]-yf]))
 off=len(V);V.extend(v.tolist());F.extend((t+off).tolist());M.extend([mat]*len(t));UV.extend(uv);parts.append(dict(name=label,triangles=len(t),volumeM3=float(vol)))
def box(a,b,y0,y1,dx0,dx1,mat,label):
 v=[P(s,y,dx)for y in (y0,y1) for s,dx in [(a,dx0),(b,dx0),(b,dx1),(a,dx1)]]
 add(v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat,label)
# Thick top dark profile, six thin horizontal rods actually resolved in source65
# x300 pixels: top492, six minima 498,502,507,511,515,519, bottom525.
# Exact post count and rod dimensions not surveyed. Nominal 0.9m spacing.
box(s0,s1,yt-.028,yt+.028,-.04,.04,0,'source-supported continuous dark top bar')
box(s0,s1,yl-.02,yl+.02,-.025,.025,0,'nominal lower frame at observed dark line')
for j in range(1,7):
 y=yt+(yl-yt)*j/7
 box(s0,s1,y-.007,y+.007,-.012,.012,1,f'visible thin horizontal infill {j}')
stations=np.linspace(s0+.027,s1-.027,int(np.ceil((s1-s0)/.92))+1)
for j,s in enumerate(stations):
 box(s-.027,s+.027,yl-.01,yt+.012,-.035,.035,0,f'inferred rectangular support post {j}')
# Separate curb mesh optional: projected near-side base line 17cm inward.
# Rail is 15cm inward of mapped bank; curb outer side no farther than 2cm
# inward of exact bank, upper curb face nominal supported by lowest line.
def export(file):
 v=np.asarray(V,np.float32);f=np.asarray(F,np.int32);m=np.asarray(M,np.int16);uv=np.asarray(UV,np.float32)
 area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1);assert (area>1e-8).all()
 np.savez_compressed(file,V=v,F=f,M=m,UV=uv)
 return dict(vertices=len(v),triangles=len(f),closedComponents=len(parts),boundsXYZ=[v.min(0).tolist(),v.max(0).tolist()],minTriangleDoubleAreaM2=float(area.min()))
railmesh=export(D/'signal-east-bank-rail-7m-unselected.npz')
V.clear();F.clear();M.clear();UV.clear();parts.clear()
box(s0,s1,yf,yl-.037,-.13,.17,2,'stone curb near face constrained by source line')
box(s0,s1,yl-.037,yl+.005,-.14,.18,3,'nominal stone curb coping')
curbmesh=export(D/'signal-east-bank-curb-7m-unselected.npz')
rep=dict(status='bank-constrained source-projection candidate; not actual survey, safety or navigation approval',
 sourceShoreline='OpenStreetMap way160033684 © OSM contributors ODbL1.0',mapSegmentIndex=idx,mapNodeIds=nodes[idx:idx+2],mapSegmentXZ=bank[idx:idx+2].tolist(),inlandSetbackM=.15,
 railAnchorXZ=p.tolist(),tangentXZ=axis.tolist(),inwardNormalXZ=normal.tolist(),supportedRailPathXZ=[P(s0,yt)[[0,2]].tolist(),P(s1,yt)[[0,2]].tolist()],lengthM=s1-s0,
 topCenterY=float(yt),lowestMetalCenterY=float(yl),curbFootY=float(yf),totalNominalHeightM=float(yt-yf),railOnlyHeightM=float(yt-yl),
 extentProjectionEvidenceStationsM=ranges,nominalPanelPostCount=len(stations),nominalPostSpacingM=float(np.diff(stations).mean()),thinInfillCount=6,
 sourceIds={'training':train,'developmentReserve':reserve},sourceReprojectionSignedDistancePx=lineErrors,trainingMedianAbsLineErrorPx=float(np.median(abs(fun(ys,train)))),trainingP90AbsLineErrorPx=float(np.percentile(abs(fun(ys,train)),90)),reserveMedianAbsLineErrorPx=float(np.median(abs(fun(ys,reserve)))),reserveMaxAbsLineErrorPx=float(np.max(abs(fun(ys,reserve)))),
 uncertainty={'lampAnchorPlanDistanceFromMappedShoreM':float(np.linalg.norm(A-B)),'lampAxisAdjusted':False,'freeImageOnlyFitProjection':'Shared plane optimizer 2.61m waterward of lamp gives median train ~1.04px but violates mapped shoreline alignment and disagrees with physical lamp pier adjacency. It is not selected.','earlier0p5mLampConstraint':'Top −2.636, lowest rail −3.469, curb foot −3.671, median training1.53px /64 reserve1.38px, still waterward 2.5–3.5m of map. Absolute plan/Y ambiguity real, not survey.','noGuardSafetyClaim':'Nominal height <1m due map-constrained projection. Actual height/lean/curb profile and exact camera near-field calibration unknown; keep non-navigable local visibility candidate.'},
 materials=MAT,railMesh=railmesh,optionalCurbMesh=curbmesh,
 details='Six thin horizontal rods inferred from exact grayscale minima in source65 x300 and consistent other views. Thickness and posts estimated. Mesh stops inside visible training line union; neither endpoint claimed pier/door/transition. Source images not copied into geometry. No full route or ferry expansion.',limits=['OSM bank is approximate plan source; rail setback0.15m a hypothesis. Source optical pose near-field errors substantial; no ground elevation survey.','Both physical meshes closed; support geometry must be checked in actual render/scene. Curb y may not coincide with proposed deck; do not alter walk route or infer safety.','No renderer test or shared scene changes. Source64 is same feature development reserve, not whole-photo holdout.'])
(D/'signal-east-bank-rail-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps({k:v for k,v in rep.items()if k not in ('sourceReprojectionSignedDistancePx','materials')},indent=2))
