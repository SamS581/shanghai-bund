"""Isolated source-constrained recessed stair geometry, not a navigable shortcut."""
from pathlib import Path
import numpy as np,json
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parent;J=P.parent
D=json.load(open(P/'stair-fit-public.json'));q=np.array(D['q']);o=np.array(D['originXZ']);a=np.array(D['axisSouthXZ']);n=np.array(D['axisRiverXZ'])
s0,s1,s2,s3,s4=q[::2][:5];t0,t1=D['mouthTrainMedianT'];Y1=q[3];Y3=q[7]
G=np.load(J/'signal-upper-paving-material-1735/overview-grid-private.npz')['Q'].reshape(-1,3);G=G[np.isfinite(G[:,1])];tree=cKDTree(G[:,[0,2]])
def ground(s,t):
 xz=o+s*a+t*n;dist,idx=tree.query(xz)
 assert dist<.13,(s,t,dist)
 return float(G[idx,1])
# actual upper edge, slope across width minimal. Start grade connects old floor.
Y0=np.mean([ground(s0,t)for t in np.linspace(t0,t1,9)])
w=t1-t0
materials=[
 {'id':0,'name':'medium textured weathered granite steps','baseColor':[.23,.25,.25],'roughness':.83,'metallic':0},
 {'id':1,'name':'dark recessed granite risers','baseColor':[.13,.15,.15],'roughness':.88,'metallic':0},
 {'id':2,'name':'lower mottled blue gray paving','baseColor':[.19,.22,.23],'roughness':.85,'metallic':0},
 {'id':3,'name':'pale weathered masonry top wall','baseColor':[.44,.44,.40],'roughness':.83,'metallic':0},
 {'id':4,'name':'darker lower wall band','baseColor':[.24,.26,.25],'roughness':.85,'metallic':0},
 {'id':5,'name':'dark iron upper guards','baseColor':[.046,.055,.057],'roughness':.6,'metallic':.62},
 {'id':6,'name':'brushed steel stair center rail','baseColor':[.47,.50,.50],'roughness':.32,'metallic':.76},
 {'id':7,'name':'yellow worn warning nosing','baseColor':[.48,.35,.095],'roughness':.78,'metallic':0},
 {'id':8,'name':'dark matte ventilator frames','baseColor':[.08,.09,.09],'roughness':.65,'metallic':.4},
 {'id':9,'name':'unlettered dark sign panel','baseColor':[.035,.04,.045],'roughness':.59,'metallic':0}]
V=[];F=[];M=[];UV=[];parts=[]
def xyz(s,t,y):
 xz=o+s*a+t*n;return np.array([xz[0],y,xz[1]])
def add(v,polys,mat,name):
 v=np.array(v,float);f=np.array([(p[0],p[j],p[j+1])for p in polys for j in range(1,len(p)-1)],np.int32)
 if len(f)==0:return
 qq=v-v.mean(0);vol=np.einsum('ij,ij->i',qq[f[:,0]],np.cross(qq[f[:,1]],qq[f[:,2]])).sum()/6
 if vol<0:f=f[:,::-1]
 vv=v[f];nor=np.cross(vv[:,1]-vv[:,0],vv[:,2]-vv[:,0]);area=np.linalg.norm(nor,axis=1);assert area.min()>1e-10,(name,area.min());nor/=area[:,None]
 st=np.stack([((v[:,[0,2]]-o)@a),((v[:,[0,2]]-o)@n),v[:,1]],1)
 for ids,nn in zip(f,nor):
  b=st[ids];uv=b[:,[0,1]]if abs(nn[1])>.5 else b[:,[0,2]]if abs(nn[[0,2]]@n)>.5 else b[:,[1,2]]
  UV.append(uv)
 F.extend(f+len(V));V.extend(v);M.extend([mat]*len(f));parts.append((name,len(f),float(abs(vol))))
def box(S,T,Y,mat,name):
 sa,sb=S;ta,tb=T;ya,yb=Y
 v=[xyz(s,t,y)for y in [ya,yb]for s,t in [(sa,ta),(sb,ta),(sb,tb),(sa,tb)]]
 add(v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat,name)
def wedge(S,T,yb,top0,top1,mat,name):
 sa,sb=S;ta,tb=T
 v=[xyz(sa,ta,yb),xyz(sb,ta,yb),xyz(sb,tb,yb),xyz(sa,tb,yb),xyz(sa,ta,top0),xyz(sb,ta,top1),xyz(sb,tb,top1),xyz(sa,tb,top0)]
 add(v,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat,name)
def tube(p0,p1,r,mat,name,N=10):
 p0,p1=np.asarray(p0),np.asarray(p1);d=p1-p0;d/=np.linalg.norm(d);u=np.cross(d,[0,1,0]);u=np.array([1.,0.,0.])if np.linalg.norm(u)<1e-10 else u/np.linalg.norm(u);v=np.cross(d,u);angs=np.arange(N)*2*np.pi/N;ring=r*(np.cos(angs)[:,None]*u+np.sin(angs)[:,None]*v)
 add(np.r_[p0+ring,p1+ring],[(j,(j+1)%N,(j+1)%N+N,j+N)for j in range(N)]+[tuple(range(N-1,-1,-1)),tuple(range(N,2*N))],mat,name)
def tr_profile(start,end,y0,y1,count):
 # First tread one riser below upper approach. Exact end equals landing level.
 ss=np.linspace(start,end,count+1);yy=np.linspace(y0,y1,count+1)
 for j in range(count):
  # Solid step body; each independent rectangular closed prism, top at tread height.
  top=float(yy[j+1]);box((ss[j],ss[j+1]),(t0,t1),(Y3-.20,top),0,'closed granite tread support')
  # Darkened vertical riser veneer and thin anti-slip detail where source visible.
  if j==0 or j==count-1:
   box((ss[j]+.007,ss[j]+.038),(t0+.03,t1-.03),(top,top+.002),7,'warning nosing strip, inferred width')
 return ss,yy
# actual visible source approx ten treads per flight; nominal subdivision inferred.
N1=10;N2=10
ssA,yyA=tr_profile(s0,s1,Y0,Y1,N1)
box((s1,s2),(t0,t1),(Y3-.20,Y1),0,'closed mid landing')
ssB,yyB=tr_profile(s2,s3,Y1,Y3,N2)
box((s3,s4),(t0,t1),(Y3-.20,Y3),2,'closed lower corridor floor')
# lower wall along cut perimeter; 0.18m inside the cavity, outside upper bypass.
wall=.16
stations=np.linspace(s0,s4,36)
for side,T in [('landward',(t0,t0+wall)),('riverward',(t1-wall,t1))]:
 vv=T[0]if side=='landward'else T[1];tops=[ground(s,vv)for s in stations]
 for j,(sa,sb)in enumerate(zip(stations[:-1],stations[1:])):
  y0,y1=tops[j],tops[j+1]
  # lower wall solid, continuous to y=-6.34. Upper material is separate veneer
  # below a fitted top; no floating or uncovered trench cheek.
  wedge((sa,sb),T,Y3-.22,y0,y1,4,side+' full masonry wall')
  # Thin upper light gray cladding uses explicit sloped quad, no overlapping solid.
  inward=T[1]if side=='landward'else T[0];inward+=.001 if side=='landward'else-.001
  v=[xyz(sa,inward,y0),xyz(sb,inward,y1),xyz(sb,inward,y1-.85),xyz(sa,inward,y0-.85)]
  add(v,[(0,1,2,3)],3,side+' pale upper cladding')
 # Longitudinal top rail guard, follows exact represented upper edge elevation;
 # continuous dark iron horizontal tubes, posts at ~1.15m to match source.
 tt=vv+(.08 if side=='landward'else-.08)
 for s in np.linspace(s0,s4,16):
  y=ground(s,vv)
  tube(xyz(s,tt,y),xyz(s,tt,y+1.01),.035,5,side+' vertical guard post')
 for sa,sb in zip(stations[:-1],stations[1:]):
  ya,yb=ground(sa,vv),ground(sb,vv)
  for off in [.27,.43,.60,.77,1.01]:
   tube(xyz(sa,tt,ya+off),xyz(sb,tt,yb+off),.024 if off<1 else .043,5,side+' guard rail')
# Terminal closure wall visually present (no inferred door/route behind).
Yend0,Yend1=ground(s4,t0),ground(s4,t1);endTop=max(Yend0,Yend1)
box((s4-.19,s4),(t0,t1),(Y3-.22,endTop),4,'bounded lower corridor terminal wall')
for t in np.linspace(t0,t1,5):
 tube(xyz(s4-.08,t,endTop),xyz(s4-.08,t,endTop+1.0),.035,5,'terminal guard post')
for off in [.27,.43,.6,.77,1.0]:tube(xyz(s4-.08,t0,endTop+off),xyz(s4-.08,t1,endTop+off),.028 if off<1 else .04,5,'terminal guard')
# Center stainless handrail continuous over both flights and middle landing,
# source-visible split between stair lanes. Posts on tread surfaces.
mid=(t0+t1)/2.
profiles=[(s0,Y0),(s1,Y1),(s2,Y1),(s3,Y3)]
for (sa,ya),(sb,yb)in zip(profiles[:-1],profiles[1:]):
 for off in [.27,.43,.6,.78,.96]:
  tube(xyz(sa,mid,ya+off),xyz(sb,mid,yb+off),.024 if off<.9 else .039,6,'center stair rail')
 for s in np.linspace(sa,sb,max(2,int((sb-sa)/.85)+1)):
  y=ya+(yb-ya)*(s-sa)/(sb-sa);tube(xyz(s,mid,y-.105),xyz(s,mid,y+.96),.029,6,'center stair support')
# Bounded visible grille and sign, recovered approximate wall plane feature centers
# from three independent training captures. Dimensions not measured.
for sc in [19.9,20.7]:
 yc=-4.44;tt=t1-wall-.012
 box((sc-.38,sc+.38),(tt-.03,tt),(yc-.31,yc+.31),8,'vent frame')
 for y in np.linspace(yc-.26,yc+.26,12):box((sc-.35,sc+.35),(tt-.039,tt-.022),(y-.009,y+.009),6,'vent louver')
box((17.05,17.90),(t1-wall-.018,t1-wall),( -4.25,-3.93),9,'source-visible dark sign, blank no reproduced text')
V=np.array(V,np.float32);F=np.array(F,np.int32);M=np.array(M,np.int16);UV=np.array(UV,np.float32)
area=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)/2
assert area.min()>1e-9 and F.max()<len(V) and len(F)==len(M)==len(UV)
np.savez_compressed(P/'recessed-stair-physical-candidate.npz',V=V,F=F,M=M,UV=UV)
# Sampling surface profile for exact lower terrain occlusion audit.
def walking_y(s):
 if s<s1:return yyA[min(N1,int((s-s0)/(s1-s0)*N1)+1)]
 if s<s2:return Y1
 if s<s3:return yyB[min(N2,int((s-s2)/(s3-s2)*N2)+1)]
 return Y3
checks=[]
for s in np.linspace(s0+.03,s4-.03,120):
 y=float(walking_y(s))
 for t in np.linspace(t0+wall+.025,t1-wall-.025,7):
  p=xyz(s,t,y);checks.append([float(s),float(t),p.tolist(),y])
mask={'footprintST':[s0,s4,t0,t1],'worldOriginXZ':o.tolist(),'southAxisXZ':a.tolist(),'riverAxisXZ':n.tolist(),'yFloorMinimum':float(Y3),'floorClearanceThresholdM':.035,'maximumOriginalUpperY':float(max(tops)),'rule':'Only if actual downward BVH finds old generic underlying terrain intruding above constructed cavity floor by >0.035m and below/at old upper grade within this exact footprint: selectively clip that terrain face portion at the same rectangle using barycentric partition, or hide only intruding triangles; never clip water, unrelated city land, lower terrain outside cavity or geometry below new floor. Need preserve continuity on rectangle edges. Verify rays after cut from original image camera and above actual floor, no navigation claim.','auditSamples':checks}
(P/'underlying-terrain-occlusion-audit-private.json').write_text(json.dumps(mask,indent=2))
rep={'sourceFit':D,'mesh':{'file':'recessed-stair-physical-candidate.npz','vertices':len(V),'triangles':len(F),'minTriangleAreaM2':float(area.min()),'boundsXYZ':[V.min(0).tolist(),V.max(0).tolist()]},'gradeJoin':{'existingTopY':float(Y0),'fittedVisibleNoseY':q[1],'differenceM':float(Y0-q[1]),'choice':'Fit F0 is lower by about .45m than current upper mesh. Candidate starts at actual upper surface threshold and divides physically coherent first flight into 10 risers; cannot reproduce exact fitted F0 height at same station. Lower landing/floor retained; source top-mouth position unchanged. This is explicit grade adaptation requiring render evaluation, no exact stair-count claim.'},'upperFlight':{'count':N1,'runM':float((s1-s0)/N1),'riseM':float((Y0-Y1)/N1)},'middleLandingRunM':float(s2-s1),'lowerFlight':{'count':N2,'runM':float((s3-s2)/N2),'riseM':float((Y1-Y3)/N2)},'lowerCorridorRunM':float(s4-s3),'clearWidthExcludingWallM':float(w-2*wall),'guardHeightM':1.01,'limits':'Independent static physical visual reconstruction; dimensions approximate and actual stairs inaccessible unless separately authorized/verified nav path. Source shows guardrails, split staircase, stone cladding, grilles and blank sign; unseen wall structure inferred. Cut recipe strictly isolated; support rails and terminal barrier authored. Source camera route stays clear of hole but current gameplay route not verified. Lower underlying terrain potential occlusion handled separately by parent actual BVH audit.'}
(P/'stair-mesh-public.json').write_text(json.dumps(rep,indent=2));(P/'materials-public.json').write_text(json.dumps({'materials':materials,'limits':'authored physical materials, no embedded reference pixels; colors and roughness estimates only'},indent=2));print(rep['mesh'],rep['gradeJoin'],rep['upperFlight'],rep['lowerFlight'])
