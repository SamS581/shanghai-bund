"""Source-constrained parametric 259m Pearl Tower glass annulus prototype.
Reported circumference 150m, clear transparent width 2.15m, 24 fan
modules. Pane subdivisions, glass thickness, wall height and framing
are inferred from historical licensed views, not surveyed dimensions.
No current interior connector or playable geometry asserted.
"""
from pathlib import Path
import numpy as np,json,math
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');o=p/'journey-expansion-1493/pearl-gallery-1498';o.mkdir(exist_ok=True)
# Previously verified physical Pearl shell source fit CP1275. Confirm
# against recovery file whenever available; never use map center as a
# substitute for the measured shell axis.
r=p/'north-context-mapillary-1214/historic-opposite-1269/pearl-registration-1275-private.json'
C=np.array([883.4889083593732,275.0576844624626,-251.6992518569958])
if r.exists():assert np.allclose(C,json.load(open(r))['centersXYZ'][0],atol=.001)
floor=259+C[1]-272.5;axis=C[[0,2]];outer=150/(2*math.pi);inner=outer-2.15;V=[];F=[];M=[]
def pos(rad,theta,y):
 return [axis[0]+rad*math.cos(theta),y,axis[1]+rad*math.sin(theta)]
def add(v,f,m):
 k=len(V);V.extend(v);F.extend([[k+i for i in q]for q in f]);M.extend([m]*len(f))
def sector(r0,r1,a,b,y0,y1,m,n=4):
 v=[pos(rad,t,y)for y in(y0,y1)for rad in(r0,r1)for t in np.linspace(a,b,n+1)];k=n+1;f=[]
 for i in range(n):f.extend([[i,k+i,k+i+1,i+1],[2*k+i,2*k+i+1,3*k+i+1,3*k+i],[i,i+1,2*k+i+1,2*k+i],[k+i,3*k+i,3*k+i+1,k+i+1]])
 f.extend([[0,2*k,3*k,k],[n,k+n,3*k+n,2*k+n]]);add(v,f,m)
def box(theta,rad,y,half,m):
 C0=np.array(pos(rad,theta,y));A=np.array([[math.cos(theta),0,math.sin(theta)],[-math.sin(theta),0,math.cos(theta)],[0,1,0]]);v=[(C0+np.sum(A*np.array([i,j,k])[:,None]*np.asarray(half)[:,None],axis=0)).tolist()for i in(-1,1)for j in(-1,1)for k in(-1,1)];f=[[0,2,3,1],[4,5,7,6],[0,1,5,4],[2,6,7,3],[0,4,6,2],[1,3,7,5]];add(v,f,m)
# 24 confirmed modules; 3 subpanes per module are candidate inference.
for i in range(72):
 t=i*2*math.pi/72;a=t+.027/outer;b=t+2*math.pi/72-.027/outer
 sector(inner+.018,outer-.018,a,b,floor-.055,floor,0)
 box(t,(inner+outer)/2,floor-.028,[(outer-inner)/2+.04,(.10 if i%3==0 else .046)/2,.055],2)
 sector(outer-.015,outer+.015,a,b,floor+.085,floor+2.48,1,1)
 box(t,outer,floor+1.25,[.038,.042,1.25],2)
for i in range(144):
 a=i*2*math.pi/144;b=(i+1)*2*math.pi/144
 sector(inner-.055,inner+.018,a,b,floor-.07,floor+.008,2,1);sector(outer-.025,outer+.065,a,b,floor-.075,floor+.08,2,1);sector(outer-.055,outer+.055,a,b,floor+1.055,floor+1.115,3,1);sector(inner-2.1,inner-.055,a,b,floor-.18,floor,4,1);sector(inner-1.8,outer+.10,a,b,floor+2.48,floor+2.65,5,1)
V=np.asarray(V,'f4');F=np.asarray(F,'i4');M=np.asarray(M,'i4')
# Each solid component closed by edge incidence (exact vertex indices).
edges=np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),axis=1);_,cnt=np.unique(edges,axis=0,return_counts=True);assert (cnt==2).all(),np.unique(cnt,return_counts=True);assert np.isfinite(V).all()
nav=[{'thetaRad':float(theta),'minRadiusM':inner+.25,'maxRadiusM':outer-.25,'centerXYZ':pos((inner+outer)/2,theta,floor),'floorY':floor} for theta in np.linspace(0,2*math.pi,361)]
np.savez_compressed(o/'pearl-gallery-1498-mesh.npz',V=V,F=F,M=M)
rep={'existingMeasuredAxisXZ':axis.tolist(),'nominalFloorElevationM':259.,'provisionalWorldFloorYM':float(floor),'inferredVerticalDatumOffsetM':float(C[1]-272.5),'outerRadiusM':outer,'innerRadiusM':inner,'clearGlassWidthM':2.15,'reportedCircumferenceM':150,'publishedStructuralModuleCount':24,'inferredSubpanesPerModule':3,'modeledFloorPaneCount':72,'modeledWallPaneCount':72,'inferredGlassThicknessM':.055,'inferredWallHeightM':2.48,'inferredHandrailHeightM':1.055,'vertexCount':len(V),'quadCount':len(F),'allClosedComponentEdges':True,'navigationCandidateRadialWidthM':1.65,'navigationSamples':len(nav),'navigationCandidate':nav,'connectedAccessVerified':False,'materials':['floor glass','wall glass','painted steel','handrail','inner opaque approach','inferred ceiling'],'referenceURLs':['https://www.meet-in-shanghai.net/en/pudong-new-area/the-oriental-pearl-tv-tower-341119/','https://www.archina.com/index.php?a=show&g=portal&id=2645&m=index','https://m.thepaper.cn/newsDetail_forward_2275979','https://commons.wikimedia.org/wiki/File:Oriental_Pearl_Tower_-_Glass_Floor_View.JPG','https://commons.wikimedia.org/wiki/File:Oriental_Pearl_Tower_Observation_Deck.jpg'],'limits':'Original geometric prototype. Only published envelope/modular count are source facts; exact current pane/guard/ceiling details and access remain unvalidated. No actual physical render or natural walk claim.'}
(o/'pearl-gallery-1498-public.json').write_text(json.dumps(rep,indent=2))
# Diagnostic metric overhead plan (not a physical render).
im=Image.new('RGB',(1000,1000),'#243037');g=ImageDraw.Draw(im);center=np.array([500,500]);sc=17
def xy(rad,t):return tuple(center+sc*np.array([rad*math.cos(t),rad*math.sin(t)]))
for i in range(72):
 a=i*2*math.pi/72;b=(i+1)*2*math.pi/72;g.polygon([xy(inner,a),xy(outer,a),xy(outer,b),xy(inner,b)],fill='#79b3c4',outline='#263b47')
 if i%3==0:g.line([xy(inner,a),xy(outer,a)],fill='#d4e8e8',width=3)
for rad in (inner+.25,outer-.25):
 g.ellipse((500-sc*rad,500-sc*rad,500+sc*rad,500+sc*rad),outline='#f2cf69',width=2)
g.text((14,15),'259 m Pearl Tower glass ring - source-envelope geometry prototype',fill='white');g.text((14,35),'24 modules / 72 inferred panes / 2.15 m glass width / 1.65 m candidate clear path',fill='white');g.text((14,55),'Yellow: clearance candidate; no surveyed access or actual physical render',fill='white');im.save(o/'pearl-gallery-1498-diagram.png')
print({k:v for k,v in rep.items()if k!='navigationCandidate'})
