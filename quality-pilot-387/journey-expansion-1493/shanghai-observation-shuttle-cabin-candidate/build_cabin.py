"""Source-informed standalone visual cabin only. Not a real elevator model/control system."""
import numpy as np,json
from pathlib import Path
P=Path(__file__).resolve().parent
W,D,H=1.90,2.16,2.48 # deliberately inferred clear dimensions
Z_FRONT=-.10; Z_REAR=Z_FRONT-D; DOOR_W=1.10;DOOR_H=2.20
V=[];F=[];M=[];G=[];UV=[];N=[]
def mesh(v,f,m,g,uv=None):
 v=np.array(v,float);f=np.array(f,int);offset=len(V)
 if g not in N:N.append(g)
 V.extend(v.tolist());F.extend((f+offset).tolist());M.extend([m]*len(f));G.extend([N.index(g)]*len(f));UV.extend(np.asarray(uv if uv is not None else np.zeros((len(v),2)),float).tolist())
def quad(v,m,g,uv=None,flip=False):
 f=[[0,1,2],[0,2,3]]
 if flip:f=np.array(f)[:,::-1]
 mesh(v,f,m,g,uv if uv is not None else [[0,0],[1,0],[1,1],[0,1]])
def box(p,d,m,g):
 p=np.array(p);d=np.array(d)*.5
 # each face separate vertices for flat normals and UV per face (metres relative to 1.2m)
 for a,b,c,n in [(0,1,2,-1),(0,1,2,1),(0,2,1,-1),(0,2,1,1),(1,2,0,-1),(1,2,0,1)]:
  vv=[]
  for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]:
   v=np.zeros(3);v[a]=x*d[a];v[b]=y*d[b];v[c]=n*d[c];vv.append(v+p)
  vv=np.array(vv);norm=np.cross(vv[1]-vv[0],vv[2]-vv[0]);flip=np.sign(norm[c])!=n
  quad(vv,m,g,[[0,0],[2*d[a]/1.2,0],[2*d[a]/1.2,2*d[b]/1.2],[0,2*d[b]/1.2]],flip)
def disk(p,r,thick,m,g,axis=1,n=32):
 p=np.array(p);a=(axis+1)%3;b=(axis+2)%3;t=np.arange(n)*2*np.pi/n;vv=[]
 for lev in [-thick/2,thick/2]:
  vv.append(np.array([p+np.eye(3)[axis]*lev+r*(np.eye(3)[a]*np.cos(q)+np.eye(3)[b]*np.sin(q)) for q in t]))
 v=np.vstack(vv+[p[None,:]-np.eye(3)[axis]*thick/2,p[None,:]+np.eye(3)[axis]*thick/2]);f=[]
 for k in range(n):
  j=(k+1)%n;f.extend([[k,j,j+n],[k,j+n,k+n],[2*n,j,k],[2*n+1,k+n,j+n]])
 mesh(v,f,m,g)
def wall_plane(side,z0,z1,y0,y1,mat,group):
 if side=='rear':
  p=[[-W/2,y0,Z_REAR],[W/2,y0,Z_REAR],[W/2,y1,Z_REAR],[-W/2,y1,Z_REAR]] # rear face toward +z
  quad(p,mat,group,[[0,0],[W/1.2,0],[W/1.2,(y1-y0)/2.4],[0,(y1-y0)/2.4]])
 else:
  x=-W/2 if side=='left' else W/2;p=[[x,y0,z1],[x,y0,z0],[x,y1,z0],[x,y1,z1]]
  quad(p,mat,group,[[0,0],[(z1-z0)/1.2,0],[(z1-z0)/1.2,(y1-y0)/2.4],[0,(y1-y0)/2.4]],side=='right')
# shell support: front aperture follows old B2 local module opening
box([0,-.064,(Z_FRONT+Z_REAR)/2],[W+.10,.128,D+.07],0,'cabin-floor')
box([0,H+.045,(Z_REAR+Z_FRONT)/2],[W+.10,.09,D+.07],1,'ceiling-shell')
for x in [-W/2-.035,W/2+.035]:
 box([x,H/2,(Z_FRONT+Z_REAR)/2],[.07,H,D+.07],2,'outer-wall-backing')
box([0,H/2,Z_REAR-.035],[W+.15,H,.07],2,'outer-wall-backing')
# Panels: inferred dark glossy upper and restrained brushed/carved lower walls, photo shows dark reflectors;
# actual Gage nickel finish used as accent rather than assert all panels are exact.
for side in ['left','right','rear']:
 if side=='rear': spans=[(-W/2,0),(0,W/2)]
 else: spans=[(Z_REAR,Z_REAR+D*.5),(Z_REAR+D*.5,Z_FRONT)]
 if side=='rear':
  for a,b in spans:
   for y0,y1,mat in [(0,.12,2),(.12,1.10,3),(1.106,2.44,4)]:
    pp=[[a+.002,y0,Z_REAR+.002],[b-.002,y0,Z_REAR+.002],[b-.002,y1,Z_REAR+.002],[a+.002,y1,Z_REAR+.002]]
    quad(pp,mat,'interior-panel',[[a/1.2,y0/2.4],[b/1.2,y0/2.4],[b/1.2,y1/2.4],[a/1.2,y1/2.4]])
 else:
  for a,b in spans:
   for y0,y1,mat in [(0,.12,2),(.12,1.10,3),(1.106,2.44,4)]:wall_plane(side,a+.002,b-.002,y0,y1,mat,'interior-panel')
# rear/side narrow continuous graphite handrail (photo B2 opening shows horizontal band; exact section inferred)
for x in [-.91,.91]:
 box([x,1.06,(Z_FRONT+Z_REAR)/2],[.045,.035,D-.35],5,'handrail')
 for z in [Z_FRONT-.30,Z_REAR+.30]:box([x*.985,1.06,z],[.064,.03,.035],5,'handrail')
box([0,1.06,Z_REAR+.045],[W-.28,.034,.045],5,'handrail')
# Photo shows a cool luminous horizontal edge near the rear floor, approximate concealed strip.
box([0,.082,Z_REAR+.014],[W-.12,.015,.018],13,'cool-lower-strip')
# Front cabin frame: pocket panels and top head, no moving parts besides two illustrative leaf panels.
for s in [-1,1]:
 x=s*(DOOR_W/2+(W-DOOR_W)/4)
 box([x,1.10,Z_FRONT-.02],[(W-DOOR_W)/2,2.20,.062],4,'front-wall')
 box([s*(DOOR_W/2+.019),1.1,Z_FRONT+.052],[.038,2.20,.11],6,'jamb')
 box([s*(DOOR_W/2+.019),1.1,Z_FRONT-.083],[.038,2.20,.035],6,'inner-jamb')
box([0,(DOOR_H+H)/2,Z_FRONT-.02],[W,H-DOOR_H,.062],4,'front-wall')
box([0,DOOR_H+.021,Z_FRONT+.052],[DOOR_W+.08,.042,.11],6,'jamb')
# Flush threshold plate old hall y=0, z>=0. No open shaft in candidate, passage is entirely covered.
box([0,-.013,-.044],[DOOR_W-.003,.026,.112],6,'threshold')
for z in [-.086,-.06,-.035,-.010]:
 box([0,.001,z],[DOOR_W-.03,.002,.003],2,'threshold-grooves')
# visual door pair in two layers (cabin door and landing); local motion offset per animation.
for layer,z,group,mat in [('landing',-.064,'landing-door',6),('cabin',-.167,'cabin-door',4)]:
 for s in [-1,1]:
  # closed centers. Open -> center +/-0.825, concealed behind portal/return; each leaf planar.
  box([s*DOOR_W/4,DOOR_H/2,z],[DOOR_W/2,DOOR_H,.025 if layer=='landing' else .032],mat,group+('-L' if s<0 else '-R'))
# Ceiling display observed as two main luminous rectangular segments plus dark structural surround.
# stylized dynamic upward view, not recreated supplier content.
displayZ=(Z_FRONT+Z_REAR)/2
for z in [displayZ-.39,displayZ+.39]:
 box([0,H-.035,z],[1.30,.045,.74],7,'ceiling-display')
 quad([[-.63,H-.059,z-.355],[.63,H-.059,z-.355],[.63,H-.059,z+.355],[-.63,H-.059,z+.355]],8,'ceiling-display-face') # normal down
for x in [-.79,.79]:
 for z in np.linspace(Z_REAR+.27,Z_FRONT-.27,5):
  disk([x,H-.023,z],.035,.018,6,'spotlight-rim')
  disk([x,H-.034,z],.024,.009,9,'warm-spotlight')
# Display and small factual plate: photo shows a wall speed/floor display and 1600kg/21 persons.
# This is illustrative UI, no actual elevator controls depicted.
for side in [-1,1]:
 x=side*(W/2-.018);z=Z_FRONT-.31;yc=1.84
 box([x,yc,z],[.026,.43,.58],2,'monitor-frame')
 xp=x-side*.015
 pp=[[xp,yc-.192,z+.266],[xp,yc-.192,z-.266],[xp,yc+.192,z-.266],[xp,yc+.192,z+.266]]
 quad(pp,10,'monitor-face',uv=[[1,0],[0,0],[0,1],[1,1]] if side==1 else None,flip=side==1)
 # capacity plate on right, blank left for visual parity? only one evidenced actual capacity sign.
 if side==1:
  yy=1.45;quad([[xp,yy-.069,z+.15],[xp,yy-.069,z-.15],[xp,yy+.069,z-.15],[xp,yy+.069,z+.15]],11,'capacity-label',uv=[[1,0],[0,0],[0,1],[1,1]],flip=True)
  disk([xp-.012,1.23,z],.027,.009,12,'illustrative-bell-symbol',axis=0)
# save
vv=np.array(V);ff=np.array(F);mm=np.array(M);gg=np.array(G);uv=np.array(UV)
areas=np.linalg.norm(np.cross(vv[ff[:,1]]-vv[ff[:,0]],vv[ff[:,2]]-vv[ff[:,0]]),axis=1)*.5
assert np.min(areas)>1e-10
np.savez_compressed(P/'shuttle-cabin-mesh.npz',vertices=vv,triangles=ff,material_ids=mm,group_ids=gg,group_names=N,vertex_uv=uv)
spec={'status':'source-informed visual model, not registered to a certified plan, not an actual elevator control model',
'axes':'local metres x screen-east / y up / z toward landing; Blender [x,-z,y]',
'clearWidthM':W,'clearDepthM':D,'clearHeightM':H,'doorClearWidthM':DOOR_W,'doorClearHeightM':DOOR_H,'frontPlaneZ':Z_FRONT,'rearPlaneZ':Z_REAR,'floorY':0,'sourceCapacityPlate':{'kg':1600,'persons':21},
'dimensionsStatus':'Estimated from photographic proportions/capacity; exact dimensions unpublished, not certified.',
'groupFaces':{g:int(np.sum(gg==i)) for i,g in enumerate(N)},
'triangles':len(ff),'vertices':len(vv),'minTriangleAreaM2':float(areas.min()),
'portalInterfaces':{'B2':{'file':'../shanghai-118f-fixture-materials-candidate/b2-local-module.npz','removeGroups':['bounded-cabin','cabin-ceiling-display'],'retainSideDoors':True,'centerDoorAlreadyOpen':True},'119F':{'file':'../shanghai-118f-fixture-materials-candidate/119f-local-module.npz','removeCenterDoorFaces':'group=doors and abs(all vertex x)<.57','retainSideDoors':True,'status':'Historical 119F supplier hall, local unregistered. Do not label as actual 118F.'}},
'lightPositionsLocalM':[[x,H-.05,float(z)] for x in [-.79,.79] for z in np.linspace(Z_REAR+.27,Z_FRONT-.27,5)]}
(P/'cabin-geometry-public.json').write_text(json.dumps(spec,indent=2))
print(spec['triangles'],spec['vertices'])
