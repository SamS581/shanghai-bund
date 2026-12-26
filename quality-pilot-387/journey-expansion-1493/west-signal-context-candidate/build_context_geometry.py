"""Source-informed independent candidates (no scene edits).
All geometric elements beyond measured landmarks, OSM footprint and wall planes are bounded approximations.
Dusk atlas is source appearance; day/night must use explicit separate lighting/color grade.
"""
import json,math,numpy as np
from pathlib import Path
from PIL import Image
O=Path(__file__).resolve().parent
V=[];T=[];U=[];M=[];materials=[]
def addmat(name,rgb,roughness=.78,image=None,**kw):
 d={'name':name,'rgb':rgb,'roughness':roughness}
 if image:d['observedAtlas']=image
 d.update(kw);materials.append(d);return len(materials)-1
stone=addmat('Kaishi inferred warm pale stone',(.53,.43,.35),.83)
stone2=addmat('Kaishi inferred carved trim',(.62,.52,.43),.78)
trim=addmat('Kaishi stone recessed trim',(.32,.27,.24),.85)
roof=addmat('Kaishi inferred roof',(.27,.25,.22),.78)
gold=addmat('Kaishi observed gold-dome appearance; metal nature inferred',(.57,.40,.16),.48)
glass=addmat('unobserved window fallback',(.038,.049,.056),.34)
windowwood=addmat('inferred dark sash',(.19,.16,.12),.64)
bStone=addmat('Bright facade neutral warm gray stone',(.54,.50,.44),.79)
bTrim=addmat('Bright stone trim',(.43,.40,.35),.77)
bGlass=addmat('Bright dark cool blue-gray glazing; approximate',(.14,.20,.245),.34)
bRib=addmat('Bright crown silver-gray rib',(.33,.38,.39),.62)
bDark=addmat('Bright crown dark trim',(.07,.085,.09),.65)
def tri(a,b,c,m,uv=None):
 a,b,c=np.asarray(a),np.asarray(b),np.asarray(c)
 if np.linalg.norm(np.cross(b-a,c-a))<1e-8:return
 i=len(V);V.extend([a.tolist(),b.tolist(),c.tolist()]);T.append([i,i+1,i+2]);M.append(m);U.append(uv or [[0.,0.],[0.,0.],[0.,0.]])
def quad(a,b,c,d,m,uv=None):
 uv=uv or [[0.,0.],[1.,0.],[1.,1.],[0.,1.]]
 tri(a,b,c,m,[uv[0],uv[1],uv[2]]);tri(a,c,d,m,[uv[0],uv[2],uv[3]])
def xyz(xz,y):return np.array([xz[0],y,xz[1]])
def unit(p):return p/np.linalg.norm(p)
def poly_area(p):return .5*np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
def ears(p):
 # clockwise or counterclockwise simple polygon ear clipping
 p=np.array(p);sg=1 if poly_area(p)>0 else -1;ids=list(range(len(p)));out=[]
 def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
 def inside(x,a,b,c):return all(sg*cross(q,w,x)>=-1e-8 for q,w in [(a,b),(b,c),(c,a)])
 while len(ids)>3:
  found=False
  for j in range(len(ids)):
   aa,bb,cc=ids[j-1],ids[j],ids[(j+1)%len(ids)]
   if sg*cross(p[aa],p[bb],p[cc])<=1e-8:continue
   if any(inside(p[k],p[aa],p[bb],p[cc])for k in ids if k not in (aa,bb,cc)):continue
   out.append((aa,bb,cc));ids.pop(j);found=True;break
  if not found:raise ValueError('untriangulable polygon')
 out.append(tuple(ids));return out
def flat(p,y,m,reverse=False):
 for a,b,c in ears(p):
  if reverse: b,c=c,b
  tri(xyz(p[a],y),xyz(p[b],y),xyz(p[c],y),m)
def prism(p,y0,y1,side,cap=None,bottom=True):
 p=np.array(p)
 for a,b in zip(p,np.roll(p,-1,axis=0)):quad(xyz(a,y0),xyz(b,y0),xyz(b,y1),xyz(a,y1),side)
 if bottom:flat(p,y0,side,True)
 flat(p,y1,cap if cap is not None else side)
def ring_prism(p,q,y0,y1,m,cap=True):
 for i in range(len(p)):
  k=(i+1)%len(p);quad(xyz(p[i],y0),xyz(p[k],y0),xyz(q[k],y1),xyz(q[i],y1),m)
 flat(p,y0,m,True)
 if cap:flat(q,y1,m)
def rect(origin,d,n,u0,u1,v0,v1):
 return np.array([origin+d*u0+n*v0,origin+d*u1+n*v0,origin+d*u1+n*v1,origin+d*u0+n*v1])
def ledge(a,b,y,thick,extension,mat=stone2):
 d=unit(b-a);n=np.array([-d[1],d[0]])
 p=rect(a,d,n,-.07,np.linalg.norm(b-a)+.07,-.08,extension);prism(p,y-thick/2,y+thick/2,mat)
def circle(center,r0,r1,y0,y1,m,n=20):
 t=np.linspace(0,2*np.pi,n,endpoint=False);u=np.c_[np.cos(t),np.sin(t)]
 ring_prism(center+r0*u,center+r1*u,y0,y1,m)
def dome(center,baseY,radius,height,m):
 n=24;nY=8;t=np.linspace(0,2*np.pi,n,endpoint=False);u=np.c_[np.cos(t),np.sin(t)]
 for j in range(nY):
  th0=(j/nY)*np.pi/2;th1=((j+1)/nY)*np.pi/2
  r0=radius*np.cos(th0);r1=radius*np.cos(th1);a=baseY+height*np.sin(th0);b=baseY+height*np.sin(th1)
  if j==nY-1:
   tip=xyz(center,b)
   for k in range(n):tri(xyz(center+r0*u[k],a),xyz(center+r0*u[(k+1)%n],a),tip,m)
  else:
   for k in range(n):kk=(k+1)%n;quad(xyz(center+r0*u[k],a),xyz(center+r0*u[kk],a),xyz(center+r1*u[kk],b),xyz(center+r1*u[k],b),m)
 flat(center+radius*u,baseY,m,True)
def block_panel(a,d,n,u0,u1,y0,y1,num):
 p=rect(a,d,n,u0,u1,.008,.045);prism(p,y0,y1,num)
def fallback_window(a,b,s,cy,width,height,arch,observed,yy0,yy1):
 L=np.linalg.norm(b-a);d=unit(b-a);n=np.array([-d[1],d[0]])
 if observed is not None:
  h,w=observed.shape
  i0=max(0,int((s-width/2)/L*w));i1=min(w,int(np.ceil((s+width/2)/L*w)))
  j0=max(0,int((yy1-(cy+height/2))/(yy1-yy0)*h));j1=min(h,int(np.ceil((yy1-(cy-height/2))/(yy1-yy0)*h)))
  if i0>=i1 or j0>=j1:return False
  if np.mean(observed[j0:j1,i0:i1])>.08:return False
 y0=cy-height/2;y1=cy+height/2;u0=s-width/2;u1=s+width/2
 # Keep fallback geometry entirely separate from observed alpha areas.
 block_panel(a,d,n,u0-.11,u1+.11,y0-.12,y1+.12,trim)
 if arch:
  ar=width/2;center=cy+height/2-ar;p=[(u0,y0),(u1,y0),(u1,center)]
  for t in np.linspace(0,np.pi,13)[1:]:p.append((s+ar*np.cos(t),center+ar*np.sin(t)))
  z=np.array([xyz(a+d*u+n*.053,y)for u,y in p])
  for i in range(1,len(z)-1):tri(z[0],z[i],z[i+1],glass)
 else:block_panel(a,d,n,u0,u1,y0,y1,glass)
 # 2 slim mullions & projecting sill within authored frame
 block_panel(a,d,n,s-.045,s+.045,y0,y1-.16,windowwood)
 block_panel(a,d,n,u0,u1,cy-.04,cy+.04,windowwood)
 ledge(a+d*(u0-.14),a+d*(u1+.14),y0-.13,.12,.13,stone2)
 return True

def wallmat(name,k,fallback):
 g=json.load(open(O/f'{name}-gated-public.json'))
 row=next((x for x in g['faces'] if x['edge']==k),None)
 if row and row['keptTexels']>0:
  return addmat(f'{name} wall{k} source-supported dusk',materials[fallback]['rgb'],.8,image=row['atlas'],atlasAlphaMeaning='Static supported appearance; alpha zero uses opaque fallback',fallbackMaterialIndex=fallback)
 return fallback
def oriented_ledge(a,b,y,thickness,outward,mat):
 d=unit(b-a);n=np.array([d[1],-d[0]])
 p=rect(a,d,n,-.04,np.linalg.norm(b-a)+.04,-.08,outward)
 prism(p,y-thickness/2,y+thickness/2,mat)
def add_window(a,b,s,y0,y1,w,ma):
 d=unit(b-a);n=np.array([d[1],-d[0]])
 p=rect(a,d,n,s-w/2-.08,s+w/2+.08,.005,.045);prism(p,y0-.05,y1+.05,ma)
 p=rect(a,d,n,s-w/2,s+w/2,.045,.075);prism(p,y0,y1,glass)
 p=rect(a,d,n,s-.035,s+.035,.075,.095);prism(p,y0,y1,windowwood)
def save(name,metadata):
 vv=np.asarray(V,'f4');tt=np.asarray(T,'i4');mm=np.asarray(M,'i2');uu=np.asarray(U,'f4')
 ar=np.linalg.norm(np.cross(vv[tt[:,1]]-vv[tt[:,0]],vv[tt[:,2]]-vv[tt[:,0]]),axis=1)/2
 assert np.isfinite(vv).all() and (ar>1e-8).all() and len(tt)==len(mm)==len(uu)
 np.savez_compressed(O/f'{name}-geometry-v1-private.npz',V=vv,F=tt,M=mm,UV=uu)
 metadata.update(dict(vertexCount=len(vv),triangleCount=len(tt),minTriangleAreaM2=float(ar.min()),materials=materials,format='V world local (X,Y,Z), Blender axes (X,-Z,Y); F triangle indices, M material index, UV per corner; v increasing up. Alpha=0 on atlas means opaque fallback material. Hide only matching mapped generic way proxy.',buildVersion=1))
 (O/f'{name}-geometry-v1-public.json').write_text(json.dumps(metadata,indent=2));print(name,len(vv),len(tt))
 V.clear();T.clear();M.clear();U.clear()
# Kaishi actual map footprint. Image-based shift hit scan boundary and was rejected.
d=json.load(open(O/'kaishi-bake-public.json'));p=np.array(d['candidateFootprintXZ']);g=d['gradeYInferred'];Y=16.
lm=json.load(open(O/'landmarks-private.json'))['fits'];center=np.array(lm['dome_cap_apex']['xyz'])[[0,2]]
# Dome cap width from source crops and triangulated center. Eave endpoints are different silhouette tangencies not physical fixed points.
radius=3.15;capY=19.26;apex=float(lm['dome_cap_apex']['xyz'][1])
for k,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
 quad(xyz(a,g),xyz(b,g),xyz(b,Y),xyz(a,Y),wallmat('kaishi',k,stone))
 for yy,h,w in [(Y-.06,.32,.34),(Y-.47,.16,.18),(11.5,.18,.16),(6.5,.17,.12),(1.1,.20,.15)]:
  oriented_ledge(a,b,yy,h,w,stone2)
flat(p,g,stone,True);flat(p,Y,roof)
# Shallow set-back main roof, beneath the source-observed corner cupola.
pp=p.mean(0)+.90*(p-p.mean(0));ring_prism(p,pp,Y,16.5,roof)
# Rim and cylindrical drum extending to measured eave. Pillars/windows match visible source type, spacing approximate.
circle(center,radius+.15,radius+.02,Y-.25,Y+.22,stone2,32)
circle(center,radius-.20,radius-.28,Y+.22,capY-.36,stone,32)
for t in np.linspace(0,2*np.pi,10,endpoint=False):
 n=np.array([np.cos(t),np.sin(t)]);dr=np.array([-n[1],n[0]])
 panel=rect(center,dr,n,-.37,.37,radius-.27,radius-.20);prism(panel,Y+.65,capY-.62,glass)
 circle(center+(radius-.20)*np.array([np.cos(t+.16),np.sin(t+.16)]),.11,.11,Y+.40,capY-.37,stone2,10)
circle(center,radius+.25,radius+.20,capY-.38,capY-.08,stone2,32)
circle(center,radius+.05,radius,capY-.08,capY+.06,gold,32)
dome(center,capY,radius,apex-capY,gold)
circle(center,.17,.12,apex,apex+.32,trim,12);circle(center,.12,.04,apex+.32,apex+.66,gold,12)
# Visible window rhythm, only missing atlas coverage. Ground facade is obscured and no storefront claimed.
for k,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
 if k not in [0,1,2]:continue
 L=np.linalg.norm(b-a);row=next((x for x in json.load(open(O/'kaishi-gated-public.json'))['faces']if x['edge']==k and x['keptTexels']>0),None)
 alpha=np.array(Image.open(O/row['atlas']))[...,3]>0 if row else None
 for cy,h in [(13.2,2.1),(9.5,2.0),(4.9,2.0),(0.0,2.25)]:
  for u in np.linspace(.11,.87,6):
   if alpha is not None:
    hh,ww=alpha.shape;yy=int((Y-cy)/(Y-g)*hh);xx=int(u*ww)
    if alpha[max(0,yy-12):yy+12,max(0,xx-9):xx+9].mean()>.04:continue
   add_window(a,b,u*L,cy-h/2,cy+h/2,min(1.22,L/10),trim)
meta={'way':'439877626','name':'Kaishi Building (凯石大厦), candidate','mapFootprintXZ':p.tolist(),'wallCorniceTopY':Y,'domeCenterXZMeasured':center.tolist(),'domeEaveYMeasuredApprox':capY,'domeCapApexYMeasured':apex,'domeRadiusMInferred':radius,'roofGeometryInferred':True,'references':[{'url':'https://www.rilang.com.cn/news/95.html','evidence':'Kaishi Building Yan’an East Road No.1 historical building and 2020 window renovation. Reference only, no vendor images reused.'},{'url':'https://www.quanhuaoffice.com/newhouse/2836.html','evidence':'Broker describes 5 floors. Contradicts generic OSM 10-storey proxy; 2026 images show about 5 floors and corner cupola.'}],'limits':'Direct reconstruction of visible 2026 corner dome and source-gated frontal planar texture; dome shell radius/profile, roof, lower walls, window elevations and unseen rear are estimated. Source dusk appearance not physical surface albedo and no day/night appearance validation.'}
save('kaishi',meta)
# Bright Financial / Guangming tower: actual mapped podium shell and measured core.
d=json.load(open(O/'bright-bake-public.json'));p=np.array(d['towerFootprintXZCandidate']);pod=np.array(d['originalMappedFootprintXZ']);g=d['gradeYInferred'];base=25.;Y=100.4
lm=json.load(open(O/'bright-landmarks-private.json'))['fits'];c=np.array(lm['crown_peak']['xyz'])[[0,2]]
# Mapped base only, detailed podium facade unknown; 25m podium height estimated from source overlap.
prism(pod,g,base,bStone)
for a,b in zip(pod,np.roll(pod,-1,axis=0)):
 for yy in [g+5,base-.4]:oriented_ledge(a,b,yy,.35,.25,bTrim)
# Body and step: wall k1 lower than main front; fill remaining narrow strip in gray stone.
for k,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
 y=95.4 if k==1 else Y
 quad(xyz(a,base),xyz(b,base),xyz(b,y),xyz(a,y),wallmat('bright',k,bStone))
 if y<Y:quad(xyz(a,y),xyz(b,y),xyz(b,Y),xyz(a,Y),bGlass)
 oriented_ledge(a,b,Y,.35,.22,bTrim)
flat(p,base,bStone,True);flat(p,Y,bTrim)
# Unobserved window grid, avoid overwriting source-gated atlas and neighboring blank surfaces.
for k,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
 L=np.linalg.norm(b-a);row=next((x for x in json.load(open(O/'bright-gated-public.json'))['faces']if x['edge']==k and x['keptTexels']>0),None)
 alpha=np.array(Image.open(O/row['atlas']))[...,3]>0 if row else None
 y1=95.4 if k==1 else Y
 cols=max(2,round(L/2.6))
 for cy in np.arange(base+2.1,y1-1.5,3.25):
  for u in (np.arange(cols)+.65)/(cols+.3):
   if alpha is not None:
    hh,ww=alpha.shape;yy=int((y1-cy)/(y1-base)*hh);xx=int(u*ww)
    if alpha[max(0,yy-5):yy+5,max(0,xx-3):xx+3].mean()>.06:continue
   add_window(a,b,u*L,cy-.73,cy+.73,min(1.35,L/cols*.6),bTrim)
# Glazed stepped upper block behind the signage. Plan orientation follows measured front wall.
d0=unit(p[1]-p[0]);n0=np.array([-d0[1],d0[0]])
# source crown has dark glass bays and vertically stepped fan edges; back geometry unknown.
def orient_rect(center,w,l):
 return rect(center,d0,n0,-w/2,w/2,-l/2,l/2)
top=orient_rect(c,25.,25.)
prism(top,Y,119.,bGlass)
for a,b in zip(top,np.roll(top,-1,axis=0)):
 for u in np.linspace(0.03,.97,8):
  x=a+(b-a)*u;n=unit(x-c)
  circle(x+n*.03,.095,.095,Y,119.,bRib,10)
 oriented_ledge(a,b,119.,.5,.31,bDark)
# Five curved tiered crown bands rising to measured peak. Shape inferred from actual source silhouettes.
# Each octo-rectangular level scales down; scalloped front ridges and perimeter dark bands.
for j,(r0,r1,y0,y1) in enumerate([(1.00,.76,119.,126.),(.78,.57,126.,132.),(.59,.38,132.,138.),(.40,.23,138.,143.),(.25,.065,143.,148.08)]):
 p0=orient_rect(c,25*r0,25*r0);p1=orient_rect(c,25*r1,25*r1)
 # Rounded corner chamfers approximate source tiered multi-lobed glass form.
 def chamfer(p):
  return np.array([q for i,pt in enumerate(p)for q in [pt+.21*(p[i-1]-pt),pt+.21*(p[(i+1)%len(p)]-pt)]])
 p0=chamfer(p0);p1=chamfer(p1);ring_prism(p0,p1,y0,y1,bGlass)
 for a,b in zip(p0,np.roll(p0,-1,axis=0)):oriented_ledge(a,b,y0+.22,.42,.20,bDark)
 for a,b in zip(p0,p1):
  # Ball-jointed rib approximated via slender sloping prism.
  dd=b-a
  for s in np.linspace(0.,1.,9):
   q=a+dd*s;circle(q,.11,.095,y0+s*(y1-y0),y0+s*(y1-y0)+.22,bRib,8)
apex=np.array(lm['crown_peak']['xyz']);tip=np.array(lm['antenna_tip']['xyz'])
circle(c,.65,.40,148.08,150.,bRib,16)
circle(c,.17,.07,150.,float(tip[1]),bRib,12)
meta={'way':'1156865543','name':'Bright Financial Mansion / 光明金融大厦 candidate','podiumFootprintXZMap':pod.tolist(),'towerFrontCornersTrainingMeasured':[lm[k]['xyz']for k in ['main_east_corner_at_top','main_right_corner_at_top','main_left_stepped_corner']],'towerRearDepthMInferred':27.,'towerBaseYInferred':base,'mainBodyCorniceYApproxTraining':Y,'antennaPeakXYZTraining':tip.tolist(),'crownPeakXYZTraining':apex.tolist(),'crownTierWidthsAndGlassInferred':True,'references':[{'url':'https://ditu.amap.com/place/B001550C20','evidence':'Building identity at Jinling East Road 2.'},{'url':'https://www.blissoffice.com.cn/index/Lists/show_ctbg/catid/1/id/1163.html','evidence':'Broker describes 32 above-ground stories. Not used as measured tower height.'}],'limits':'Height and front wall corners triangulated in 2026 training images; podium, tower rear and crown tier geometry inferred. Visible façade texture is source-gated dusk only; no optical material/day/night claim. No signage reconstruction claim; crown shape drawn from observed silhouette.'}
save('bright',meta)
