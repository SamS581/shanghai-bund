"""Physical source-supported candidate; separate from shared Blender base.
Only wall planes have observed alpha textures; roof, ledges, lower-window
fills, columns and other details are explicitly authored approximations."""
import json,math,numpy as np
from pathlib import Path
from PIL import Image
O=Path(__file__).resolve().parent
r=json.load(open(O/'facades-public.json'));arc=json.load(open(O/'archival-visual-candidate-public.json'));arch={(a['way'],a['edge']):a for a in arc['sources']};mf=json.load(open(O/'manual-tracks-private.json'))['fits'];V=[];T=[];U=[];M=[];materials=[]
def addmat(name,rgb,roughtex=.76,image=None,**kw):
 d={'name':name,'rgb':rgb,'roughness':roughtex}
 if image:d['observedAtlas']=image
 d.update(kw);materials.append(d);return len(materials)-1
stone=addmat('inferred limestone/stone façade',(.56,.52,.45),.82)
stone2=addmat('lighter pale carved limestone',(.63,.60,.54),.80)
trim=addmat('shadowed carved stone trim',(.38,.35,.31),.83)
roofAsia=addmat('inferred Asia roof warm gray',(.25,.24,.23),.79)
roofClub=addmat('inferred Club slate roof',(.10,.115,.12),.76)
glass=addmat('unobserved dark window fallback',(.032,.04,.044),.31)
windowwood=addmat('inferred window sash',(.17,.15,.13),.62)
# wall specific materials: alpha determines observed/inferred region, not physical transparency.
wm={}
for f in r['faces']:
 if f.get('atlas') and f.get('supportedTexels',0)>0:
  wm[(f['way'],f['edge'])]=addmat(f"{f['way']} wall{f['edge']} observed dusk atlas",(.56,.52,.45),.82,
                                 image=f['atlas'],atlasAlphaMeaning='Static support, alpha0 physical fallback not transparent',fallbackMaterialIndex=stone)
 else:wm[(f['way'],f['edge'])]=stone
 if (f['way'],f['edge']) in arch:
  a=arch[(f['way'],f['edge'])]
  idx=wm[(f['way'],f['edge'])]
  # Use separate sharp archive for visual quality; original measured atlas remains as optional evidence.
  materials[idx].update(archivalVisualDayAtlas=a['visualDayAtlas'],archivalVisualDuskToneAtlas=a['visualDuskToneAtlas'],archiveLicense=a['license'],archiveAuthor=a['author'],archiveSourceURL=a['url'],archiveProvenance=a['visualProvenance'],archiveStatus='Single-photo planar rectification and explicit symmetry fill; dusk tone fitted not albedo.')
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
def pediment(a,b,y0,height,depth,source):
 d=unit(b-a);n=np.array([-d[1],d[0]]);L=np.linalg.norm(b-a);u0,u1=source['uFrontNormalized']
 # Build actual solid projected profile, not texture billboard; texture mapped to the front only.
 uv=np.array(source['profileUV']);uv=uv[::-1] if poly_area(uv)<0 else uv;xz=a+d[None,:]*(L*(u0+(u1-u0)*uv[:,0]))[:,None]+n*.12
 P=np.array([xyz(x,y0+height*v)for x,v in zip(xz,uv[:,1])]);Q=P-np.array([n[0],0,n[1]])*depth
 qmat=addmat('archival front roof-pediment',(.59,.55,.49),.82,archivalVisualDayAtlas=source['dayAtlas'],archivalVisualDuskToneAtlas=source['duskToneAtlas'],archiveStatus='Single source texture on closed authored profile')
 for i,j,k in ears(uv):
  tri(P[i],P[j],P[k],qmat,[uv[i].tolist(),uv[j].tolist(),uv[k].tolist()])
  tri(Q[k],Q[j],Q[i],stone2)
 for i in range(len(P)):
  j=(i+1)%len(P);quad(P[i],Q[i],Q[j],P[j],stone2)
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
windows=0;bodymeta=[];grade=float(r['gradeYInferred'])
for b in r['buildings']:
 bid=b['way'];pp=np.array(b['candidateFootprintXZ']);Y=b['corniceTopY'];asia=bid=='178410323';center=pp.mean(0)
 # Flat wall planes are the exact atlas receivers. UV=(u distance, v up).
 for k,(a,z) in enumerate(zip(pp,np.roll(pp,-1,axis=0))):
  f=next(f for f in r['faces']if f['way']==bid and f['edge']==k);mat=wm[(bid,k)]
  quad(xyz(a,grade),xyz(z,grade),xyz(z,Y),xyz(a,Y),mat)
 flat(pp,grade,stone,True);flat(pp,Y,roofAsia if asia else roofClub)
 # narrow ledges only at measured/estimated feature tiers; physically authored, source colors separately.
 for a,z in zip(pp,np.roll(pp,-1,axis=0)):
  ledge(a,z,Y-.05,.38,.31)
  ledge(a,z,Y-.47,.17,.18)
  for yy in ([15.1,5.9] if asia else [8.5,1.9]):ledge(a,z,yy,.16,.10)
 # At unobscured/potentially seen walls only infer window fills where unsupported.
 for k,(a,z) in enumerate(zip(pp,np.roll(pp,-1,axis=0))):
  if (asia and k not in [1,2])or (not asia and k not in [4]):continue
  f=next(f for f in r['faces']if f['way']==bid and f['edge']==k)
  alpha=np.asarray(Image.open(O/f['atlas']))[...,3]>0 if f.get('atlas') else None
  if (bid,k) in arch:alpha=np.asarray(Image.open(O/arch[(bid,k)]['visualDayAtlas']))[...,3]>0
  L=np.linalg.norm(z-a);us=[.12,.23,.37,.5,.63,.77,.88]if asia else [.08,.19,.29,.40,.5,.6,.71,.81,.92]
  rows=[(-2.,2.6),(2.6,2.2),(6.6,2.8),(10.8,2.9),(13.0,2.7),(18.0,2.9),(21.2,2.5)]if asia else [(-2.3,2.9),(2.0,2.5),(6.0,2.6),(10.0,2.9),(14.,2.7)]
  for j,(cy,h)in enumerate(rows):
   if cy+h/2>Y-.7:continue
   for iu,u in enumerate(us):
    w=min(2.7,L/(len(us)+3)*.8 if asia else L/(len(us)+4)*.72)
    if fallback_window(a,z,u*L,cy,w,h,j==0 or (asia and j==4 and iu in [2,3,4]),alpha,grade,Y):windows+=1
 # roof body: source silhouette only on Asia pavilion; other roof volume widths/crest approximated.
 if asia:
  roofTop=24.92;pp1=center+(.94)*(pp-center);ring_prism(pp,pp1,Y,roofTop,roofAsia)
  d=unit(pp[3]-pp[2]);n=np.array([-d[1],d[0]]);L=np.linalg.norm(pp[3]-pp[2]);a=pp[2]
  pY=float(mf['asia_south_pavilion_upper']['xyz'][1])
  for pe in arch[(bid,2)]['pedimentCandidates']:
   pediment(pp[2],pp[3],Y,pY-Y,2.7,pe)
   a0,a1=pe['uFrontNormalized'];p=rect(a,d,n,L*a0+.35,L*a1-.35,-7.,-2.75);p0=p.mean(0)
   p1=p0+.76*(p-p0);ring_prism(p,p1,Y+.15,pY-.7,roofAsia)
  bodymeta.append({'way':bid,'roofTopYInferred':roofTop,'pavilionCrestYFromTraining':pY,'pavilionWidthsAndInsetsInferred':True})
 else:
  roofTop=20.2;pp1=center+.78*(pp-center);ring_prism(pp,pp1,Y,roofTop,roofClub)
  d=unit(pp[5]-pp[4]);n=np.array([-d[1],d[0]]);L=np.linalg.norm(pp[5]-pp[4]);a=pp[4]
  for pe in arch[(bid,4)]['pedimentCandidates']:pediment(pp[4],pp[5],Y,1.75,1.65,pe)
  measured=np.array(mf['club_south_tower_dome']['xyz']);south=measured[[0,2]];north=a+d*(L-3.)-n*.25
  for cc in [south,north]:
   r0=1.95;circle(cc,2.15,2.08,Y-.20,Y+.65,stone2,16);circle(cc,1.92,1.87,Y+.65,22.1,stone2,12)
   # eight visible dark arched slits and narrow pilasters inferred from observed cupola form.
   for t in np.linspace(0,2*np.pi,8,endpoint=False):
    n0=np.array([np.cos(t),np.sin(t)]);d0=np.array([-n0[1],n0[0]])
    p=rect(cc,d0,n0,-.28,.28,1.86,1.98);prism(p,19.7,21.7,glass)
    circle(cc+1.91*np.array([np.cos(t+.16),np.sin(t+.16)]),.115,.108,19.35,22.1,stone2,12)
   circle(cc,2.03,2.02,22.1,22.35,stone2,24);dome(cc,22.35,1.85,measured[1]-22.35,stone2)
   circle(cc,.16,.11,measured[1],measured[1]+.45,trim,12)
  bodymeta.append({'way':bid,'roofTopYInferred':roofTop,'southCupolaPeakXYZTrainingFit':measured.tolist(),'northCupolaCenterXZInferred':north.tolist(),'cupolaRadiusInferred':1.95,'wallCorniceYInferred':Y})
# Every primitive closed except intentionally shallow window inserts; exact map shell roofs closed.
# Check for degeneracy, finite values, UV dimensions.
V=np.array(V,'f4');T=np.array(T,'i4');M=np.array(M,'i2');U=np.array(U,'f4')
ar=np.linalg.norm(np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]),axis=1)/2
assert (ar>1e-8).all()and np.isfinite(V).all()and len(T)==len(M)==len(U)
np.savez_compressed(O/'facade-geometry-archival-private.npz',V=V,F=T,M=M,UV=U)
out={'format':'V=(X,Y,Z), F=(triangle indices), M=material index, UV triangle-corner per wall. Wall UV v0 bottom, v1 top. Blender coordinate=(X,-Z,Y); render hide generic mapped proxies with exact way ID only in new candidate.','vertexCount':len(V),'triangleCount':len(T),'minTriangleAreaM2':float(ar.min()),'maxTriangleAreaM2':float(ar.max()),'inferredUnsupportedWindowFills':windows,'materials':materials,'bodies':bodymeta,'contextualArchitectureReferences':[{'url':'https://portmanarchitects.com/project/waldorf-astoria-shanghai-on-the-bund/','evidence':'Restored No.2 historic Shanghai Club separate from new rear hotel block.'},{'url':'https://www.classicist.org/articles/the-bund-the-perfect-setting-to-admire-classical-architecture-in-the-far-east/','evidence':'No.2 Renaissance revival, Baroque ornamentation and five above-ground stories.'},{'url':'https://www.politesi.polimi.it/retrieve/a81cb05c-4f1f-616b-e053-1605fe0a889a/Bund%2520Urban%2520Museum.pdf#page=61','evidence':'No.2 six Ionic columns centrally and twin decorative Baroque rooftop corner towers; historical descriptive reference only.'}],'limits':'All windows outside observed alpha, roof widths, ledges, stone material and rear geometry authored assumptions; no measured optical material or day/night calibration. Source supported texture is dusk appearance, not photometric albedo. No access or render claim.'}
out['sourceMode']='Archival visual candidate: Asia and Club front wall + four authored physically extruded source-shaped pediments. Use archivalVisualDayAtlas for day, archivalVisualDuskToneAtlas for dusk as separate appearance candidate; measured observedAtlas kept for comparison. For night no calibrated source: use PBR only/explicit approximate illumination. Material alpha0 = opaque inferred stone, not transparency.'
out['licenseNotice']=arc['licenseNotice'];out['proxyObjectNamesToDisable']=['solid building 178410323','solid building 178410325'];out['proxyWayIDs']=['178410323','178410325'];out['limits']+=' Archival single-photo color with explicit symmetry infill; measured 2026 appearance separately preserved. No actual render or day/night albedo verification.'
(O/'geometry-archival-public.json').write_text(json.dumps(out,indent=2));print('mesh',len(V),len(T),windows,float(ar.min()))
