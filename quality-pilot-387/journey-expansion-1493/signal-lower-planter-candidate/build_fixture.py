"""Independent physical L bench and optional tree support details, no shared scene changes."""
import numpy as np,json
from pathlib import Path
O=Path(__file__).resolve().parent
V=[];F=[];M=[];UV=[];materials=[]
def addmat(name,rgb,roughness=.8,**kw):
 materials.append(dict(name=name,rgb=rgb,roughness=roughness,**kw));return len(materials)-1
def tri(a,b,c,m,uv=None):
 a,b,c=map(np.asarray,[a,b,c])
 if np.linalg.norm(np.cross(b-a,c-a))<1e-9:return
 i=len(V);V.extend([a.tolist(),b.tolist(),c.tolist()]);F.append([i,i+1,i+2]);M.append(m);UV.append(uv or [[0,0],[0,0],[0,0]])
def quad(a,b,c,d,m,uv=None,normal=None):
 if uv is None:uv=[[0,0],[1,0],[1,1],[0,1]]
 if normal is not None and np.dot(np.cross(b-a,c-a),normal)<0:
  b,d=d,b;uv=[uv[0],uv[3],uv[2],uv[1]]
 tri(a,b,c,m,[uv[0],uv[1],uv[2]]);tri(a,c,d,m,[uv[0],uv[2],uv[3]])
up=np.array([0.,1.,0.])
def unit(a):return a/np.linalg.norm(a)
def extrude(poly,height,top,side,bottom=None):
 # top polygon points at top Y; enforce outward surface normals with explicit interior centroid.
 poly=np.array(poly);center=poly.mean(0);lower=poly-up*height
 for j in range(1,len(poly)-1):
  a,b,c=poly[0],poly[j],poly[j+1]
  if np.dot(np.cross(b-a,c-a),up)<0:b,c=c,b
  tri(a,b,c,top);tri(a-up*height,c-up*height,b-up*height,bottom if bottom is not None else side)
 for j in range(len(poly)):
  k=(j+1)%len(poly);n=unit((poly[j]+poly[k])/2-center);quad(lower[j],lower[k],poly[k],poly[j],side,normal=n)
def box(a,d,e,topY,bottomY,m):
 p=np.array([a,a+d,a+d+e,a+e]);p[:,1]=topY;extrude(p,topY-bottomY,m,m)
def cyl(a,b,r0,r1,m,n=16):
 a,b=np.array(a,float),np.array(b,float);t=unit(b-a);h=unit(np.cross(t,[0,0,1]))if abs(t[2])<.92 else unit(np.cross(t,[1,0,0]));v=np.cross(t,h)
 ang=np.linspace(0,2*np.pi,n,endpoint=False);p=a+r0*(np.cos(ang)[:,None]*h+np.sin(ang)[:,None]*v);q=b+r1*(np.cos(ang)[:,None]*h+np.sin(ang)[:,None]*v)
 for j in range(n):
  k=(j+1)%n;normal=unit((p[j]+p[k])/2-a);quad(p[j],p[k],q[k],q[j],m,normal=normal);tri(a,p[k],p[j],m);tri(b,q[j],q[k],m)
def save(name,meta):
 vv=np.array(V,'f4');ff=np.array(F,'i4');mm=np.array(M,'i2');uu=np.array(UV,'f4');area=np.linalg.norm(np.cross(vv[ff[:,1]]-vv[ff[:,0]],vv[ff[:,2]]-vv[ff[:,0]]),axis=1)/2
 assert (area>1e-9).all()and np.isfinite(vv).all()and len(ff)==len(mm)==len(uu)
 np.savez_compressed(O/f'{name}-geometry-v1-private.npz',V=vv,F=ff,M=mm,UV=uu)
 meta.update(format='V=(X,Y,Z) local, Blender=(X,-Z,Y); triangles F, per-triangle M; UV corners; alpha means supported color blend, not transparent physical material.',triangleCount=len(ff),vertexCount=len(vv),minTriangleAreaM2=float(area.min()),materials=materials)
 (O/f'{name}-geometry-v1-public.json').write_text(json.dumps(meta,indent=2));print(name,len(ff));V.clear();F.clear();M.clear();UV.clear();materials.clear()
r=json.load(open(O/'bench-regular-fit-private.json'));a=np.array(r['points']['outer_elbow_top']);b=np.array(r['points']['outer_far_end_top']);c=np.array(r['points']['outer_short_tip_top']);x,y,z,t,L,S,wl,ws=r['parameters'];u=unit(b-a);v=unit(c-a)
tex=json.load(open(O/'bench-manual-texture-public.json'));pal=np.array(tex['woodObservedMedianSRGB'])
# RGB values deliberately derived from dusk source appearance. For realistic PBR use neutral estimate separately.
woodbase=addmat('weathered timber; neutral candidate fallback',(.42,.28,.20),.80,observedDuskMedianSRGB=pal.tolist())
edge=addmat('weathered dark wood edge',(.26,.16,.10),.83)
support=addmat('inferred matte dark bench support',(.035,.033,.030),.86)
dark=addmat('inferred shadowed narrow plank seam',(.10,.065,.045),.86)
T=[]
for f in tex['faces']:
 m=addmat('wood '+f['name']+' source-gated dusk',(.42,.28,.20),.80,observedAtlas=f['atlas'],fallbackMaterialIndex=woodbase,atlasAlphaMeaning='source-supported appearance alpha, opaque fallback otherwise')
 T.append(m)
# Broad timber planks explicit as closed solids; texture coordinates align to shared arm atlas.
def arm(p,d,e,mat,planks=3):
 for j in range(planks):
  gap=.008/np.linalg.norm(e);v0=j/planks+(gap/2 if j else 0);v1=(j+1)/planks-(gap/2 if j+1<planks else 0)
  tr=np.array([p+e*v0,p+d+e*v0,p+d+e*v1,p+e*v1]);lower=tr-up*.075
  quad(*tr,mat,uv=[[0,v0],[1,v0],[1,v1],[0,v1]],normal=up)
  quad(*lower,edge,normal=-up)
  cnt=tr.mean(0)
  for k in range(4):
   kk=(k+1)%4;quad(lower[k],lower[kk],tr[kk],tr[k],edge,normal=unit((tr[k]+tr[kk])/2-cnt))
 # narrow top backing under seams
 pp=np.array([p,p+d,p+d+e,p+e])-up*.020;extrude(pp,.055,dark,edge)
arm(a,u*L,v*wl,T[0],4)
arm(a+v*wl,v*(S-wl),u*ws,T[1],5)
# Seat top follows measured pit surface (independently fit at nearby tree), base support shape unobserved.
pit=json.load(open(O/'tree-pit-fit-private.json'))['paramsXYZRadius'];grade=pit[1]
# three dark support pedestal widths and end positions inferred from visible shadowed block side, bury below measured base candidate.
for s in [.27,1.67,2.99]:
 q=a+u*s+v*.07;box(q-u*.16,u*.32,v*max(.16,wl-.14),y-.075,grade-.12,support)
q=a+v*(S-.19)+u*.10;box(q-v*.14,v*.28,u*max(.18,ws-.20),y-.075,grade-.12,support)
# thin recessed longitudinal skirt approximates dark visible side; leaves gaps beneath.
box(a+u*.08+v*.045,u*(L-.16),v*.045,y-.072,y-.17,support);box(a+v*wl+u*.06,v*(S-wl-.05),u*.045,y-.072,y-.17,support)
meta={'name':'Measured L-shaped lower-plaza bench near Signal Tower (independent candidate)','fitParameters':r['parameters'],'trainMedianPx':r['medianPx'],'wholeReserveGeometryDiagnostic':json.load(open(O/'bench-reserve-validation-public.json')),'photoSupportedAreaM2':sum(f['supportedAreaM2']for f in tex['faces']),'localGradeFromTreePitCandidate':grade,'seatHeightRelativeToLocalGradeM':y-grade,'baseSupportBottomYInferred':grade-.12,'limits':'Top shape source-constrained right-angle, width and length fitted; dark pedestal positions, thickness and plank spacing inferred. No path/navigation changes. Actual imagery color not albedo. No render claim; camera reserve raw absolute position error significant, likely partly pose mismatch. Adjacent flat render patch Y=-6.579 is 0.286m below measured pit, verify foot contact in actual render.'}
save('bench',meta)
# Optional separate tree pit, trunk, and three timber support stakes. No generated crown or broad foliage.
pit=np.array(pit);root=pit[:3];fits=json.load(open(O/'tree-anchor-fit-private.json'))['fits'];tie=np.array(fits['trunk_support_tie']['xyz']);basefit=np.array(fits['trunk_at_ground']['xyz']);buried=root.copy();buried[1]=-6.66
woodtree=addmat('young tree bark inferred rough warm gray',(.20,.17,.12),.91)
stake=addmat('thin support timber weathered',(.24,.23,.20),.89)
strap=addmat('support tie dark band',(.05,.045,.038),.77)
# trunk radius bounded from photographed width, trunk terminates just above measured tie (only if existing foliage layer covers this tree).
cyl(buried,root+up*.15,.095,.083,woodtree,16);cyl(root+up*.15,tie,.083,.059,woodtree,16);cyl(tie,tie+up*.42,.059,.046,woodtree,14)
# Three tripod supports visible in source. Ground endpoints inferred from pit width and photographed approximate angle.
for theta in [.3,2.4,4.5]:
 n=np.array([np.cos(theta),0,np.sin(theta)]);foot=root+n*.64;foot[1]=-6.60;top=tie+n*.072;cyl(foot,top,.025,.022,stake,10)
cyl(tie-up*.055,tie+up*.055,.102,.102,strap,16)
meta={'name':'Optional source-informed young trunk and three visible support stakes','pitCenterXYZ':root.tolist(),'pitRadiusM':float(pit[3]),'pitFitMedianEdgePx':json.load(open(O/'tree-pit-fit-private.json'))['medianAbsoluteEdgePx'],'trunkRootDirectFitXYZ':basefit.tolist(),'trunkTieSourceFitXYZ':tie.tolist(),'tieMedianPx':fits['trunk_support_tie']['medianPx'],'rootMedianPx':fits['trunk_at_ground']['medianPx'],'limits':'Trunk base direct fit relatively uncertain; used independently fitted pit center. Source confirms tripod supports; stake foot positions, trunk radii inferred. No foliage or pit disk included. The support stake and trunk lower ends are extended to existing candidate ground; placement not certified. Enable only where an actual foliage layer occupies this measured tree, or it will appear cut off.'}
save('tree-support',meta)
# Separate decal disk at source pit position; do not force elevated disk above lower-ground patch.
soil=addmat('dark soil/ground tree pit estimated material',(.069,.055,.038),.92)
theta=np.linspace(0,2*np.pi,48,endpoint=False);q=np.c_[root[0]+pit[3]*np.cos(theta),np.full(48,root[1]+.002),root[2]+pit[3]*np.sin(theta)]
extrude(q,.008,soil,soil)
save('tree-pit-decal',{'name':'Optional thin circular soil disk at measured local pit grade','pitCenterXYZ':root.tolist(),'radiusM':float(pit[3]),'limits':'Disk must be projected/snapped onto actual chosen local ground. Source pit Y=-6.293 is 0.286m above earlier flat patch; do not create floating disk. Soil material inferred. No path geometry.'})
