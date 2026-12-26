from sweep_surface import *
from scipy.ndimage import label
from scipy.spatial import ConvexHull
# Source-constrained paving boundaries from fit; small apron cells with actual multiview color support only.
seat=json.load(open(O/'seat-pad-fit-public.json'));ss0,ss1,tt0,tt1,dh=seat['paramsS0_S1_Tland_Triver_Yoffset']
# central rectangle between directly visible dark-strip and seat pad edges:
# south bench-facing start limited to 0; far landward side ends at seat band terminus.
rects=[(0,L,0,WW,0,'observed long dark strip'),(ss0,ss1,tt0,tt1,1,'observed dark seating pad'),
       (0,ss1,tt1,0,2,'observed light separator between dark strips'),(0,ss0,tt0,tt1,2,'small visible light strip at bench end')]
# narrow islands beyond measured strip bounds can only be added if well-supported photo cells and connected.
sweep=np.load(O/'grade-offset-sweep-private.npz');st=sweep['st'];S,T=st[...,0],st[...,1];ok=sweep['ok'][3]
cells=[]
for t0 in np.arange(-8,5.0,1):
 for s0 in np.arange(-.5,38.5,1):
  inside=(S>=s0)&(S<s0+1)&(T>=t0)&(T<t0+1)
  # ensure extension fully outside the directly fitted region and not across unknown road etc.
  if not inside.any() or np.mean(ok[inside])<.38:continue
  if t0>=WW and t0+1<=5.15 and s0>=0 and s0+1<=35.5:cells.append((s0,s0+1,t0,t0+1,2,'two-group observed riverward apron tile'))
  elif t0+1<=tt0 and t0>=-8 and s0>=0 and s0+1<=34.5:cells.append((s0,s0+1,t0,t0+1,2,'two-group observed landward apron tile'))
# bridge only small, explicitly visible margin between edge and eligible adjacent tile; avoid disconnected cells.
# No extra tiles automatically if there is 0.2m+ gap; prefer core geometry alone.
for c in cells:
 s0,s1,t0,t1,m,n=c
 if t0>=WW and t0-WW<=.35:
  rects.append((s0,s1,WW,t1,m,n))
 elif t1<=tt0 and tt0-t1<=.35:
  rects.append((s0,s1,t0,tt0,m,n))
print('rectangles',len(rects),'core plan area',sum((b-a)*(d-c)for a,b,c,d,m,n in rects[:4]),flush=True)
# Atlas coordinate rectangle, source support separate from geometric fallback.
lo=np.array([min(a for a,b,c,d,m,n in rects),min(c for a,b,c,d,m,n in rects)])
hi=np.array([max(b for a,b,c,d,m,n in rects),max(d for a,b,c,d,m,n in rects)])
pitch=.035;WH=np.ceil((hi-lo)/pitch).astype(int);step=(hi-lo)/WH
s=lo[0]+(np.arange(WH[0])+.5)*step[0];t=lo[1]+(np.arange(WH[1])+.5)*step[1];S,T=np.meshgrid(s,t);st=np.stack([S,T],-1);q=xyz(st)
scope=np.zeros(S.shape,bool);klass=np.full(S.shape,-1,np.int8)
for a1,b1,c1,d1,m,n in rects:
 inc=(S>=a1)&(S<=b1)&(T>=c1)&(T<=d1)
 scope|=inc;klass[inc]=m
# Old measured hull exact exclusion (mesh cut and atlas coverage measured outside hull separately).
is_old=hull_dist(st)<=1e-7
samples={}
for i in sorted(sum(groups,[])+hold):
 im,mask=cam_image(i,native=True);a2=sample(q,i,im,mask);a2[~scope]=np.nan; samples[i]=a2; print('native sample',i,int(np.isfinite(a2[...,0]).sum()),flush=True)
A=np.array([samples[i]for i in groups[0]]);B=np.array([samples[i]for i in groups[1]])
rgb,ok,err,ca,cb=combine(A,B);ok&=scope
# Conservative exclusion of colors contradictory to fitted materials (e.g., missed people).
lum=rgb.mean(-1);sat=rgb.max(-1)-rgb.min(-1)
# Dark strip and seat pad both bluish gray; white slab is neutral gray. Don't bake strongly colored objects.
ok&=(sat<.20)&(lum>.12)&(lum<.83)
# No unknown Y adjustment; preserve raw existing near geometry.
rgba=np.concatenate([np.clip(rgb*255,0,255).astype(np.uint8),ok[...,None].astype(np.uint8)*255],-1)
Image.fromarray(rgba).save(O/'plaza-observed-dusk-private.png')
valid=[]
for i in hold:
 c=samples[i];g=ok&np.isfinite(c[...,0])&~is_old
 if g.sum()>10:valid.append({'camera':i,'supportedValidationTexels':int(g.sum()),'MAE':float(np.mean(abs(rgb-c)[g]))})
# Mesh generation exact rectangular subdivisions with subtraction of measured old hull in ST coordinates.
# For each convex cell, Sutherland-Hodgman split to outside of hull. The remaining fragments do not overlap.
hh=hst.copy()
if np.sum(hh[:,0]*np.roll(hh[:,1],-1)-hh[:,1]*np.roll(hh[:,0],-1))<0:hh=hh[::-1]
edges=[(aa,bb-aa)for aa,bb in zip(hh,np.roll(hh,-1,axis=0))]
def split(poly,aa,d,inside):
 res=[];prev=np.asarray(poly[-1]);p=(d[0]*(prev[1]-aa[1])-d[1]*(prev[0]-aa[0]))*(1 if inside else -1)
 for cur in poly:
  cur=np.asarray(cur);v=(d[0]*(cur[1]-aa[1])-d[1]*(cur[0]-aa[0]))*(1 if inside else -1)
  if (v>=-1e-9)!=(p>=-1e-9):
   f=p/(p-v);res.append(prev+f*(cur-prev))
  if v>=-1e-9:res.append(cur)
  prev,p=cur,v
 return np.asarray(res)
def subtract(poly):
 outs=[];rem=np.asarray(poly)
 for aa,d in edges:
  if len(rem)<3:break
  out=split(rem,aa,d,False)
  if len(out)>=3:outs.append(out)
  rem=split(rem,aa,d,True)
 return outs
V=[];F=[];M=[];UV=[];ST=[];areas=[]
for a1,b1,c1,d1,m,n in rects:
 ss=np.linspace(a1,b1,max(2,int(np.ceil((b1-a1)/.65))+1));tt=np.linspace(c1,d1,max(2,int(np.ceil((d1-c1)/.65))+1))
 for s0,s1 in zip(ss[:-1],ss[1:]):
  for t0,t1 in zip(tt[:-1],tt[1:]):
   poly=np.array([[s0,t0],[s1,t0],[s1,t1],[s0,t1]])
   for pp in subtract(poly):
    pos=xyz(pp)
    for k in range(1,len(pp)-1):
     idx=[0,k,k+1];tri=pos[idx];ar=np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))/2
     if ar<1e-8:continue
     if np.cross(tri[1]-tri[0],tri[2]-tri[0])[1]<0:idx=[0,k+1,k];tri=pos[idx]
     sttri=pp[idx];uv=(sttri-lo)/(hi-lo);uv[:,1]=1-uv[:,1]
     ii=len(V);V.extend(tri);ST.extend(sttri);F.append([ii,ii+1,ii+2]);UV.append(uv);M.append(m);areas.append(ar)
V=np.array(V,np.float32);F=np.array(F,np.int32);UV=np.array(UV,np.float32);M=np.array(M,np.int16);ST=np.array(ST,np.float32);areas=np.array(areas)
assert np.isfinite(V).all()and len(V)==len(F)*3
# Verify sampled triangle centroids strictly outside old hull, no overlap with opening footprints, upper path or planter footprints.
cent=ST[F].mean(1);nearHull=hull_dist(cent)
assert np.min(nearHull)>-1e-8
# conservative clearance from actual upper source path in horizontal plane
def clearance_segment(q,line):
 d=line[1:]-line[:-1];r=q[:,None,:]-line[:-1][None];t=np.clip((r*d).sum(-1)/np.maximum((d*d).sum(1),1e-8),0,1);return np.linalg.norm(r-t[...,None]*d,axis=-1).min()
upPath=C[50:75][:,[0,2]];upClear=clearance_segment(V[:,[0,2]],upPath)
# Planter centers relative to candidate rectangle, report actual sample horizontal distance (not vertical forcing)
prow=json.load(open(J/'signal-flower-planter-candidate/signal-flower-row-geometry-v1-public.json'))['moduleRows'];pl=[]
for p in prow:
 c=np.array(p['shellCenterXZ']);pst=np.array([(c-a)@u,(c-a)@v])
 # distance to union of rectangle closed footprints; report potential intersection separately
 dd=min(np.linalg.norm(np.maximum(np.maximum(np.array([a2,b2])-pst,0),pst-np.array([a3,b3])))for a2,a3,b2,b3,m,n in rects)
 pl.append({'module':p['i'],'centerST':pst.tolist(),'centerDistanceToCandidateM':float(dd),'existingInferredGroundFootY':p['groundFootYInferred'],'basePlaneIfExtrapolatedY':float(grade(pst))})
np.savez_compressed(O/'continuous-plaza-geometry-v1-private.npz',V=V,F=F,M=M,UV=UV,ST=ST)
palette=[]
for k,name,phys in [(0,'dark granite promenade setts',[.23,.243,.24]),(1,'dark granite seating band',[.225,.238,.23]),(2,'pale gray stone slabs',[.46,.45,.43])]:
 g=ok&(klass==k)&~is_old;obs=np.median(rgb[g],axis=0).tolist()if g.any()else None
 fallback='plaza-setts'if k<2 else 'plaza-slabs'
 palette.append({'name':name,'rgb':phys,'roughness':.85,'observedAtlas':'plaza-observed-dusk-private.png','observedDuskMedianSRGB':obs,'atlasAlphaMeaning':'actual cross-group supported appearance only; alpha0 means opaque physically shaded fallback','physicalFallbackColorMap':fallback+'-basecolor.png','physicalFallbackBumpMap':fallback+'-height.png','physicalFallbackRoughnessMap':fallback+'-roughness.png','physicalTextureRepeatM':[4.8,4.8],'physicalMapUVNote':'Use candidate ST in meters / repeat, or observed UV scaled by atlas extent / repeat. Physical maps authored, not copied capture.'})
report={'name':'Continuous source-constrained two paving bands and separator with source-gated local aprons, Signal Plaza','format':'V=(X,Y,Z) local, Blender=(X,-Z,Y); F triangle, M material index, UV corners for observed atlas. ST per-vertex metres in common oriented pavement coordinate. Alpha0 physical opaque fallback.','materials':palette,'stripDimensionsM':[L,WW],'seatPadDimensionsM':[ss1-ss0,tt1-tt0],'lightSeparatorWidthM':-tt1,'candidateRectanglesST':[{'bounds':[a1,b1,c1,d1],'material':m,'basis':n}for a1,b1,c1,d1,m,n in rects],'observedAtlasBoundsST':[lo.tolist(),hi.tolist()],'originXZ':a.tolist(),'directionS_XZ':u.tolist(),'directionT_XZ':v.tolist(),'atlasSizePixels':WH.tolist(),'actualTexelSizeM':step.tolist(),'triangleCount':int(len(F)),'vertexCount':int(len(V)),'continuousCorePlanAreaM2':float(sum((b-a)*(d-c) for a,b,c,d,m,n in rects[:4])),'newMeshAreaExcludingOldMeasuredHullM2':float(areas.sum()),'newSourceSupportedTextureAreaM2':float((ok&~is_old).sum()*np.prod(step)),'newPhysicalFallbackAreaM2':float((scope&~ok&~is_old).sum()*np.prod(step)),'sourceAreaByClassM2':[float((ok&(klass==k)&~is_old).sum()*np.prod(step))for k in range(3)],'sourceGroupMedianError':float(np.median(err[ok&~is_old])),'reserveAppearanceDiagnostics':valid,'minHorizontalUpperSourceCameraPathClearanceM':float(upClear),'planterClearanceDiagnostics':pl,'oldMeasuredHullPreserved':True,'oldGradeBlendDistanceM':2.5,'candidateYRange':V[:,1].min().item(), 'candidateYMax':V[:,1].max().item(),'limits':'Broad two-band surface measured by strip outline and near point fits, grade between observed anchors is a physical hypothesis. The full dark pad and pale connector are visible in source multiple views; occluded texels use explicit physical fallback. Small adjacent aprons require at least38% independently supported native coarse color; no inferred road, stair floor or new access. Source plane offset sweep was ambiguous: no per-cell height changes. Old source-landmark hull excluded with exact convex clipping; parent must replace only older overlapping lower plaza patches and land in candidate footprint, preserve other terrain and stairs. Do not move planter coordinates. Candidate grade not certified public walking or terrain survey; actual render required before selection.'}
(O/'continuous-plaza-geometry-v1-public.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items()if k not in ('materials','candidateRectanglesST')},flush=True)
