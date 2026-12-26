"""Prepare actual non-billboard branch-linked 3D leaf cluster templates
at the native route foliage voxel scale. Synthetic botanical analogue,
not exact species or individual observed leaves. Project the exact mesh
triangles from independent headings to measure geometrical opacity and
geometry reuse, not a physically shaded scene or source-photo comparison.
"""
import json,math,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-canopy-1410');o=p/'leaf-clusters-1452';o.mkdir(exist_ok=True);rng=np.random.default_rng(1452);cv2.setNumThreads(1)
shape=np.array([[0,0],[.23,-.24],[.39,-.42],[.56,-.37],[.74,-.28],[1,0],[.74,.28],[.56,.37],[.39,.42],[.23,.24],[.50,0]],'f4')
def norm(x):return x/max(float(np.linalg.norm(x)),1e-8)
def perp(d):
 a=np.array((0,0,1.)) if abs(d[2])<.85 else np.array((1.,0,0));return norm(np.cross(d,a))
def add_tube(V,F,M,a,b,r0,r1):
 d=norm(b-a);x=perp(d);y=np.cross(d,x);n=5;k=len(V)
 for c,r in [(a,r0),(b,r1)]:
  for i in range(n):
   th=2*np.pi*i/n;V.append(c+r*(x*np.cos(th)+y*np.sin(th)))
 for i in range(n):
  j=(i+1)%n;F.extend([(k+i,k+j,k+n+j),(k+i,k+n+j,k+n+i)]);M.extend([3,3])
def mesh(leafcount,seed):
 R=np.random.default_rng(seed);V=[];F=[];M=[];nbranches=8;per=leafcount//nbranches;N=0
 heights=R.permutation(np.linspace(-.86,.86,nbranches))
 for i in range(nbranches):
  theta=2*np.pi*i/nbranches+R.uniform(-.35,.35);e=math.asin(float(np.clip(heights[i]+R.uniform(-.08,.08),-.95,.95)))
  d=norm(np.array([math.cos(theta)*math.cos(e),math.sin(theta)*math.cos(e),math.sin(e)]));root=R.uniform(-.027,.027,3);hub=root+d*R.uniform(.15,.21);add_tube(V,F,M,root,hub,R.uniform(.0032,.0056),.0015);side=perp(d);up=np.cross(d,side)
  for j in range(per):
   f=(j//2+.5)/max(per//2,1);f=min(.97,f);base=root+(hub-root)*f;sign=1 if j%2 else -1;dle=norm(.44*d+sign*side*R.uniform(.65,1.)+up*R.uniform(-.65,.65));pet=base+dle*R.uniform(.012,.028);add_tube(V,F,M,base,pet,.0011,.00065)
   length=R.uniform(.058,.132);width=length*R.uniform(.52,.83);ax=dle;normal=norm(np.cross(ax,up+R.uniform(-.45,.45,3)));ifbad=abs(np.dot(normal,ax))>.005
   if ifbad:normal=perp(ax)
   ay=norm(np.cross(normal,ax));vertices=pet+shape[:,0,None]*length*ax[None,:]+shape[:,1,None]*width*ay[None,:];vertices[-1]+=normal*length*R.uniform(.05,.12)
   # Keep local cluster within .31m radius, no distant floating leaves.
   r=np.linalg.norm(vertices,axis=1);vertices*=np.minimum(1,.31/np.maximum(r,1e-7))[:,None]
   k=len(V);V.extend(vertices);tone=int(R.choice([0,1,2],p=[.25,.50,.25]));F.extend([(k+a,k+(a+1)%10,k+10)for a in range(10)]);M.extend([tone]*10);N+=1
 return np.asarray(V,'f4'),np.asarray(F,'i4'),np.asarray(M,'u1'),N
styles={'sparse':24,'medium':96,'dense':192};rows=[];proof=Image.new('RGB',(6*240,3*258),'#202428');g=ImageDraw.Draw(proof)
for k,(label,count) in enumerate(styles.items()):
 for variant in range(4):
  V,F,M,N=mesh(count,145200+k*50+variant);tri=V[F];areas=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);leafarea=float(areas[M<3].sum());stats=[]
  for e in (-.18,.35,.82):
   for a in range(8):
    th=2*np.pi*a/8;d=norm(np.array([math.cos(th)*math.cos(e),math.sin(th)*math.cos(e),math.sin(e)]));x=perp(d);y=np.cross(d,x);coords=np.stack([V@x,V@y],axis=1);pix=np.rint(coords/ .68*256+128).astype('i4');im=np.zeros((256,256),'u1')
    for f in F[M<3]:cv2.fillConvexPoly(im,pix[f],255)
    # Compare union of actual leaf triangles, no twig contribution or
    # alpha texture. Reference disc radius .25m is metric proxy only.
    disk=np.zeros_like(im);cv2.circle(disk,(128,128),int(.25/.68*256),255,-1);within=(im>0)&(disk>0);stats.append({'azimuth':a*45,'elevationRad':e,'insideReferenceDiscCoverage':float(within.sum()/max((disk>0).sum(),1)),'outsideDiscPixels':int(((im>0)&(disk==0)).sum())})
    if variant==0 and e==.35 and a<6:
     col=np.zeros((256,256,3),'u1');col[im>0]=[101,190,107];col[(im>0)&(disk==0)]=[210,141,70];I=Image.fromarray(col);I.thumbnail((240,235));xx=a*240;yy=k*258;proof.paste(I,(xx,yy));g.text((xx+6,yy+236),f'{label} {N} leaves; {a*45}deg',fill='white')
  cov=np.array([q['insideReferenceDiscCoverage']for q in stats]);fn=f'{label}-{variant}.npz';np.savez_compressed(o/fn,V=V,F=F,M=M);rows.append({'style':label,'variant':variant,'file':fn,'leafCount':N,'triangles':len(F),'vertexCount':len(V),'leafSurfaceAreaM2':leafarea,'referenceDiscMedianCoverage':float(np.median(cov)),'referenceDiscMinCoverage':float(cov.min()),'referenceDiscMaxCoverage':float(cov.max()),'viewCount':len(stats),'maxVertexRadiusM':float(np.linalg.norm(V,axis=1).max())})
R={'primaryBranchLayout':'stratified 3D vertical distribution, eight varied primary branches','rows':rows,'styles':{k:{'leafCount':n,'medianProjectedCoverage':float(np.median([q['referenceDiscMedianCoverage']for q in rows if q['style']==k])),'medianLeafAreaM2':float(np.median([q['leafSurfaceAreaM2']for q in rows if q['style']==k]))}for k,n in styles.items()},'uniqueMeshTriangleCount':sum(q['triangles']for q in rows),'limits':'Synthetic reusable actual 3D branch-linked leaf triangle templates, projected from 24 headings per variation. Disc is approximate reference support, not actual photographed canopy or material appearance. Actual route geometry placement and render checks required.'};(o/'leaf-clusters-1452-public.json').write_text(json.dumps(R,indent=2));proof.save(o/'leaf-clusters-1452-private.jpg',quality=92);print(R['styles'],flush=True)
