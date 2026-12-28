"""Small historically observed scenic red lifebuoy and pale bands/rope.
Measured training center, approximate diameter and visual placement; not a
functional or certified safety device. Attach modeled rope to measured rail."""
import bpy,numpy as np,math,json,hashlib,os
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 fit=json.loads((R/'cd-lifebuoy-fit-private.json').read_text());q=json.loads((R/'cd-straight-guard-supported-line-fit-private.json').read_text())
 assert np.median(fit['residualsPx']['reserve'])<5
 W=lambda p:np.array([p[0],-p[2],p[1]],np.float64);P=W(fit['center']);a,b=[W(p) for p in q['approxAttachmentPoints']];u=b-a;u[2]=0;L=np.linalg.norm(u);u/=L;v=np.array([0,0,1.]);n=np.cross(u,v);n*=np.sign(n[0])
 # Four pale straps visible in the photos; fiber rope attachment is an
 # inferred representative visual connection to the reconstructed guard.
 radius=float(fit['radiusM']);assert .22<radius<.45
 # Optional source-fit tilted ring, independently evaluated; the guard
 # attachment coordinates remain based on the actual measured line.
 railU=u.copy();railV=v.copy();railN=n.copy();tilt=False
 if os.environ.get('BUND_BUOY_TILT')=='1':
  ori=json.loads((R/'cd-lifebuoy-orientation-fit-private.json').read_text());rr=ori['residuals'];assert rr['reserve']['candidateMedianPx']<rr['reserve']['baselineMedianPx']
  P=W(ori['center']);u=W(ori['majorAxis']);v=W(ori['secondAxis']);n=np.cross(u,v);n/=np.linalg.norm(n);n*=np.sign(n[0]);radius=float(ori['radiusM']);tilt=True
 tube=radius*.24;major=radius-tube
 mats=[]
 for name,c,r in [('red buoy finish',(.65,.025,.014),.43),('pale woven band',(.77,.74,.66),.65),('pale rope',(.60,.57,.49),.79)]:
  m=bpy.data.materials.new('2004 '+name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*c,1);p.inputs['Roughness'].default_value=r;m.diffuse_color=(*c,1);mats.append(m)
 V=[];F=[];MI=[]
 N=96;K=12
 for i in range(N):
  ph=2*np.pi*i/N;rad=math.cos(ph)*u+math.sin(ph)*v
  for j in range(K):
   th=2*np.pi*j/K;V.append(tuple(P+rad*(major+tube*math.cos(th))+n*tube*math.sin(th)))
 for i in range(N):
  ang=i*2*np.pi/N;white=min(abs((ang-j*np.pi/2+np.pi)%(2*np.pi)-np.pi)for j in range(4))<.17
  for j in range(K):F.append((i*K+j,i*K+(j+1)%K,((i+1)%N)*K+(j+1)%K,((i+1)%N)*K+j));MI.append(1 if white else 0)
 def sweep(Q,r,mi):
  Q=np.array(Q);st=len(V);tg=np.gradient(Q,axis=0);tg/=np.linalg.norm(tg,axis=1,keepdims=True);K=8
  for p,t in zip(Q,tg):
   x=np.cross(t,[0,0,1]if abs(t[2])<.9 else [1,0,0]);x/=np.linalg.norm(x);y=np.cross(t,x)
   for ph in np.linspace(0,2*np.pi,K,endpoint=False):V.append(tuple(p+r*(math.cos(ph)*x+math.sin(ph)*y)))
  for i in range(len(Q)-1):
   for j in range(K):F.append((st+i*K+j,st+i*K+(j+1)%K,st+(i+1)*K+(j+1)%K,st+(i+1)*K+j));MI.append(mi)
 s0=float(np.dot(P-a,railU));onrail=a+(s0/L)*(b-a)
 # two actual visual ties to measured upper tube, nonstructural illustrative.
 for sign in (-1,1):
  attach=onrail+sign*.17*railU;ring=P+sign*.14*u+.20*v
  Q=[attach-.035*railN,attach+.035*railV,attach+.055*railN,attach+.10*railN-.10*railV,ring]
  sweep(Q,.008,2)
 # pale loose lower handline as in training views; modeled curve.
 Q=[P+major*.7*u-.20*v-.03*n + (P-major*.7*u-.20*v-.03*n-(P+major*.7*u-.20*v-.03*n))*t-.12*math.sin(np.pi*t)*v for t in np.linspace(0,1,25)]
 sweep(Q,.010,2)
 me=bpy.data.meshes.new('2004 observed lifebuoy mesh');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('2004 source-observed red scenic lifebuoy diagnostic',me);bpy.context.scene.collection.objects.link(o)
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',np.array(MI,dtype=np.int32));me.polygons.foreach_set('use_smooth',np.ones(len(F),dtype=bool))
 sha=hashlib.sha256(np.asarray(V,dtype='<f4').tobytes()+np.asarray([j for f in F for j in f],dtype='<i4').tobytes()).hexdigest()
 return dict(sourceTiltApplied=tilt,geometrySHA256=sha,faces=len(F),diameterM=2*radius,trainingCenterMedianPx=float(np.median(fit['residualsPx']['training'])),reserveCenterMedianPx=float(np.median(fit['residualsPx']['reserve'])),ropeTies=2,limits='Source-correlated scenic object only. Center triangulated, diameter estimated from visible training edges, finish and rope representative.')
