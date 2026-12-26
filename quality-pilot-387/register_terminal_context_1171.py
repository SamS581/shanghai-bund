"""Identify the brightly glazed North Bund terminal waterfront context using
GPS and focal metadata from real CC0 April 2026 photos. Align known Magnolia
tower roof/LED extents only, then inspect the independent modeled small
structures against photo shape. Approximate camera/LED-height uncertainty;
no exact source projection or named building without ID support."""
from pathlib import Path
import numpy as np,json,struct,subprocess
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387');d=p/'north-night-context-1158';S=json.load(open(p/'north-night-magnolia-1132/sources-1132-public.json'));G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));V=np.array(G[85]['V']);roof=np.unique(V[V[:,1]>310],axis=0);low=roof.copy();low[:,1]=64.;T=roof.mean(0);cases={1:{'roof':[216,284,31],'displayLower':[247,319],'size':[400,483],'brightPolys':[[(102,366),(141,359),(145,394),(101,397)],[(159,363),(193,357),(194,397),(158,399)],[(199,358),(220,356),(222,398),(199,400)],[(229,355),(254,360),(250,420),(230,414)]]},2:{'roof':[156,246,33],'displayLower':[190,411],'size':[400,582],'brightPolys':[[(8,465),(48,461),(46,506),(4,511)],[(84,460),(125,459),(121,511),(82,511)],[(132,457),(151,455),(154,515),(132,513)],[(162,453),(177,453),(177,519),(160,519)],[(183,461),(213,465),(208,539),(182,535)]]},4:{'roof':[144,245,36],'displayLower':[189,481],'size':[398,700],'brightPolys':[[(0,546),(36,542),(35,602),(0,605)],[(115,539),(168,522),(167,602),(111,598)],[(180,520),(214,511),(221,615),(177,611)],[(232,520),(267,513),(262,608),(232,603)],[(284,512),(350,522),(345,633),(283,619)]]},5:{'roof':[153,249,32],'displayLower':[192,450],'size':[400,635],'brightPolys':[[(2,493),(51,483),(51,547),(0,545)],[(126,500),(182,490),(182,546),(126,550)],[(206,483),(235,474),(236,536),(206,535)],[(268,475),(301,469),(302,541),(269,541)],[(316,471),(359,468),(360,550),(313,551)]]}}
R=[]
for i,q in cases.items():
 s=S[i-1];W,H=q['size'];lat,lon=s['cameraLatLon'];X=(lon-121.48613468)*95183.2;Z=(31.23969986-lat)*111324.7;f0=s['focalLength35mmEquivalent']/43.267*np.hypot(W,H);ya0=np.rad2deg(np.arctan2(T[2]-Z,T[0]-X));dist=np.hypot(T[0]-X,T[2]-Z)
 def pose(a):
  C=np.array([X+a[0],a[1],Z+a[2]]);ya,pi,ro=np.deg2rad(a[3:6]);fw=np.array([np.cos(ya)*np.cos(pi),np.sin(pi),np.sin(ya)*np.cos(pi)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);A=np.stack([rr*np.cos(ro)+dd*np.sin(ro),-rr*np.sin(ro)+dd*np.cos(ro),fw]);return C,A,a[6]
 def proj(P,a):
  C,A,f=pose(a);v=(P-C)@A.T;return v[:,:2]/v[:,2:]*f+[W/2,H/2]
 def fun(a):
  top=proj(roof,a);bot=proj(low,a);obs=np.array(q['roof']);v=np.array([top[:,0].min(),top[:,0].max(),top[:,1].min()]);mid=bot.mean(0);return np.r_[v-obs,(mid-np.array(q['displayLower']))*.80,a[0]/25,a[2]/25,(a[1]-2.5)/12,a[5]/2,(a[6]-f0)/800]
 a0=[0,3,0,ya0,math_atan:=np.rad2deg(np.arctan2(150,dist)),0,f0];lo=[-35,-2,-35,ya0-18,-8,-6,f0*.45];hi=[35,24,35,ya0+18,45,6,f0*4.0];sol=least_squares(fun,a0,bounds=(lo,hi),loss='soft_l1',f_scale=4,max_nfev=350);a=sol.x;C,A,f=pose(a);top=proj(roof,a);bot=proj(low,a);R.append({'index':i,'C':C.tolist(),'R':A.tolist(),'W':W,'H':H,'focal':float(f),'focalPrior':float(f0),'roofErrorPx':[float(x) for x in fun(a)[:3]],'approxLEDErrorPx':[float(x) for x in bot.mean(0)-q['displayLower']],'brightPolys':q['brightPolys']})
tri=[]
for i,o in enumerate(G):
 P=np.array(o['V'],'f4')
 for face in o['F']:
  for j in range(1,len(face)-1):tri.append((P[face[0]],P[face[j]],P[face[j+1]],i))
ip=d/'terminal-1171-raster.in';op=d/'terminal-1171-raster.out'
with ip.open('wb') as f:
 f.write(struct.pack('ii',len(tri),len(R)))
 for a,b,c,i in tri:f.write(a.tobytes()+b.tobytes()+c.tobytes()+struct.pack('i',i))
 for q in R:f.write(np.array(q['C'],'f4').tobytes()+np.array(q['R'],'f4').tobytes()+struct.pack('iiffff',q['W'],q['H'],q['focal'],q['focal'],q['W']/2,q['H']/2))
subprocess.run(['/tmp/raster-calibrated-1107',str(ip),str(op)],check=True)
proof=Image.new('RGB',(800,4*370),'#222');D=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',13);RNG=np.random.default_rng(1171);colors=RNG.integers(60,235,(len(G),3),'u1')
with op.open('rb') as f:
 for j,q in enumerate(R):
  W,H=q['W'],q['H'];ids=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);z=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W);mask=Image.new('L',(W,H));dr=ImageDraw.Draw(mask)
  for poly in q['brightPolys']:dr.polygon(poly,fill=255)
  M=np.asarray(mask)>0;counts=np.bincount(ids[M&(ids>=0)],minlength=len(G));rows=[]
  for i in np.argsort(counts)[::-1][:12]:
   if counts[i]<10:continue
   rows.append({'objectId':int(i),'object':G[i]['object'],'overlapPixels':int(counts[i])})
  q['projectedObjectsCoveringObservedTerminalLights']=rows
  c=np.zeros((H,W,3),'u1');valid=ids>=0;c[valid]=colors[ids[valid]];im=Image.fromarray(c);dd=ImageDraw.Draw(im)
  for rr in rows:
   i=rr['objectId'];y,x=np.where((ids==i)&M)
   dd.text((np.median(x),np.median(y)),str(i),font=font,fill='white',stroke_width=2,stroke_fill='black')
  src=Image.open(p/'north-night-magnolia-1132'/f"magnolia-{q['index']}.jpg").convert('RGB').resize((W,H));md=ImageDraw.Draw(src)
  for poly in q['brightPolys']:md.line(poly+[poly[0]],fill='#60ecac',width=1)
  # crop lower waterfront regions; full camera fit saved separately
  y0=max(0,min(y for poly in q['brightPolys'] for x,y in poly)-60);y1=min(H,max(y for poly in q['brightPolys'] for x,y in poly)+50)
  proof.paste(src.crop((0,y0,W,y1)),(0,j*370));proof.paste(im.crop((0,y0,W,y1)),(400,j*370));D.text((5,j*370+345),f"Source {q['index']} | observed lighting region",font=font,fill='white');D.text((405,j*370+345),'Modeled-only footprint IDs (approximate)',font=font,fill='white')
proof.save(d/'terminal-1171-proof-private.jpg',quality=94);rep={'rows':R,'limits':'Approximate GPS, crop-adjustable focal prior and actual tower roof/LED scale only, not separately calibrated lower terminal. Base envelopes in original north mapped geometry. Overlap is hypothesis of specific IDs, not surveyed identity or light geometry.'};(d/'terminal-1171-pose-private.json').write_text(json.dumps(rep,indent=2));pub={'rows':[{'index':q['index'],'roofErrorPx':q['roofErrorPx'],'approxLEDErrorPx':q['approxLEDErrorPx'],'projectedObjectsCoveringObservedTerminalLights':q['projectedObjectsCoveringObservedTerminalLights']} for q in R],'limits':rep['limits']};(d/'terminal-1171-public.json').write_text(json.dumps(pub,indent=2));print(json.dumps(pub,indent=2))
