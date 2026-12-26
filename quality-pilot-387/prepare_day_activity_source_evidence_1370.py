"""Project the dusk-survey central temporary vendor's original 3-D bounds
into the three actual 2025 south DAY TRAIN photos. The red umbrella/blue
cart occupy an unobstructed rail zone in the dusk model but are absent in
these daytime sources; day-only local visibility candidate, not permanent
geographic removal. No reserve photo used to choose the change."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348';o=d/'day-activity-1370';o.mkdir(exist_ok=True)
Q=json.load(open(d/'south-registration-1358/poses-1358-private.json'));S=json.load(open(d/'manifest-original-1348-private.json'));B=json.load(open(p/'vendor-template-560-private.json'));# existing actual modeled geometry from separate dusk capture
groups={'red':[q['bbox'] for k,q in B.items() if k.startswith(('observed umbrella','photo-guided red cart'))],'blue':[q['bbox'] for k,q in B.items() if k.startswith('observed cart')]}
proof=Image.new('RGB',(1536,830),'#222');dr=ImageDraw.Draw(proof);rows=[]
for j,(i,q) in enumerate(Q.items()):
 r=next(z for z in S if z['id']==q['id']);assert r['role']=='train-candidate' and q['qualifiedCandidate'];im=Image.open(d/r['file']).convert('RGB').resize((768,576));g=ImageDraw.Draw(im);C=np.asarray(q['C']);R=np.asarray(q['R']);fx,fy,cx,cy=np.asarray(q['Knormalized'])*[768,576,768,576];k1,k2=q['radial'];row={'sourceIndex':int(i),'projectedBounds':{}}
 for name,b in groups.items():
  a=np.concatenate([np.asarray(x) for x in b]);lo=a.min(0);hi=a.max(0);# enlarge red umbrella to include source measured approximately 2.5m canopy
  if name=='red':lo[0]=min(lo[0],29.25);hi[0]=max(hi[0],31.75);lo[1]=min(lo[1],-123.1);hi[1]=max(hi[1],-120.6);hi[2]=max(hi[2],.75)
  P=np.array([[x,z,-y] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]]);a=(P-C)@R.T;uv=a[:,:2]/np.maximum(a[:,2,None],.01);r2=(uv*uv).sum(1);uv*=1+k1*r2[:,None]+k2*r2[:,None]**2;uv=uv*[fx,fy]+[cx,cy];box=[float(uv[:,0].min()),float(uv[:,1].min()),float(uv[:,0].max()),float(uv[:,1].max())];g.rectangle(tuple(box),outline='orange' if name=='red' else 'cyan',width=2);g.text((box[0]+5,box[1]+4),name+' dusk vendor bounds',fill='white');row['projectedBounds'][name]=box
 im.thumbnail((768,405));x=(j%2)*768;y=(j//2)*415;proof.paste(im,(x,y));dr.text((x+5,y+390),f'2025 TRAIN source {i}, projected 2026 temporary activity bounds',fill='white');rows.append(row)
proof.save(o/'day-activity-evidence-1370-private.jpg',quality=94);rep={'trainingRows':rows,'observation':'The original central red umbrella and small blue cart at x30–32, z121–126 are absent in these three 2025 DAY TRAIN views. Different capture dates; remove only from day appearance candidate, not permanent geometry or real dusk survey. Other vendor locations not assessed.'};(o/'evidence-1370-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
