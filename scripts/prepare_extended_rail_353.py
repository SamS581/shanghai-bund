"""Conservative multi-segment near-field rail pilot around four independently
checked southern piers. Use corroborated curve cells, bounded interpolation
and existing route prior in gaps, never claim unsupported route measured."""
from pathlib import Path
import json,os,shutil,numpy as np
from learn_native_rail_evidence_339 import ground,route
base=Path('release348');out=Path('extended-rail-browser-353');manifest=json.load(open(base/'Full-scene/scene-manifest.json'));old=manifest['railDetail']
p350=json.load(open('extended-piers-350/report.json'))['piers'];p351=json.load(open('extended-piers-351/report.json'))['piers'];P={p['id'][-1]:p for p in p350+p351}
# Additional holdout geometry with median under 12 native pixels;
# D and E explicitly rejected, no broad unobserved replacement.
intervals=[('A',25.,36.,'15-120'),('B',64.,77.,'15-120'),('C',151.,167.,'115-180'),('F',254.,272.,'175-278')]
lamps=[]
for f in ['mapillary-far-south-lamps','mapillary-next-south-lamps','mapillary-490-south-lamps']:
 lamps+=json.load(open('bund-progress/data/reconstruction/'+f+'.json'))['fixtures']
anc=np.array(sorted([q['pose']['cameraLocalM'] for q in route['views']],key=lambda p:p[2]));segments=[];piers=[]
for tag,lo,hi,block in intervals:
 data=json.load(open(f'native-rail-scan-340-{block}/curve.json'));pts=data['points'];z0=np.array([p['z'] for p in pts]);raw=np.array([p['x'] for p in pts]);pr=np.array([p['priorX'] for p in pts]);conf=np.array([p['confident'] for p in pts]);q=P[tag]
 z=np.linspace(lo,hi,int(round((hi-lo)/.15))+1)
 strong=z0[conf];distance=np.min(abs(z[:,None]-strong[None,:]),axis=1);t=np.clip((distance-1.)/2.5,0,1);w=1-t*t*(3-2*t)
 # Measured face provides an independent local spatial anchor.
 w=np.maximum(w,np.clip(1-(abs(z-q['frontCenterXZ'][1])-0.85)/.6,0,1))
 x=np.interp(z,z0,pr)*(1-w)+np.interp(z,z0,raw)*w;x=np.maximum(x,np.interp(z,anc[:,2],anc[:,0])+3.25)
 parts=[]
 fields=['id','frontCenterXZ','tangentAngleRad','widthM','heightM','depthM','mountWorldM','shadeAnchorZ','shadeWorldM']
 p={k:q[k] for k in fields};p['estimated']=False;parts.append(p)
 for l in lamps:
  xx,yy,zz=l['centerWorldM']
  if not(lo+.3<zz<hi-.3) or abs(zz-q['shadeAnchorZ'])<1.0:continue
  edge=float(np.interp(zz,z,x));diff=float(xx-edge)
  # Same visible repeated pier type, not a measured solid. Avoid using a
  # conflicting anchor if it lies far from the evidenced curve.
  if abs(diff)>.65:continue
  theta=float(np.arctan((np.interp(zz+.35,z,x)-np.interp(zz-.35,z,x))/.7));nx,nz=np.cos(theta),-np.sin(theta);cx=float(xx-.21*nx);cz=float(zz-.21*nz);h=1.10;my=float(ground(cx,cz)+h)
  parts.append({'id':f'estimated-pier-{zz:.2f}','frontCenterXZ':[cx,cz],'tangentAngleRad':theta,'widthM':1.5,'heightM':h,'depthM':.42,'mountWorldM':[float(xx),my,float(zz)],'shadeAnchorZ':float(zz),'estimated':True,'limits':'Repeated actual style, placement from existing triangulated shade; not individual corner fit.'})
 bins=[]
 if tag in ['A','B']:
  cx,cz=p['frontCenterXZ'];theta=p['tangentAngleRad'];nx,nz=np.cos(theta),-np.sin(theta);bx=float(cx-.35*nx);bz=float(cz-.35*nz)
  bins.append({'id':'estimated-bin-'+tag,'frontCenterXZ':[bx,bz],'angleRad':theta,'baseY':float(ground(bx,bz)+.17),'widthM':.91,'frontHeightM':.81,'depthM':.33,'lidRiseM':.14,'frontFile':old['bin']['frontFile'],'limits':'Actual duplicate bin observed in local photographs; dimensions/photo texture from matching measured z197 fixture, local placement approximate.'})
 supported=float(np.sum(distance<.45)*(z[1]-z[0]));seg={'id':tag,'rangeZ':[lo,hi],'blendM':1.,'heightM':data['heightM'],'curve':np.column_stack([z,x]).tolist(),'piers':parts,'bins':bins,'supportedRailM':min(hi-lo,supported),'priorBlendM':float(np.sum(w<.999)*(z[1]-z[0])),'limits':'Holdout-checked local top-rail path; 2+ training support where strong, bounded tapered blend to old path in weak gaps. Four actual fitted piers total; other repeated piers/bins explicitly estimated.'}
 segments.append(seg);piers+=parts;print(tag,lo,hi,'supported',supported,'piers',[(p['id'],p['estimated']) for p in parts])
new={**old,'version':3,'segments':segments,'limits':old['limits']+'; extra four validated southern local sections with measured and explicitly estimated fixtures, no northern changes'}
r={'coreLengthM':old['rangeZ'][1]-old['rangeZ'][0],'addedDetailedLengthM':sum(x['rangeZ'][1]-x['rangeZ'][0] for x in segments),'addedSupportedRailM':sum(x['supportedRailM'] for x in segments),'newMeasuredPiers':sum(not p['estimated'] for p in piers),'newEstimatedPiers':sum(p['estimated'] for p in piers),'segments':[{k:v for k,v in x.items() if k!='curve'} for x in segments],'limits':'Experimental local multi-segment profile, not full-route measured. Two failed independent pier fits excluded. Actual browser comparison required.'}
out.mkdir(exist_ok=True);(out/'profile-report.json').write_text(json.dumps(r,indent=2));(out/'rail-detail.json').write_text(json.dumps(new,indent=2))
for v in ['baseline','candidate']:
 fs=out/v/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
 for p in (base/'Full-scene').iterdir():
  if p.is_file() and not (fs/p.name).exists():os.link(p,fs/p.name)
 shutil.copyfile('bund-progress/dist-quality/Bund-quality-viewer.html',out/v/'Bund-quality-viewer.html')
 if v=='candidate':
  m=json.load(open(fs/'scene-manifest.json'));m['version']='0.353-candidate';m['railDetail']=new
  (fs/'scene-manifest.json').unlink();(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
 print(v,len(list(fs.iterdir())))
