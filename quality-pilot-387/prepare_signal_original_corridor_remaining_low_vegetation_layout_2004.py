"""Fit bounded low vegetation mounds to source-supported cells along the
landward edge. Split continuous observed beds into overlapping volumes;
do not infer a hedge through missing source depth."""
import json,numpy as np
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-remaining-low-vegetation-colored-private.npz');V=D['world'];s=D['station'];lat=D['lateralFromEdgeM'];h=D['heightAboveDeckEdgeM'];views=D['views'];colors=D['color']/255;validColor=D['supported'];G=[json.load(open(R/f'original-corridor-{r}-refined-deck-private.json'))for r in ('fourth','fifth','sixth')];edge=np.concatenate([np.asarray(g['landedge'])if j==0 else np.asarray(g['landedge'])[1:]for j,g in enumerate(G)]);ss=np.concatenate([np.linspace(g['stationStart'],g['stationEnd'],len(g['landedge']))if j==0 else np.linspace(g['stationStart'],g['stationEnd'],len(g['landedge']))[1:]for j,g in enumerate(G)])
out=[]
for station in np.arange(ss[0]+1,ss[-1],1.85):
 a=(abs(s-station)<1.1); 
 if a.sum()<25:continue
 for cross in np.arange(-1.,10.,1.5):
  m=a&(abs(lat-cross)<.88)&(h>.10)&(h<3.2)
  if m.sum()<25 or np.median(views[m])<2:continue
  # Center and span based on actual observed support, not a row of identical spheres.
  Q=V[m];center=np.median(Q,axis=0);k=int(np.argmin(abs(ss-station)));d=edge[min(k+3,len(edge)-1),:2]-edge[max(k-3,0),:2];d/=np.linalg.norm(d).clip(1e-8);u=np.array([-d[1],d[0]]);p=Q[:,:2]-center[:2];ext=np.percentile(p@d,[8,92]);ext2=np.percentile(p@u,[8,92]);z=np.percentile(Q[:,2],[8,92]);rx=max(.48,min(1.20,(ext[1]-ext[0])*.64));ry=max(.38,min(1.10,(ext2[1]-ext2[0])*.70))
  if z[1]-z[0]<.16:continue
  col=np.median(colors[m&validColor],axis=0)if (m&validColor).sum()>=6 else np.median(colors[m],axis=0)
  out.append(dict(station=float(station),centerXY=center[:2].tolist(),sourceBottomZ=float(z[0]),sourceTopZ=float(z[1]),deckEdgeZ=float(edge[k,2]),along=d.tolist(),radiiM=[float(rx),float(ry)],colorSRGB=col.tolist(),sourceCells=int(m.sum()),colorSupport=int((m&validColor).sum()),medianViews=float(np.median(views[m])),lateralFromEdgeM=float(np.median(lat[m]))))
(R/'original-corridor-remaining-low-vegetation-layout-private.json').write_text(json.dumps(out,indent=2));print('source anchored mound candidates',len(out),'summed supports',sum(q['sourceCells']for q in out),'station',out[0]['station'],out[-1]['station'])
