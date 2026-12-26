"""Procedural floodwall LED brightness pattern. No training photograph
pixels embedded. Approximate repeated luminous apertures based on 1197
source measurements; color is a selectable inferred night state."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387');d=p/'floodwall-night-1196';r=json.load(open(d/'floodwall-light-1197-public.json'));P=json.load(open(d/'panel-stations-1197-private.json'));rail=np.asarray(json.load(open(p/'rail-crest-current-549-private.json')))
z0,z1=float(rail[0,0]),float(rail[-1,0]);period=r['source03Metrics']['medianCenterGapM'];width=r['source03Metrics']['medianPanelWidthM'];anchors=sorted([(q['centerStationM'],q['approxWidthM'],'approx source03') for q in P['source03']]);first,last=anchors[0][0],anchors[-1][0];peak=np.array(P['source00PeakStationM'])
# Explicitly extrapolated repetitions outside the earlier approximate source03
# extent. Align southern phase gently with source00's observed luminous peaks
# (animated phase, not exact hardware positions).
for c in np.arange(first-period,z0-width,-period):anchors.append((float(c),float(width),'inferred north repetition'))
for c in np.arange(last+period,z1+width,period):
 if len(peak):
  near=peak[np.argmin(abs(peak-c))]
  if abs(near-c)<5:c=.65*c+.35*near
 anchors.append((float(c),float(width),'inferred south repetition / source00 phase cue'))
anchors.sort();W,H=8192,192;z=np.linspace(z0,z1,W);v=np.linspace(1,0,H);Z,V=np.meshgrid(z,v);A=np.zeros((H,W),'f4');rng=np.random.default_rng(1198)
for center,w,role in anchors:
 # slight downward curved luminous curtain, not extruded water. Shape/edge
 # softness and vertical brightness vary across each actual panel segment.
 half=w*.5*(.80+.20*np.sqrt(np.maximum(V,0)));shift=(1-V)*rng.uniform(-.55,.55)+.25*np.sin(V*np.pi)
 q=np.abs(Z-center-shift);edge=np.clip((half-q)/1.05,0,1);edge=edge*edge*(3-2*edge)
 col=rng.uniform(.72,1.0);A=np.maximum(A,edge*col)
# narrow irregular vertical LED streaks, not photographic texture fragments.
n=gaussian_filter1d(rng.random(W),1.2);n=(n-n.min())/max(1e-8,n.max()-n.min());fine=.38+.62*n
rip=.78+.22*np.sin(Z*5.7+V*13.1+.5*np.sin(Z*1.7))
height=np.clip(V/.08,0,1)*np.clip((1-V)/.06,0,1)*(.60+.40*np.sqrt(V))
I=np.clip(A*fine[None,:]*rip*height,0,1);X=np.interp(z,rail[:,0],rail[:,1])+.4;Xnorm=np.broadcast_to((X+50)/200,I.shape);B=np.zeros_like(I);tex=np.stack([I,Xnorm,B],-1)
Image.fromarray(np.uint8(np.clip(tex,0,1)*255+.5)).save(d/'floodwall-led-1198-rgb.png')
# Preview color state and inferred pattern, not a render.
blue=np.asarray(r['source04BlueNormalizedLinear']);view=np.uint8(np.clip(((I[...,None]*blue[None,None,:]).clip(0,1))**(1/2.2),0,1)*255);Image.fromarray(view).resize((1500,150)).save(d/'floodwall-led-1198-pattern-private.png')
rep={'stationMinM':z0,'stationMaxM':z1,'panelCount':len(anchors),'approxSource03Panels':sum(x[2]=='approx source03' for x in anchors),'inferredRepeats':sum(x[2]!='approx source03' for x in anchors),'medianPeriodM':period,'medianWidthM':width,'colorBlueNormalizedLinear':blue.tolist(),'programTextureSize':[W,H],'limits':'Procedural LED interpretation anchored to approximate source03 panel intervals and source00 luminous phase peaks. Unmeasured extensions explicitly inferred, no real waterfalls, source photo pixels never embedded. Applicable to existing physical wall only, not new walkable geometry.'}
(d/'pattern-1198-public.json').write_text(json.dumps(rep,indent=2));(d/'panels-1198-private.json').write_text(json.dumps(anchors,indent=2));print(rep)
