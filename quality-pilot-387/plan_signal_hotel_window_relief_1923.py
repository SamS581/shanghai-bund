"""Training-only window relief plan on the strongest local hotel facade plane.
Window centres measured approximately in the fixed rectified primary atlas.
No holdout color/shape used; later scene ray and independent checks required.
"""
from pathlib import Path
import json,numpy as np
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-hotel-sharp-atlas-1921';O=J/'signal-hotel-window-relief-1923';O.mkdir(exist_ok=True)
R=json.load(open(A/'hotel-sharp-atlas-public.json'));u0,u1,y0,y1=R['uvBounds'];W,H=R['atlasWH']
# Approximate visible four by five repeating bays measured from the source-only atlas.
# Pixel y here is from image top, matching atlas display.
px=[57,111,166,222];py=[124,169,214,257,303]
us=[u0+(u1-u0)*v/W for v in px];ys=[y1-(y1-y0)*v/H for v in py]
winW=float((u1-u0)*29/W);winH=float((y1-y0)*25/H)
rep={'limits':'Manual approximate source-atlas bay grid, not surveyed individual window geometry. Plane is robust local hypothesis, physical relief design must be attached to actual existing hotel and independently rendered. No reserve used.','sourcePrimaryRow':R['primaryTrainingRow'],'wallCentreXZ':R['centreXZ'],'alongXZ':R['alongXZ'],'facingXZ':R['facingXZ'],'atlasUVBounds':R['uvBounds'],'columnU':us,'rowY':ys,'windowWidthM':winW,'windowHeightM':winH,'localPanelBoundsU':[min(us)-2.1,max(us)+2.1],'localPanelBoundsY':[min(ys)-1.9,max(ys)+1.9],'windowCount':len(us)*len(ys)}
(O/'hotel-relief-plan-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
