"""Use the training-only 2026 source #3 whole-stone luminance and actual
renderer dynamic range, not reserve photograph colors, to set a second
inferred floodlight power. Diagnostic region fixed from prior evaluation.
No photometric/optics absolute calibration."""
from pathlib import Path
from PIL import Image
import numpy as np,json
p=Path('quality-pilot-387/modern-west-night-1187');d=p/'actual';M=np.asarray(Image.open(d/'west-00-HSBC-main-mask.png'))>0;ref=json.load(open(p/'hsbc-warm-1192-public.json'))
lum=lambda a:a@np.array([.2126,.7152,.0722])
def rendered(v):
 a=np.asarray(Image.open(d/v/'west-00-oidn.png').convert('RGB'),dtype='f4')/255;return a[M]
a,b=rendered('projected'),rendered('warm');linear=lambda x:np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
target=float(np.mean([ref['regions'][k]['wholeRegionLumQuantiles'][1] for k in ['upperFacade','lowerFacade','centralPortico']]));base=float(np.median(lum(a)));bright=float(np.median(lum(b)));power=float(np.clip((linear(target)-linear(base))/max(linear(bright)-linear(base),1e-6),.2,.8));choice=round(power,2)
r={'trainingOnlyMedianStoneLuminanceTargetSRGB':target,'priorRenderMedianLuminanceSRGB':base,'firstWarmRenderMedianLuminanceSRGB':bright,'firstWarmRenderNearClippedPixelFraction':float((b.max(1)>.96).mean()),'calculatedRelativeLightPower':power,'chosenPowerMultiplier':choice,'warmerColorExponent':.82,'limits':'Power interpolation from actual renderer values and separate training-only stone appearance; source tone mapping and incomplete geometry make exposure approximate. No reference colors from modern reserves used to derive power; re-test actual images independently and on walking eye.'};(p/'hsbc-balanced-1201-public.json').write_text(json.dumps(r,indent=2));print(r)
