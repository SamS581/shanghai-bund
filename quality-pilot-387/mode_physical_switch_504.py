"""Maintain selected optional material and observed mode switches."""
from pathlib import Path
exec(compile((Path.cwd()/'quality-pilot-387/mode_physical_switch_483.py').read_text(),'prior_modes','exec'))
prior_mode_504=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_504(mode,enable_near,enable_day_ground)
 ma=bpy.data.materials.get('rough Huangpu water')
 if ma:
  q=ma.node_tree.nodes.get('Water physical dusk albedo toggle 499')
  if q:q.inputs[0].default_value=float(mode=='dusk')

# 551: Photo-derived pier detail comes only from dusk training capture.
prior_mode_551=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_551(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.name.startswith('546 observed pier face ') and ma.use_nodes:
   g=ma.node_tree.nodes.get('551 dusk-only observed pier blend')
   if g:g.inputs[1].default_value=float(mode=='dusk')

# 561: survey-specific vendor cart lights, consistent with original mode switch.
prior_mode_561=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_561(mode,enable_near,enable_day_ground)
 for o in bpy.data.objects:
  if o.type=='LIGHT' and o.name.startswith('561 ') and 'vendor display light' in o.name:
   o.data.energy=0 if mode=='day' else (14 if 'blue' in o.name else 11)

# 566 representative cargo vessel: navigation lamps obey scene lighting.
prior_mode_566=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_566(mode,enable_near,enable_day_ground)
 ma=bpy.data.materials.get('566 barge navigation lamp')
 if ma and ma.use_nodes:
  bs=ma.node_tree.nodes.get('Principled BSDF')
  if bs:bs.inputs['Emission Strength'].default_value=0. if mode=='day' else (.65 if mode=='dusk' else 2.)

# 579: selected stationary inferred west-side indirect illumination, night-only.
prior_mode_579=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_579(mode,enable_near,enable_day_ground)
 for o in bpy.data.objects:
  if o.type=='LIGHT' and o.name.startswith('579 inferred urban facade spill'):
   o.data.energy=float(o.get('night_energy_inferred',700.)) if mode=='night' else 0.
   o.hide_render=(mode!='night')

# 580: masked true-photo day-only landmark radiance. No source contribution
# in dusk/night; physically corrected geometry persists in all modes.
prior_mode_580=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_580(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('landmark 580 '):
   q=ma.node_tree.nodes.get('580 day north observed facade toggle')
   if q:q.outputs[0].default_value=float(mode=='day')

# 584: 2025 direct night observations on fixed modeled west landmark surfaces.
prior_mode_584=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_584(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes:continue
  for q in ma.node_tree.nodes:
   if q.name.startswith('584 night north observed facade toggle') or q.name=='584 Bank hip roof night illumination':
    q.outputs[0].default_value=float(mode=='night')

# 590: bounded measured-neighborhood foliage core, actual dusk radiance blend.
prior_mode_590=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_590(mode,enable_near,enable_day_ground)
 ma=bpy.data.materials.get('590 dark evergreen core observed dusk radiance')
 if ma and ma.use_nodes:
  q=ma.node_tree.nodes.get('590 dusk foliage core observed toggle')
  if q:q.outputs[0].default_value=.5 if mode=='dusk' else 0.

# 595: supported actual photo radiance on bounded 3D canopy facets.
prior_mode_595=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_595(mode,enable_near,enable_day_ground)
 ma=bpy.data.materials.get('595 actual masked 3D foliage surface')
 if ma and ma.use_nodes:
  q=ma.node_tree.nodes.get('595 native foliage dusk radiance toggle')
  if q:q.outputs[0].default_value=.80 if mode=='dusk' else 0.

# 603: source-specific registered daylight on existing authored architecture.
prior_mode_603=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_603(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('landmark 603 true day architecture'):
   q=ma.node_tree.nodes.get('603 observed day architecture toggle')
   if q:q.outputs[0].default_value=float(mode=='day')

# 617: fixed measured Customs tower with real photo walls; reversible
# photo radiance and separate physical luminous clock disks at dusk/night.
prior_mode_617=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_617(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('617 '):
   for key,val in [('617 true day radiance',float(mode=='day')),('617 true dusk radiance',float(mode=='dusk')),('617 night masonry glow',.25 if mode=='night' else 0.)]:
    q=ma.node_tree.nodes.get(key)
    if q:q.outputs[0].default_value=val
 for o in bpy.data.objects:
  if o.name.startswith('landmark 178407318 part 617 luminous dial'):
   o.hide_render=mode=='day'

# 623: measured HSBC curved roof, observed dusk color and modeled night wash.
prior_mode_623=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_623(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('623 '):
   for key,val in [('623 actual dusk roof radiance',float(mode=='dusk')),('623 night architectural glow',.18 if mode=='night' else 0.)]:
    q=ma.node_tree.nodes.get(key)
    if q:q.outputs[0].default_value=val

# 628: calibrated dusk-only fallback for newly measured masonry.
prior_mode_628=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_628(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('617 '):
   q=ma.node_tree.nodes.get('628 calibrated dusk stone')
   if q:q.outputs[0].default_value=.78 if mode=='dusk' else 0.

# 636: observed true podium dusk texture and physical night masonry.
prior_mode_636=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_636(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('636 '):
   for name,val in [('636 actual podium dusk',float(mode=='dusk')),('636 podium night illumination',.20 if mode=='night' else 0.)]:
    q=ma.node_tree.nodes.get(name)
    if q:q.outputs[0].default_value=val

# 643: fixed octagonal drum with actual photo material and dusk calibration.
prior_mode_643=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_643(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('643 '):
   for key,val in [('643 night stone wash',.18 if mode=='night' else 0.),('643 true day drum',float(mode=='day')),('643 calibrated dusk drum',float(mode=='dusk'))]:
    q=ma.node_tree.nodes.get(key)
    if q:q.outputs[0].default_value=val

# 650: actual measured stone portico with training source tone.
prior_mode_650=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_650(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('650 '):
   for key,val in [('650 column dusk observed tone',.60 if mode=='dusk' else 0.),('650 column night stone wash',.20 if mode=='night' else 0.)]:
    q=ma.node_tree.nodes.get(key)
    if q:q.outputs[0].default_value=val

# 654: source color on actual physical shafts, not projected onto old facade.
prior_mode_654=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_654(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes or not ma.name.startswith('654 '):continue
  q=ma.node_tree.nodes.get('650 column dusk observed tone')
  if q:q.outputs[0].default_value=.35 if mode=='dusk' else 0.
  q=ma.node_tree.nodes.get('650 column night stone wash')
  if q:q.outputs[0].default_value=.20 if mode=='night' else 0.
  q=ma.node_tree.nodes.get('654 observed shaft texture dusk')
  if q:q.outputs[0].default_value=.60 if mode=='dusk' else 0.

# 657: measured flank facade with native observed dusk radiance.
prior_mode_657=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_657(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith(('657 ','landmark 657 ')):
   q=ma.node_tree.nodes.get('657 native facade dusk')
   if q:q.outputs[0].default_value=.95 if mode=='dusk' else 0.
   q=ma.node_tree.nodes.get('603 observed day architecture toggle')
   if q:q.outputs[0].default_value=float(mode=='day')

# 660: actual oblique 2025 night tower face UV, bounded inferred illumination.
prior_mode_660=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_660(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes:
   q=ma.node_tree.nodes.get('660 night only')
   if q:q.outputs[0].default_value=float(mode=='night')

# 666: measured Customs facade window plane, actual static native dusk color.
prior_mode_666=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_666(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('landmark 666 '):
   q=ma.node_tree.nodes.get('666 native facade dusk')
   if q:q.outputs[0].default_value=.95 if mode=='dusk' else 0.
   q=ma.node_tree.nodes.get('603 observed day architecture toggle')
   if q:q.outputs[0].default_value=float(mode=='day')

# 679: full measured Customs main body, physically recessed windows and
# actual bounded dusk radiance, separate daylight and inferred night wash.
prior_mode_679=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_679(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes:continue
  for q in ma.node_tree.nodes:
   if q.name.startswith('679 ') and q.name.endswith(' dusk'):
    q.outputs[0].default_value=float(q.get('targetDuskWeight',.9)) if mode=='dusk' else 0.
   elif q.name=='679 inferred night wash':q.outputs[0].default_value=float(q.get('nightWeight',.3)) if mode=='night' else 0.
  if ma.name.startswith('landmark 679 east observed remapped'):
   q=ma.node_tree.nodes.get('603 observed day architecture toggle')
   if q:q.outputs[0].default_value=float(mode=='day')

# 682: direct licensed east body day/night texture and partial north daylight
prior_mode_682=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_682(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes:continue
  for q in ma.node_tree.nodes:
   if q.name.startswith('682 observed '):
    q.outputs[0].default_value=float(q.get('modeWeight',.8)) if q.name.endswith(mode) else 0.

# 687: physical roof cap pavilions with actual native dusk color.
prior_mode_687=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_687(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes or not ma.name.startswith('687 '):continue
  q=ma.node_tree.nodes.get('687 inferred night wash')
  if q:q.outputs[0].default_value=float(q.get('nightWeight',.5)) if mode=='night' else 0.
  q=ma.node_tree.nodes.get('687 observed dusk')
  if q:q.outputs[0].default_value=float(q.get('targetDuskWeight',.83)) if mode=='dusk' else 0.

# 700: separately observed native Art Deco front appearance on the new body.
prior_mode_700=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_700(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes or not ma.name.startswith('700 '):continue
  for q in ma.node_tree.nodes:
   if q.name.startswith('700 observed '):q.outputs[0].default_value=float(q.get('modeWeight',.85)) if q.name.endswith(mode) else 0.
   elif q.name=='700 inferred night wash':q.outputs[0].default_value=float(q.get('nightWeight',.12)) if mode=='night' else 0.

# 714: physical adjacent white historic frontage. Dusk is observed; day and
# night inferred until separately aligned source imagery is available.
prior_mode_714=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_714(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes or not ma.name.startswith('714 '):continue
  q=ma.node_tree.nodes.get('714 observed dusk')
  if q:q.outputs[0].default_value=.94 if mode=='dusk' else 0.
  q=ma.node_tree.nodes.get('714 inferred night')
  if q:q.outputs[0].default_value=float(q.get('nightWeight',.04)) if mode=='night' else 0.

# 733: physical street texture, anonymous vehicle lamp emissions, inferred
# warm street lighting. Day retains real surfaces, lights off.
prior_mode_733=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_733(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes or not ma.name.startswith('730 '):continue
  q=ma.node_tree.nodes.get('730 traffic lamp strength')
  if q:q.outputs[0].default_value=float(q.get(mode,0.))
 for la in bpy.data.lights:
  if la.name.startswith('733 inferred street pool'):la.energy=float(la.get(mode,0.))

# 742: central measured 3D foliage shell, separate actual dusk radiance.
prior_mode_742=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_742(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes:
   q=ma.node_tree.nodes.get('742 measured dusk foliage')
   if q:q.outputs[0].default_value=.95 if mode=='dusk' else 0.

# 751: localized solid garden ledge, actual corroborated dusk surface.
prior_mode_751=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_751(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name=='751 photo-supported stone seat':
   q=ma.node_tree.nodes.get('751 observed seat dusk')
   if q:q.outputs[0].default_value=.80 if mode=='dusk' else 0.

# 753: physical individual leaf geometry, training-derived dusk color.
prior_mode_753=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_753(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('753 physical leaf tone'):
   q=ma.node_tree.nodes.get('753 training leaf dusk')
   if q:q.outputs[0].default_value=.80 if mode=='dusk' else 0.

# 761 lower-street observed emitting points, physically inferred wattage.
prior_mode_761=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_761(mode,enable_near,enable_day_ground)
 for o in bpy.data.objects:
  if o.type=='LIGHT' and o.name.startswith('761 actual-position street lamp light'):
   o.data.energy=0. if mode=='day' else 300. if mode=='dusk' else 540.
 m=bpy.data.materials.get('761 warm street lamp glass')
 if m and m.use_nodes:m.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value=0. if mode=='day' else 7.5 if mode=='dusk' else 14.

# 765 northern experimental physical individual leaf geometry.
prior_mode_765=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_765(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('765 physical leaf tone'):
   q=ma.node_tree.nodes.get('765 training leaf dusk')
   if q:q.outputs[0].default_value=.80 if mode=='dusk' else 0.

# 775 northern further physical-leaf density experimental layer.
prior_mode_775=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_775(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('775 physical leaf tone'):
   q=ma.node_tree.nodes.get('775 training leaf dusk')
   if q:q.outputs[0].default_value=.80 if mode=='dusk' else 0.

# 777 inferred day material transfer, never mix dusk source radiance into
# the physical daylight emission. Dusk and night remain prior materials.
prior_mode_777=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_777(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('714 '):
   q=ma.node_tree.nodes.get('777 inferred day facade albedo')
   if q:q.outputs[0].default_value=1. if mode=='day' else 0.

# 781: separate observed historic daylight rectification, never used at dusk/night.
prior_mode_781=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_781(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('714 '):
   q=ma.node_tree.nodes.get('781 observed daylight only')
   if q:q.outputs[0].default_value=.80 if mode=='day' else 0.

# 783: exact white facade 2024 observed nighttime radiance, separate from
# the historic daytime texture and measured dusk material.
prior_mode_783=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_783(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('714 '):
   q=ma.node_tree.nodes.get('783 observed night only')
   if q:q.outputs[0].default_value=.86 if mode=='night' else 0.

# 789: physical volume foliage analogue in existing bounded support.
prior_mode_789=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_789(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('789 physical leaf tone'):
   q=ma.node_tree.nodes.get('789 training leaf dusk')
   if q:q.outputs[0].default_value=.80 if mode=='dusk' else 0.

# 796: Russo-Chinese Bank separate licensed photographic front modes.
prior_mode_796=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_796(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes or not ma.name.startswith('796 '):continue
  for q in ma.node_tree.nodes:
   if q.name.startswith('796 observed '):q.outputs[0].default_value=float(q.get('modeWeight',.7)) if q.name.endswith(mode) else 0.
   elif q.name=='796 inferred night':q.outputs[0].default_value=float(q.get('nightWeight',.1)) if mode=='night' else 0.

# 810: visibility-carved, spatially varying physical leaves.
prior_mode_810=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_810(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('810 physical leaf tone'):
   q=ma.node_tree.nodes.get('810 training leaf dusk')
   if q:q.outputs[0].default_value=.80 if mode=='dusk' else 0.

# 819: inferred physically shaded northern stairs with three triangulated lamps.
prior_mode_819=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_819(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('819 '):
   q=ma.node_tree.nodes.get('819 mode light strength')
   if q:q.outputs[0].default_value={'day':0.,'dusk':2.5,'night':4.0}[mode]
 for o in bpy.data.objects:
  if o.type=='LIGHT' and o.name.startswith('819 physical stair warm pool'):
   o.data.energy=0. if mode=='day' else float(o.data.get(mode,8.))

# 821: physically grounded lower-road traffic extension, inferred light pools.
prior_mode_821=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_821(mode,enable_near,enable_day_ground)
 for la in bpy.data.lights:
  if la.name.startswith('821 inferred street pool'):la.energy=float(la.get(mode,0.))

# 826: photo-located north plaza lamps, estimated light output.
prior_mode_826=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_826(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('826 '):
   q=ma.node_tree.nodes.get('826 mode lamp emission')
   if q:q.outputs[0].default_value={'day':0.,'dusk':5.,'night':8.}[mode]
 for la in bpy.data.lights:
  if la.name.startswith('826 terrace measured-head inferred-power'):la.energy=float(la.get(mode,0.))

# 830: bounded true dusk native source color transfer (day/night untouched).
prior_mode_830=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_830(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes:continue
  for q in ma.node_tree.nodes:
   if q.name.startswith('830 dusk native north facade toggle'):q.outputs[0].default_value=1. if mode=='dusk' else 0.

# 833: fixed planar north stair radiance available for dusk; base stone is
# physically dark in all modes. No source photo colors at day/night.
prior_mode_833=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_833(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('833 '):
   q=ma.node_tree.nodes.get('833 native dusk stone toggle')
   if q:q.outputs[0].default_value=.78 if mode=='dusk' else 0.

# 835: measured retaining-wall warm luminaires, estimated directional pool.
prior_mode_835=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_835(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('835 '):
   q=ma.node_tree.nodes.get('835 wall lamp mode')
   if q:q.outputs[0].default_value=0 if mode=='day' else (6.0 if mode=='dusk' else 8.0)
 for la in bpy.data.lights:
  if la.name.startswith('835 outward warm step pool'):la.energy=float(la.get(mode,0.))
