// Quality selection is intentionally independent of the walk simulation.
export function adaptiveScale(current,maximum,fps){
 const min=Math.min(.75,maximum);
 if(fps<28)return Math.max(min,Math.round(current*.83*100)/100);
 if(fps>55)return Math.min(maximum,Math.round((current+.08)*100)/100);
 return current;
}
export function reflectionDue({framesSince,positionDelta,angularDelta,quality}){
 if(quality==='high')return true;
 return framesSince>=3||positionDelta>.18||angularDelta>.018;
}
