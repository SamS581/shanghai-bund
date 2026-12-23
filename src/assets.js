// The normal Vite app loads local static assets. The portable builder instead
// supplies the exact same bytes as data URIs before the inline module executes.
export function assetUrl(path){
 return window.__bundAssets?.[path]??(import.meta.env.BASE_URL+path);
}
