"""Conservative training-only source qualification for metric facade atlases.

The same observed color must have one agreeing camera at least 5m on either
side along the capture route. A wide outlier cannot qualify closely spaced
agreeing cameras. All four bilinear source taps must refer to the same
visible geometric surface, not adjacent sky or foreground.
"""
import numpy as np

def valid_source_taps(uv, object_ids, radial_map, source_alpha, object_id,
                      distance, minimum_alpha=0.35):
    """True only when the four source taps are unoccluded, same-object,
    within the model's depth tolerance and inside the actual image.
    uv is in pixel-center coordinates, as used by the 1118 bake.
    """
    H, W = object_ids.shape
    x, y = uv[..., 0] - .5, uv[..., 1] - .5
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(distance)
    # Use a finite temporary coordinate before casting, then mask it out.
    safe_x = np.where(finite, np.clip(x, -1, W), 0)
    safe_y = np.where(finite, np.clip(y, -1, H), 0)
    x0 = np.floor(safe_x).astype(np.int32)
    y0 = np.floor(safe_y).astype(np.int32)
    eligible = finite & (x0 >= 0) & (y0 >= 0) & (x0 + 1 < W) & (y0 + 1 < H)
    tol = np.maximum(3., .008 * distance)
    for dy, dx in ((0,0), (0,1), (1,0), (1,1)):
        ix = np.clip(x0+dx, 0, W-1)
        iy = np.clip(y0+dy, 0, H-1)
        r = radial_map[iy, ix]
        eligible &= ((object_ids[iy, ix] == object_id) &
                     np.isfinite(r) & (np.abs(r-distance) < tol) &
                     (source_alpha[iy, ix] >= 255.*minimum_alpha))
    return eligible

def bracketed_middles(agree, camera_z, minimum_gap=5.0):
    """Conservative 3 independent source positions in the SAME agreement set.
    Return source-valid middle candidates, per-texel min/max camera position.
    """
    agree = np.asarray(agree, dtype=bool)
    z = np.asarray(camera_z, dtype=np.float32)
    assert agree.ndim >= 2 and len(z) == agree.shape[0]
    assert np.isfinite(z).all() and minimum_gap > 0
    z = z.reshape((len(z),)+(1,)*(agree.ndim-1))
    lo = np.min(np.where(agree,z,np.inf),axis=0)
    hi = np.max(np.where(agree,z,-np.inf),axis=0)
    middle = agree & (z-lo >= minimum_gap) & (hi-z >= minimum_gap)
    return middle, lo, hi

def choose_qualified_source(colors, weights, camera_z, median_limit=.115,
                            anchor_limit=.115, minimum_gap=5.0):
    """Choose fixed face-primary and local fallback only among possible
    three-view centers, then re-test actual RGB against two bracketing
    independent views; no averaging or synthetic texture.
    Return chosen source index, actual source RGB, final qualification mask,
    camera support count, and primary source index. The caller preserves old
    texture exactly where final qualification is false.
    """
    A = np.asarray(colors, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    assert A.shape[:-1] == w.shape and A.shape[-1] == 3
    valid = (w > 0) & np.isfinite(A).all(-1)
    # Replace invalid samples only in temporary working arrays.
    # NaN warnings on entirely unsupported texels are expected and suppressed.
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        med = np.nanmedian(np.where(valid[...,None],A,np.nan),axis=0)
    near_median = valid & (np.mean(np.abs(A-med[None]),-1) < median_limit)
    middle,_,_ = bracketed_middles(near_median,camera_z,minimum_gap)
    candidate_weight = np.where(middle,w,0)
    # Geometry weights determine one primary source for the entire face.
    primary = int(np.argmax(candidate_weight.reshape(len(w),-1).sum(1)))
    best = np.argmax(candidate_weight,axis=0)
    idx = np.where(middle[primary],primary,best)
    pix = np.indices(idx.shape)
    def check(indices):
        rgb = A[(indices,*pix)]
        near = near_median & (np.mean(np.abs(A-rgb[None]),-1) < anchor_limit)
        anchored,_,_ = bracketed_middles(near,camera_z,minimum_gap)
        return rgb, anchored[(indices,*pix)], near.sum(0)
    actual, keep, support = check(idx)
    # A median-near primary may not have two similar actual colors.
    # Try the next strongest middle source once, without blending. If even
    # that fails, leave the frozen prior. This avoids unsafe substitutions.
    if np.any(~keep & middle.any(0)):
        alternate_weight = candidate_weight.copy()
        alternate_weight[(idx,*pix)] = 0
        alternate = np.argmax(alternate_weight,axis=0)
        rgb2, keep2, support2 = check(alternate)
        use = (~keep) & (alternate_weight[(alternate,*pix)]>0) & keep2
        idx = np.where(use,alternate,idx)
        actual = np.where(use[...,None],rgb2,actual)
        support = np.where(use,support2,support)
        keep |= use
    return idx, actual, keep, support, primary
