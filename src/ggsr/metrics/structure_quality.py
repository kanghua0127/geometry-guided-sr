import numpy as np
from scipy.ndimage import label,binary_dilation
from skimage.morphology import skeletonize
from skimage.feature import canny

def edge_f1(a,b,tolerance=2):
    """Fixed Canny sigma=1, thresholds .1/.2, one-to-one radius matching."""
    from scipy.spatial import cKDTree
    aa=np.argwhere(canny(a,sigma=1,low_threshold=.1,high_threshold=.2));bb=np.argwhere(canny(b,sigma=1,low_threshold=.1,high_threshold=.2))
    if not len(aa) or not len(bb):return float(len(aa)==len(bb))
    tree=cKDTree(bb);edges=tree.query_ball_point(aa,tolerance)
    # Deterministic distance-sorted greedy one-to-one matching; not maximum cardinality.
    rr=[];cc=[]
    for i,js in enumerate(edges):rr.extend([i]*len(js));cc.extend(js)
    rr=np.asarray(rr,dtype=np.int64);cc=np.asarray(cc,dtype=np.int64)
    distance=((aa[rr]-bb[cc])**2).sum(1)
    order=np.lexsort((cc,rr,distance));used_a=np.zeros(len(aa),dtype=bool);used_b=np.zeros(len(bb),dtype=bool);matched=0
    for e in order:
        i,j=rr[e],cc[e]
        if not used_a[i] and not used_b[j]:used_a[i]=used_b[j]=True;matched+=1
    return float(2*matched/(len(aa)+len(bb)))


def connectivity(pred,mask,graph,radius=3):
    threshold=(graph['foreground']+graph['background'])/510
    foreground=pred.mean(-1)<threshold if graph['foreground']<graph['background'] else pred.mean(-1)>threshold
    if not graph.get('primary_valid',True):return dict(positive_hits=0,positive_count=0,negative_hits=0,negative_count=0,negative_coverage=0,excluded_ambiguous=int(graph.get('difficulty')=='ambiguous'),excluded_raster=int(graph.get('exclusion_reason')=='gt_raster_anchor_inconsistent'))
    corridor=binary_dilation(mask>127,iterations=radius)
    def connected(pair,restrict):
        labels,_=label(skeletonize(foreground & corridor if restrict else foreground),structure=np.ones((3,3)))
        sets=[]
        for x,y in pair:
            x,y=round(x),round(y);v=labels[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1];sets.append(set(v.ravel())-{0})
        return bool(sets[0]&sets[1]),bool(sets[0] and sets[1])
    pos=[connected(p,True) for p in graph['positive']];neg=[connected(p,False) for p in graph['negative']]
    return dict(positive_hits=sum(x for x,_ in pos),positive_count=len(pos),negative_hits=sum(x for x,_ in neg),negative_count=len(neg),negative_coverage=sum(x for _,x in neg),excluded_ambiguous=0,excluded_raster=0)


def orientation_mae(a,b):
    import torch
    from ggsr.geometry.sobel_orientation import SobelOrientation
    def geometry(x):return SobelOrientation()(torch.from_numpy(x.transpose(2,0,1).copy()).float()[None])
    p,g=geometry(a),geometry(b)
    mask=(g['confidence']>.3)&(g['edge']>.03)
    dot=(p['tangent']*g['tangent']).sum(1,keepdim=True).abs().clamp(0,1)
    return float(torch.rad2deg(torch.acos(dot))[mask].mean()) if mask.any() else None
