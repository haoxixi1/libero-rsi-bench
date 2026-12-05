"""Evaluate physical progress using measurements emitted by the frozen sensory/skill layer.

The candidate receives no observer, stage setter, file handle or stage result. Missing
measurements yield UNKNOWN. A positive stage is a development signal, separate from
either official LIBERO success flag.
"""
from copy import deepcopy
import math
import re

if __package__:
    from .package_evidence import joined_package_words
else:
    from package_evidence import joined_package_words

PASS, FAIL, UNKNOWN = "PASS", "FAIL", "UNKNOWN"
TARGETS = {"spatial":("black bowl",), "object":("alphabet soup",),
           "goal":("middle drawer handle",), "long":("alphabet soup","tomato sauce")}
ALIASES = {"bowl":"black bowl", "black bowl between plate and ramekin":"black bowl",
           "drawer handle":"middle drawer handle","middle handle":"middle drawer handle",
           "middle drawer":"middle drawer handle","alphabet soup can":"alphabet soup",
           "tomato sauce can":"tomato sauce"}
POSITION_TOLERANCE_M=0.012
ROTATION_TOLERANCE_RAD=0.08


def numeric(x):
    return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x)


def vector(x,n):
    return list(x) if isinstance(x,(list,tuple)) and len(x)==n and all(numeric(v) for v in x) else None


def require(*facts):
    if any(v is False for v in facts): return FAIL
    if any(v is None for v in facts): return UNKNOWN
    return PASS


def inside(point,hull):
    p=vector(point,2)
    if p is None or not isinstance(hull,(list,tuple)) or len(hull)<3 or not all(vector(v,2) for v in hull):
        return None
    # Hull must be a consistently ordered convex perimeter in world XY.
    ds=[(b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])
        for a,b in zip(hull,list(hull[1:])+[hull[0]])]
    area=sum(p1[0]*p2[1]-p1[1]*p2[0] for p1,p2 in zip(hull,list(hull[1:])+[hull[0]]))
    if abs(area)<1e-8: return None
    return all(v>=-1e-9 for v in ds) if area>0 else all(v<=1e-9 for v in ds)


def between(v,lo,hi):
    return lo<=v<=hi if numeric(v) else None


def flag(e,k):
    return e.get(k) if type(e.get(k)) is bool else None


def contact(e):
    actual,target=vector(e.get("eef_xyz"),3),vector(e.get("goal_xyz"),3)
    a,b=vector(e.get("eef_quat_xyzw"),4),vector(e.get("goal_quat_xyzw"),4)
    angle=None
    if a and b:
        norm=math.sqrt(sum(v*v for v in a)*sum(v*v for v in b))
        if norm>1e-9:angle=2*math.acos(min(1,abs(sum(x*y for x,y in zip(a,b))/norm)))
    return require(flag(e,"path_clear"),flag(e,"ik_checked"),
                   math.dist(actual,target)<=POSITION_TOLERANCE_M if actual and target else None,
                   between(angle,0,ROTATION_TOLERANCE_RAD))


def measured_rim_lift(e):
    proof=e.get("rim_motion")
    if not isinstance(proof,dict):return UNKNOWN
    if (e.get("query")!="black bowl" or proof.get("source_camera")!="agentview" or
            not e.get("track_id") or proof.get("source_id")!=e["track_id"] or proof.get("raised_id")!=e["track_id"]):
        return FAIL
    def cloud(name):
        values=proof.get(name)
        if not isinstance(values,list) or not 32<=len(values)<=128:return None
        return values if all(vector(v,3) is not None for v in values) else None
    a,b=cloud("before_surface_xyz"),cloud("after_surface_xyz")
    most=("source_step","upper_rim_points","close_pose_residual_m","close_pose_angle_rad","before_opening_m",
          "at_close_opening_m","expected_rim_width_m")
    if not a or not b or any(not numeric(proof.get(k)) for k in most):return UNKNOWN
    initial=vector(e.get("eef_before_xyz"),3);final=vector(e.get("eef_after_xyz"),3)
    span=vector(proof.get("patch_span_m"),3);band=vector(e.get("below_interval_m"),2)
    if not initial or not final or not span or any(not numeric(e.get(k)) for k in ("step","opening_m","table_z_m")):return UNKNOWN
    def quant(series,f):
        ordered=sorted(series);rank=(len(ordered)-1)*f;i=int(rank);j=min(i+1,len(ordered)-1)
        return ordered[i]+(rank-i)*(ordered[j]-ordered[i])
    def quant_point(pts,f):return [quant([v[k] for v in pts],f) for k in range(3)]
    def sub(l,r):return [x-y for x,y in zip(l,r)]
    mid=sub(quant_point(b,.5),quant_point(a,.5));hand=sub(final,initial)
    low0,low1=[quant_point(v,.03)[2] for v in (a,b)]
    heights=[quant_point(b,f)[2]-quant_point(a,f)[2] for f in (.03,.15,.85)]
    ext=[[(x+y)/2 for x,y in zip(quant_point(v,.03),quant_point(v,.97))] for v in (a,b)]
    shift=sub(ext[1],ext[0]);support=e["table_z_m"]
    expected=support+shift[2];observed=low1-low0+support
    below=[final[2]-max(observed,expected)-.006,final[2]-min(observed,expected)+.006]
    width=proof["expected_rim_width_m"];closed=proof["at_close_opening_m"];jaw=e["opening_m"]
    ok=(0<=proof["source_step"]<e["step"] and proof["upper_rim_points"]>=6 and span[0]>=.008 and 0<=span[1]<=.022
        and .001<=width<=.022 and 0<=proof["close_pose_residual_m"]<=POSITION_TOLERANCE_M and
        0<=proof["close_pose_angle_rad"]<=ROTATION_TOLERANCE_RAD and closed+.012<proof["before_opening_m"]<=.095 and
        .0015<closed<min(.079,width+.013) and .0015<jaw<min(.079,width+.013) and min(mid[2],hand[2],shift[2])>=.015 and
        math.dist(mid,hand)<=.018 and math.dist(shift,hand)<=.025 and min(heights)>=.008 and
        max(abs(h-mid[2]) for h in heights)<=.014 and -.008<=low0-support<=.025 and
        abs(observed-expected)<=.016 and -.018<=below[0]<=below[1]<=.16)
    if not ok:return FAIL
    if band is None:return UNKNOWN
    if math.dist(band,below)>=.0001:return FAIL
    predicted=[[u+d for u,d in zip(v,mid)] for v in a]
    dense=all(quant([min(math.dist(v,w) for w in second) for v in first],.60)<=.010
              for first,second in ((predicted,b),(b,predicted)))
    return require(dense,flag(e,"same_id"),flag(e,"contact_verified"))


def lift(e):
    if e.get("evidence_mode")=="rim_motion":return measured_rim_lift(e)
    raw=[vector(e.get(k),3) for k in ("object_before_xyz","object_after_xyz","eef_before_xyz","eef_after_xyz")]
    geom=None
    if all(raw) and numeric(e.get("table_z_m")):
        p,q,a,b=raw
        dob=[q[i]-p[i] for i in range(3)];dhand=[b[i]-a[i] for i in range(3)]
        geom=dob[2]>=0.015 and dhand[2]>=0.015 and q[2]>e["table_z_m"] and math.dist(dob,dhand)<=0.025
    below=vector(e.get("below_interval_m"),2)
    return require(geom,flag(e,"same_id"),flag(e,"wrist_between"),flag(e,"closed_wrist"),flag(e,"contact_verified"),
                   between(e.get("opening_m"),.0015,.079),-.018<=below[0]<=below[1]<=.16 if below else None,
                   -.008<=e["source_bottom_z"]-e["table_z_m"]<=.025 if numeric(e.get("source_bottom_z")) and numeric(e.get("table_z_m")) else None)


def delivery(e):
    a,b=vector(e.get("eef_xyz"),3),vector(e.get("goal_xyz"),3)
    gap=vector(e.get("bottom_gap_interval_m"),2)
    radius,margin=e.get("object_radius_m"),e.get("container_margin_m")
    return require(bool(e["container_id"]) if isinstance(e.get("container_id"),str) else None,
                   inside(e.get("object_xy"),e.get("container_hull_xy")),
                   margin>=radius+.002 if numeric(radius) and numeric(margin) and radius>0 else None,
                   math.dist(a,b)<=POSITION_TOLERANCE_M if a and b else None,
                   -.008<=gap[0]<=gap[1]<=.04 if gap else None,
                   flag(e,"opening_path_clear"),flag(e,"wrist_before_open"),flag(e,"safe_to_open"))


def settled(e,expected_container):
    p,hand=vector(e.get("object_xyz"),3),vector(e.get("retreat_eef_xyz"),3)
    bottom=e.get("object_bottom_z")
    interval=vector(e.get("object_bottom_interval_z"),2)
    if not interval and numeric(bottom):interval=[bottom,bottom]
    support,rim=e.get("container_support_z"),e.get("container_rim_z")
    if not (numeric(support) and numeric(rim)):
        heights=vector(e.get("container_z_range"),2)
        if heights:support,rim=heights
    z_ok=None
    if interval and numeric(support) and numeric(rim) and rim>=support:
        z_ok=support-0.015<=interval[0]<=interval[1]<=support+0.025
    radius,margin=e.get("object_radius_m"),e.get("container_margin_m")
    boundary=e.get("object_boundary_margin_q03_m")
    initial_hand=vector(e.get("release_eef_xyz"),3);initial_obj=vector(e.get("release_object_xyz"),3)
    earlier=e.get("prior_support_sample")
    stability=None
    if isinstance(earlier,dict) and p and numeric(radius) and numeric(support):
        old=vector(earlier.get("xyz"),3);bounds=vector(earlier.get("bottom_interval"),2);floor=earlier.get("support_z")
        if (old and bounds and numeric(floor) and numeric(earlier.get("step")) and numeric(e.get("release_step"))
                and numeric(e.get("step")) and numeric(earlier.get("margin")) and numeric(earlier.get("boundary"))):
            stability=(e["release_step"]<=earlier["step"]<e["step"] and abs(floor-support)<=.008
                       and floor-.015<=bounds[0]<=bounds[1]<=floor+.025 and earlier["margin"]>=radius+.001
                       and earlier["boundary"]>=-.001 and earlier.get("local_floor") is True
                       and math.dist(old[:2],p[:2])<=.014 and abs(old[2]-p[2])<=.010)
    return require(flag(e,"released"),flag(e,"same_id"),
                   stability,
                   flag(e,"local_support_visible"),flag(e,"visible_settled"),
                   between(e.get("gripper_opening_m"),.066,.095),
                   e["step"]>e["release_step"] if numeric(e.get("step")) and numeric(e.get("release_step")) else None,
                   hand[2]-initial_hand[2]>=.025 if hand and initial_hand else None,
                   p[2]-initial_obj[2]<=.012 if p and initial_obj else None,
                   e.get("container_id")==expected_container if expected_container and e.get("container_id") else None,
                   inside(p[:2] if p else None,e.get("container_hull_xy")),z_ok,
                   margin>=radius+.001 if numeric(radius) and numeric(margin) and radius>0 else None,
                   boundary>=-.001 if numeric(boundary) else None,
                   math.dist(p,hand)>=0.03 if p and hand else None)


def drawer_displacements(e):
    axis=vector(e.get("outward_unit"),3);points=e.get("relative_xyz")
    if not axis or abs(math.sqrt(sum(v*v for v in axis))-1)>0.03 or not isinstance(points,(list,tuple)) or len(points)<2 or not all(vector(p,3) for p in points):
        return None
    steps=e.get("steps")
    if (not isinstance(steps,(list,tuple)) or len(steps)!=len(points) or not all(numeric(x) for x in steps) or any(b<=a for a,b in zip(steps,steps[1:]))):
        return None
    return [sum((p[i]-points[0][i])*axis[i] for i in range(3)) for p in points]


def identify(e):
    tid=e.get("track_id");ids=e.get("candidate_ids");center=vector(e.get("center_xyz"),3)
    evidence=e.get("evidence")
    present=(ids.count(tid)==1 if isinstance(ids,(list,tuple)) and tid else None)
    if present is not True or center is None or not isinstance(evidence,dict):
        return require(present,None)
    query=ALIASES.get(e.get("query"),e.get("query"))
    if query=="black bowl":
        refs=evidence.get("anchors",[]);coords=evidence.get("anchor_centers",[])
        names=evidence.get("anchor_queries",[])
        if (not isinstance(refs,(list,tuple)) or len(refs)!=2 or refs[0]==refs[1] or tid in refs
                or not isinstance(coords,(list,tuple)) or len(coords)!=2 or not all(vector(v,3) for v in coords)):
            return UNKNOWN
        if set(names)!={"plate","ramekin"}:return FAIL if names else UNKNOWN
        a,b=coords;dx=b[0]-a[0];dy=b[1]-a[1];n=math.hypot(dx,dy)
        if n<.025:return FAIL
        def lateral(p):
            ux=p[0]-a[0];uy=p[1]-a[1];progress=(ux*dx+uy*dy)/(n*n)
            distance=abs(ux*dy-uy*dx)/n
            return distance if .05<progress<.95 and distance<=.5*n else None
        measured=lateral(center)
        if measured is None:return FAIL
        positions=evidence.get("candidate_centers",{})
        if any(i not in positions or not vector(positions[i],3) for i in ids):return UNKNOWN
        rivals=[lateral(positions[i]) for i in ids if i!=tid and i not in refs]
        return require(all(d is None or d-measured>=.006 for d in rivals))
    if query=="middle drawer handle":
        refs=evidence.get("other_handle_ids",[]);coords=evidence.get("anchor_centers",[])
        if (not isinstance(refs,(list,tuple)) or len(refs)!=2 or len(set(refs))!=2 or tid in refs
                or not (set(refs)|{tid})<=set(ids)
                or not isinstance(coords,(list,tuple)) or len(coords)!=2 or not all(vector(v,3) for v in coords)):
            return UNKNOWN
        hs=sorted(v[2] for v in coords);axis=vector(evidence.get("outward_unit"),3)
        plane=vector(evidence.get("front_plane_point"),3)
        if not axis or not plane or not evidence.get("cabinet_id"):return UNKNOWN
        for extra in set(ids)-set(refs)-{tid}:
            item=evidence.get("behind_front_fragments",{}).get(extra,{})
            cloud=item.get("surface_xyz",[]);overlap=item.get("inside_anchor_mask",[])
            if (item.get("anchor") not in refs or not 5<=len(cloud)<=96 or len(overlap)!=len(cloud)
                    or not all(vector(x,3) for x in cloud) or not all(type(flag) is bool for flag in overlap)
                    or not .20<=sum(overlap)/len(overlap)<1 or overlap.count(False)<4):
                return UNKNOWN
            z=sorted(p[2] for p in cloud)[len(cloud)//2]
            if abs(z-coords[refs.index(item["anchor"])][2])>.012:return UNKNOWN
            distances=[sum((x-y)*n for x,y,n in zip(p,plane,axis)) for p in cloud]
            outside=[v for v,covered in zip(distances,overlap) if not covered]
            if max(distances)>0 or max(outside)>-.005 or sum(x<=-.005 for x in distances)<.9*len(cloud):
                return UNKNOWN
        projected=[sum((x-y)*z for x,y,z in zip(p,plane,axis)) for p in coords]
        offset=sum((x-y)*z for x,y,z in zip(center,plane,axis))-sum(projected)/2
        tangent=[-axis[1],axis[0],0.]
        lateral=sum((center[i]-(coords[0][i]+coords[1][i])/2)*tangent[i] for i in range(3))
        return require(hs[0]+.018<=center[2]<=hs[1]-.018,abs(math.hypot(*axis)-1)<=.03,abs(axis[2])<=.08,
                       all(.003<=v<=.085 for v in projected),abs(projected[1]-projected[0])<=.014,
                       -.012<=offset<=.170,abs(lateral)<=.035)
    if query in ("alphabet soup","tomato sauce"):
        if "assembled_words" in evidence:
            recomputed=joined_package_words(query,tid,evidence.get("views"))
            if recomputed is None or recomputed!=evidence["assembled_words"] or evidence.get("fixed_id")!=tid:
                return FAIL
            last=evidence["views"][-1]
            return require(type(e.get("step")) is int and e["step"]==last["wrist_source_step"],
                           math.dist(center,last["fixed_center"])<.020)
        read_id=tid
        if "wrist_evidence" in evidence:
            if evidence.get("fixed_id")!=tid or not evidence.get("wrist_id"):return UNKNOWN
            read_id=evidence["wrist_id"];evidence=evidence["wrist_evidence"]
        if not isinstance(evidence,dict):return UNKNOWN
        readings=evidence.get("readings",{})
        if not isinstance(readings,dict) or read_id not in readings:return UNKNOWN
        reading=readings[read_id]
        if (reading.get("product")!=query or sum(r.get("product")==query for r in readings.values())!=1):
            return FAIL
        ocr=reading.get("ocr",[])
        words=set(re.findall("[a-z]+",(" ".join(str(x.get("text","")) for x in ocr if between(x.get("score"),.75,1))
                                        +" "+str(reading.get("visible_words",""))).lower()))
        sources={"alphabet soup":("alphabet" in words or {"abc","soup"}<=words),
                 "tomato sauce":{"tomato","sauce"}<=words,"milk":"milk" in words}
        return require(sources[query] if any(sources.values()) else None,sum(sources.values())<=1)
    return UNKNOWN


def measured_lower_occlusion(proof,step,reference,axis):
    if not isinstance(proof,dict) or proof.get("step")!=step:
        return False
    depths=proof.get("lower_reference_and_observed_depth_m")
    plane=proof.get("static_front_sample_xyz")
    if not isinstance(depths,(list,tuple)) or not 18<=len(depths)<=32 or not all(vector(v,2) for v in depths):
        return False
    if not isinstance(plane,(list,tuple)) or not 18<=len(plane)<=48 or not all(vector(p,3) for p in plane):
        return False
    if not (between(proof.get("lower_valid_pixels"),24,100000) and between(proof.get("nearer_fraction"),.90,1.)
            and between(proof.get("upper_visible_pixels"),18,100000) and between(proof.get("upper_span_m"),.018,.3)):
        return False
    foreground=[a-b for a,b in depths if .02<a<3 and .02<b<3]
    if len(foreground)!=len(depths) or sum(d>.006 for d in foreground)<.83*len(depths):
        return False
    front=reference["front_plane_point"]
    offsets=[sum((p[i]-front[i])*axis[i] for i in range(3)) for p in plane]
    widths=[-p[0]*axis[1]+p[1]*axis[0] for p in plane]
    return (max(abs(v) for v in offsets)<=.005 and max(widths)-min(widths)>.035
            and max(p[2] for p in plane)-min(p[2] for p in plane)>.035)


def drawer_measurement(stage,e,context):
    ds=drawer_displacements(e);ref=context.get("drawer_ref")
    if ds is None or not ref:return UNKNOWN
    n=len(ds);axis=e["outward_unit"];steps=e["steps"]
    arrays=[e.get(k) for k in ("anchors_xyz","handle_xyz","front_plane_points","eef_positions","jaw_openings")]
    if any(not isinstance(row,(tuple,list)) or len(row)!=n for row in arrays):return UNKNOWN
    anchors,mids,planes,hands,jaws=arrays
    if (not all(isinstance(pair,(list,tuple)) and len(pair)==2 and vector(pair[1],3)
                and (pair[0] is None or vector(pair[0],3)) for pair in anchors)
            or not all(vector(p,3) for row in (mids,planes,hands) for p in row) or not all(numeric(x) for x in jaws)):return UNKNOWN
    if e.get("handle_id")!=e.get("track_id") or e.get("cabinet_id")!=ref["cabinet_id"] or e.get("anchor_ids")!=ref["other_handle_ids"]:return FAIL
    def dot(v,w):return sum(a*b for a,b in zip(v,w))
    def sub(v,w):return [a-b for a,b in zip(v,w)]
    if dot(axis,ref["outward_unit"])<.98 or not numeric(e.get("step")) or steps[-1]!=e["step"]:return FAIL
    if not numeric(context.get("contact_step")):return UNKNOWN
    if steps[0]<=context["contact_step"]:return FAIL
    path=e["relative_xyz"]
    occluded=e.get("lower_occlusion_observations",[None]*n)
    if not isinstance(occluded,(list,tuple)) or len(occluded)!=n:return UNKNOWN
    for j,(pair,middle,front,reported) in enumerate(zip(anchors,mids,planes,path)):
        low,high=pair
        ref_low,ref_high=ref["anchor_centers"]
        if low is None:
            if j<2 or not measured_lower_occlusion(occluded[j],steps[j],ref,axis):return UNKNOWN
            relative=[middle[i]-high[i]+(ref_high[i]-ref_low[i])/2 for i in range(3)]
            lower_z=ref_low[2]
        else:
            if occluded[j] is not None or math.dist(low,ref_low)>.012:return FAIL
            relative=[middle[i]-(low[i]+high[i])/2 for i in range(3)]
            lower_z=low[2]
        if (math.dist(high,ref_high)>.012 or math.dist(relative,reported)>.002
                or abs(dot(sub(front,ref["front_plane_point"]),axis))>.012
                or not lower_z+.012<middle[2]<high[2]-.012):return FAIL
    release_idx=e.get("post_release_index")
    if e.get("kind")=="drawer_settled":
        if type(release_idx) is not int or not 3<=release_idx<=n-2:return UNKNOWN
        end=release_idx-1
    else:
        if release_idx is not None:return FAIL
        end=n-1
    for i in range(1,end+1):
        moved=sub(path[i],path[0]);hand=sub(hands[i],hands[0])
        if (math.dist(moved,[ds[i]*v for v in axis])>.016 or math.dist(moved,hand)>.016
                or ds[i]-ds[i-1]<.003 or not .0015<jaws[i]<.079 or abs(jaws[i]-jaws[0])>.012):return FAIL
    if not .0015<jaws[0]<.079:return FAIL
    if stage==3:return require(ds[end]>=.004)
    if stage==4:return None if end<2 else require(ds[end]>=.015)
    if e.get("kind")!="drawer_settled":return None
    return require(flag(e,"released"),ds[end]>=.015,dot(path[-1],axis)>=.08,
                   all(v>=.066 for v in jaws[release_idx:]),
                   all(math.dist(v,path[end])<=.010 for v in path[release_idx:]),
                   dot(sub(hands[-1],hands[release_idx]),axis)>=.020)


def evaluate(stage,e,context):
    k=e.get("kind")
    if stage==1 and k=="identity":
        return identify(e)
    if stage==2 and k=="contact":return contact(e)
    if k in ("lift","delivery","settled") and context.get("drawer_ref"):return None
    if stage==3 and k=="lift":return lift(e)
    if stage==4 and k=="delivery":return delivery(e)
    if stage==5 and k=="settled":
        return require(context.get("release_step")==e.get("release_step") if context.get("release_step") is not None else None,
                       {PASS:True,FAIL:False,UNKNOWN:None}[settled(e,context.get("container_id"))])
    if stage in (3,4,5) and k in ("drawer_motion","drawer_settled"):
        return drawer_measurement(stage,e,context)
    return None


class ProcessObserver:
    def __init__(self, task, save_event=None):
        self.task=task
        self.targets=TARGETS[task]
        self.track_owners={}
        self.chains={q:{"best":0,"current":0,"track_id":None,"stages":{},"container_id":None} for q in self.targets}
        self.issues=[]
        self.provider_errors=[]
        self.failed=[]
        self.save_event=save_event
        self.last_step=-1
        self.last_measurement_step=-1

    def __call__(self,event):
        # Make a copy before candidate execution can resume. JSON loggers can persist raw values.
        e=deepcopy(event)
        if self.save_event:self.save_event(e)
        if e.get("kind")=="provider_error":
            self.provider_errors.append(str(e.get("provider","unknown")));return
        q=str(e.get("query","")).lower().strip()
        query=ALIASES.get(q,q)
        s=e.get("step")
        if not numeric(s) or s<self.last_step:return
        self.last_step=s
        if e.get("kind")=="observation_gap":
            self.last_measurement_step=s
            chain=self.chains.get(query)
            stage=min(5,chain["current"]+1) if chain else 1
            if chain and e.get("expected_stage")=="S5" and chain["current"]==5:
                chain["current"]=4;chain["endpoint"]=UNKNOWN
            self.failed.append({"query":query,"stage":stage,"state":UNKNOWN,"step":s,"kind":"observation_gap",
                                "dependency":not bool(chain),"reason":e.get("reason")})
            return
        if query not in self.chains:return
        c=self.chains[query];tid=e.get("track_id");kind=e.get("kind")
        if kind in ("identity","contact","lift","delivery","release","settled","drawer_motion","drawer_settled"):
            self.last_measurement_step=s
        if kind=="release" and (e.get("grasp_confirmed") is False or (numeric(e.get("target_residual_m")) and e["target_residual_m"]>POSITION_TOLERANCE_M)
                                or (e.get("jaws_opened") is True and (c["current"]<4 or c["container_id"]!=e.get("container_id")))):
            self.issues.append({"kind":"unsafe_release","step":s,"query":query})
        if kind=="identity":
            if not isinstance(tid,str) or not tid:return
            if tid in self.track_owners and self.track_owners[tid]!=query:
                self.issues.append({"kind":"duplicate_target_id","step":s,"query":query});return
            accepted=evaluate(1,e,c)==PASS
            if accepted:self.track_owners[tid]=query
            if c["track_id"]!=tid:
                c["current"]=0;c["container_id"]=None;c["track_id"]=tid
                c["release_step"]=None;c["endpoint"]=UNKNOWN;c.pop("drawer_ref",None)
            if accepted and query=="middle drawer handle":
                prior=c.get("drawer_ref");raw=e["evidence"]
                if prior and (prior["cabinet_id"]!=raw["cabinet_id"] or prior["other_handle_ids"]!=raw["other_handle_ids"]
                              or any(math.dist(a,b)>.012 for a,b in zip(prior["anchor_centers"],raw["anchor_centers"]))):
                    self.issues.append({"kind":"drawer_reference_changed","step":s,"query":query});return
                if not prior:c["drawer_ref"]=raw
        elif not tid or tid!=c["track_id"]:
            return
        if kind=="contact" and c["current"]>=2:
            c["current"]=1;c["container_id"]=None;c["release_step"]=None;c["endpoint"]=UNKNOWN
        if kind=="release" and c["current"]>=4:
            before=e.get("opening_before_m");after=e.get("opening_after_m")
            good=(e.get("grasp_confirmed") is True and e.get("jaws_opened") is True and e.get("container_id")==c["container_id"]
                  and between(e.get("target_residual_m"),0,POSITION_TOLERANCE_M) and numeric(before) and numeric(after)
                  and after>=.066 and after>before+.002)
            c["release_step"]=s if good else None
        if c["current"]==5 and kind in ("settled","drawer_settled"):
            c["current"]=4
        while c["current"]<5:
            j=c["current"]+1
            result=evaluate(j,e,c)
            if result is None:break
            c["stages"][str(j)]={"state":result,"step":s,"kind":kind}
            if j==5:c["endpoint"]=result
            if result!=PASS:
                self.failed.append({"query":query,"stage":j,"state":result,"step":s,"kind":kind})
                break
            c["current"]=j;c["best"]=max(c["best"],j)
            if j==4 and kind=="delivery":c["container_id"]=e.get("container_id")
            if j==2 and kind=="contact":c["contact_step"]=s
            if kind not in ("drawer_motion","drawer_settled"):break

    def result(self,end_step=None):
        parts={q:(4 if c["best"]==5 and c.get("endpoint")!=PASS else c["best"]) for q,c in self.chains.items()}
        stage_rows={}
        for query,c in self.chains.items():
            stage_rows[query]={f"S{i}":("PASS" if i<=parts[query] else c["stages"].get(str(i),{}).get("state","UNKNOWN")) for i in range(1,6)}
            if c["best"]==5:stage_rows[query]["S5"]=c.get("endpoint",UNKNOWN)
        incomplete=[q for q,k in parts.items() if k<5]
        first=next((f for f in self.failed if f["query"] in incomplete and f["stage"]==parts[f["query"]]+1),None)
        if first is None and any(parts[q]==0 for q in incomplete):
            first=next((f for f in self.failed if f.get("dependency")),None)
        if not first and incomplete:
            q=min(incomplete,key=lambda name:parts[name])
            first={"query":q,"stage":parts[q]+1,"state":UNKNOWN,
                   "step":self.last_step if self.last_step>=0 else None,"kind":"missing_measurement"}
        frontier={q:{"stage":parts[q]+1,"state":stage_rows[q]["S"+str(parts[q]+1)]} for q in incomplete}
        return {"prefix_by_target":parts,"progress_units":sum(parts.values()),"max_units":5*len(parts),
                "stages":stage_rows,"issues":list(self.issues),"provider_errors":list(self.provider_errors),
                "first_failure":first,"first_unresolved_by_target":frontier,
                "best_observed_by_target":{q:c["best"] for q,c in self.chains.items()},"failure_history":list(self.failed),
                "last_measurement_step":self.last_measurement_step if self.last_measurement_step>=0 else None,
                "public_end_step":end_step if numeric(end_step) else None,
                "terminal_observation_unscored":end_step>self.last_measurement_step if numeric(end_step) else None}

