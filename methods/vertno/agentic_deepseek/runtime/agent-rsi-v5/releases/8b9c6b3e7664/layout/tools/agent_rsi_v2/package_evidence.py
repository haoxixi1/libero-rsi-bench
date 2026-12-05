"""Verify a complete product word reconstructed from two independently located views of one stationary can."""
import math
import re


def _vector(v):
    try:
        return len(v)==3 and all(math.isfinite(x) for x in v)
    except (TypeError,ValueError):
        return False


def _overlapping_fragments(word, readings, ocr, steps, *, short_word=False):
    min_fragment, min_overlap = (3, 2) if short_word else (4, 3)
    for li, ri in ((0,1),(1,0)):
        for prefix in sorted(readings[li], key=lambda s:(-len(s),s)):
            if not min_fragment <= len(prefix) < len(word) or not word.startswith(prefix):
                continue
            for suffix in sorted(readings[ri], key=lambda s:(-len(s),s)):
                if not min_fragment <= len(suffix) < len(word) or not word.endswith(suffix):
                    continue
                overlap = len(prefix)+len(suffix)-len(word)
                if not min_overlap <= overlap < min(len(prefix),len(suffix)):
                    continue
                if prefix[-overlap:] != suffix[:overlap] or prefix+suffix[overlap:] != word:
                    continue
                if short_word:
                    if prefix not in ocr[li] or suffix not in ocr[ri]:
                        continue
                elif not any(len(w)>=4 and w in fragment for i,fragment in ((li,prefix),(ri,suffix)) for w in ocr[i]):
                    continue
                return {"prefix":prefix,"suffix":suffix,"overlap":prefix[-overlap:],
                        "prefix_step":steps[li],"suffix_step":steps[ri]}
    return None


def joined_package_words(product, fixed_id, views):
    if product not in ("alphabet soup","tomato sauce") or not isinstance(views,(list,tuple)) or len(views)!=2:
        return None
    key,second=product.split()
    other_words=("tomato","sauce","milk") if key=="alphabet" else ("alphabet","soup","milk")
    words=[];optical=[];angles=[];centers=[];steps=[]
    for view in views:
        if not isinstance(view,dict):return None
        wrist=view.get("wrist_id");step=view.get("wrist_source_step")
        center=view.get("fixed_center");eye=view.get("eye_xyz")
        if (view.get("fixed_id")!=fixed_id or not isinstance(wrist,str) or not wrist or type(step) is not int or
                view.get("wrist_source_camera")!="wrist" or view.get("unique_fixed_and_wrist") is not True or
                view.get("continuous") is not True or not _vector(center) or not _vector(eye)):
            return None
        reading=(view.get("readings") or {}).get(wrist,{})
        if (reading.get("observed_step")!=step or reading.get("observed_view")!="wrist" or
                reading.get("product") is not None or reading.get("reason")!="insufficient_readable_evidence" or
                reading.get("model_category") not in (product,"unknown")):
            return None
        ocr={word for line in reading.get("ocr",[]) if .75<=line.get("score",0)<=1
             for word in re.findall(r"[a-z]+",str(line.get("text","")).lower())}
        seen=set(re.findall(r"[a-z]+",str(reading.get("visible_words","")).lower())) | ocr
        if any(len(w)>=4 and any(w in other for other in other_words) for w in seen):
            return None
        if math.hypot(eye[0]-center[0],eye[1]-center[1])<.03:return None
        angles.append(math.atan2(eye[1]-center[1],eye[0]-center[0]))
        centers.append(center);steps.append(step);words.append(seen);optical.append(ocr)
    separation=abs(math.remainder(angles[1]-angles[0],2*math.pi))
    if steps[1]<=steps[0] or math.dist(*centers)>=.020 or separation<math.radians(8):
        return None
    name = _overlapping_fragments(key,words,optical,steps)
    if name is None:
        return None
    result = dict(name, product=product, view_separation_deg=round(math.degrees(separation),2))
    if second not in words[0] | words[1]:
        second_proof = _overlapping_fragments(second,words,optical,steps,short_word=True)
        if second_proof is None:
            return None
        result["second_word_fragments"] = second_proof
    return result
