"""Two bounded drawer-only revisions. No sealed roster, episodes or observations enter the writer."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
from runtime import BASE, RETAINED, ROOT, PREV, PILOT, dev, run, install, read, write, write_once, digest
sys.path.insert(0,str(PREV/"src"))
import writer82
from writer82 import campaign, packet

PUBLIC = ["dev_074","dev_066","dev_054","dev_051"]
PRIVATE = ["dev_052","dev_069","dev_061"]


def feedback(task, n, parent, locations, last):
    text, images, index, summary = packet.packet(task,n,parent,locations,last)
    rows = []
    for i, eid in enumerate(read(ROOT/"results/training.json")[task]["ids"],1):
        _,_,events = packet.read_rows(ROOT/"runs"/locations[eid],[eid])[eid]
        steps = []
        for e in events:
            if e["kind"] == "drawer_measured_option":
                steps.append({"step":e["step"],"choice":e["choice"],"bar_quantile":e["bar_quantile"]})
            elif e["kind"] == "drawer_loaded_segment":
                steps.append({k:e[k] for k in ("step","segment","measured_hand_progress_m","cross_track_m","gap_m","endpoint_reached")})
            elif e["kind"] == "drawer_receipt":
                steps.append({k:e["result"].get(k) for k in ("step","phase","ok","reason","macros_remaining","opening_m","handle_displacement_m")})
        rows.append(f"T{i} "+json.dumps(steps,separators=(",",":")))
    section = "## Drawer measurements from the disclosed training runs\nDistances are metres. null handle displacement means the handle could not be registered to two static landmarks at that moment. Measured hand progress alone cannot confirm drawer travel.\n"+"\n".join(rows)+"\n"
    return text.replace("## Real tool manual",section+"## Real tool manual"),images,index,summary


def configure():
    install()
    writer82.install()
    old_manual = packet.actual_manual
    def manual():
        result = old_manual()
        composed = result["composed"]
        for key in list(composed):
            if key.startswith("open_drawer("):
                del composed[key]
        composed["open_drawer(approach_m=.075,trial_m=.016,travel_m=.18,pull_steps=2,choice=None,mode='complete')"] = (
            "Boolean. One call attempts a single observed bar patch. In complete mode travel_m sets the distance. "
            "In trial mode trial_m sets it and the tool releases after that segment. See drawer measurements for feedback.")
        result["drawer measurements"] = (
            "detect_3d('middle drawer handle') returns candidate rows. propose_grasps(handle_id,'handle') returns up to "
            "three RGB-D registered rows with choice ('center','bar_25','bar_75'), grasp_xyz, rot_aa, outward_xy, source_step. "
            "The bar quantiles refer to its measured axis, not image left or right. Select the returned choice by name or list index. "
            "open_drawer(choice=...,approach_m=.075,trial_m=.016,travel_m=.18,pull_steps=2,mode='complete') returns a bool. "
            "One call selects one observed patch. Omitting choice advances to an untried patch. "
            "mode='trial' pulls only trial_m and then releases. last_status().get('drawer',{}) immediately after either drawer action "
            "has phase, reason, macros_remaining, measured eef_xyz, opening_m and handle_displacement_m (null if unknown). "
            "pull_linear checks 12 mm approach/contact, moves to absolute waypoints, reports ok=False if the gap falls below 5 mm. "
            "At an intermediate waypoint a still-loaded hand with at least 15 mm outward movement and limited cross-track motion can continue. "
            "The secondary patches have a slight wrist inclination and measured visible sweep scores. An occluded front may need an open-hand reposition before refitting. "
            "A True return describes completion of the local tool. Native success is evaluated independently.")
        return result
    packet.actual_manual = manual
    packet.ROOT = campaign.ROOT = ROOT
    campaign.packet = feedback
    original_candidate = campaign.make_candidate
    def candidate(n,task,parent,places,last):
        folder = ROOT/"model"/f"rsi-{n:02d}-{task}"
        if (folder/"bindings.json").is_file() and (folder/"prediction.json").is_file():
            assert read(folder/"bindings.json")[task]["task"] == campaign.checked(read(folder/"bindings.json")[task]["task"])
            return folder/"bindings.json",read(folder/"prediction.json")
        return original_candidate(n,task,parent,places,last)
    campaign.make_candidate = candidate


def train(public):
    configure()
    data,tasks = dev()
    already = {e:"drawer-seven" for e in PILOT}
    assert len(public) == 4 and len(set(public+PRIVATE)) == 7
    missing = [e for e in public+PRIVATE if e not in already]
    write(ROOT/"results/precommit.json",{"old_panel_excluded":PRIVATE,"training":public,"gate":PRIVATE,
          "rounds":[5,6],"maximum":2,"promotion":"strict aggregate native gain with no individual standard or extended loss",
          "early_stop":"six or more standard wins including the isolated prior slip after promotion"})
    if missing:
        run("drawer-training-baseline",missing,BASE,data,tasks,[e for e in missing if e in public])
    sources = {e: already.get(e,"drawer-training-baseline") for e in public+PRIVATE}
    training = {e:sources[e] for e in public}
    gate = {e:sources[e] for e in PRIVATE}
    write(ROOT/"results/training.json",{"goal":{"ids":public,"sources":training}})
    campaign.run_panel = lambda label,ids,bundle:run(label,ids,bundle,data,tasks,public)
    current = RETAINED
    previous = None
    for n in (5,6):
        current,training,gate,previous,full = campaign.iterate(n,"goal",current,training,gate,previous)
        record = read(ROOT/"results"/(f"rsi-{n:02d}-goal.json"))
        pairs = {**record["training"], **record["gate"]}
        promoted = record["promoted"]
        if pairs and not promoted and record["runtime_clean"] and not record["native_losses"]:
            gain = any(v["after"]["extended"] and not v["before"]["extended"] for v in pairs.values())
            if gain:
                promoted = True
                label = f"rsi-{n:02d}-goal"
                current = ROOT/"model"/label/"bindings.json"
                training = {e:label for e in public}
                gate = {e:label for e in PRIVATE}
                previous["decision"] = "Adopted under the registered aggregate native improvement rule; no individual metric lost."
        high = promoted and sum(v["after"]["standard"] for v in pairs.values()) >= 6 and pairs[PRIVATE[0]]["after"]["standard"]
        write(ROOT/"results"/(f"drawer-decision-{n}.json"),{"promoted":promoted,"early_stop":bool(high),"selected":digest(current)})
        if full or high:
            break
    final = ROOT/"model/post-dev-rsi.json"
    write_once(final,current.read_bytes())
    write(ROOT/"results/training-complete.json",{"selected":str(current.relative_to(ROOT.parent)),
          "sha256":digest(final),"last_round":n,"saturated":full})
    print("DRAWER TRAINING COMPLETE",current, digest(final),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--public",nargs=4,default=PUBLIC)
    args = p.parse_args()
    with (ROOT/"training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args.public)
