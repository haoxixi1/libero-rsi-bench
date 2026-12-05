"""Public RGB-D geometry for the V8 simulator tool interface, in metres."""
import numpy as np
from scipy.spatial.transform import Rotation

import skills_v2 as base


def xyz(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("Expected three finite world coordinates")
    return result


def down_rotation(heading):
    # Gripper local +z points toward the table. Its +y axis closes the jaws.
    return (Rotation.from_euler("z", float(heading)) * Rotation.from_euler("x", np.pi)).as_rotvec()


def describe(obj):
    p = base.points(obj)
    if len(p) < 6:
        return None
    lo, hi = np.quantile(p, [.03, .97], axis=0)
    top = p[p[:, 2] >= hi[2] - .013]
    rim = []
    if len(top) >= 6:
        for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
            side = sign * top[:, axis]
            rim.append(np.median(top[side >= np.quantile(side, .85)], axis=0).tolist())
    return dict(id=obj["id"], label=obj.get("label"), score=float(obj.get("score") or 0),
                center_xyz=((lo + hi) / 2).tolist(), min_xyz=lo.tolist(), max_xyz=hi.tolist(),
                size_xyz=(hi-lo).tolist(), top_z=float(hi[2]), surface_z=float(np.median(p[:,2])),
                rim_points_xyz=rim, source_step=obj.get("source_step"), source_camera=obj.get("source_camera"))


class Perception:
    def _anchor(self,tid,observation):
        old=self._anchors.get(tid)
        if old is None:
            self._anchors[tid]=observation.copy()
            return
        # A matching, unobstructed observation can update a container knocked out of place.
        extent=np.asarray(observation["size_xyz"])[:2]/np.maximum(.001,np.asarray(old["size_xyz"])[:2])
        center=np.asarray(observation["center_xyz"])
        hand_clear=np.linalg.norm(center[:2]-np.asarray(self.obs["eef_pos"])[:2])>.12
        if self._cargo is None and hand_clear and np.all((extent>.75)&(extent<1.30)) and np.linalg.norm(center-np.asarray(old["center_xyz"]))>.025:
            self._anchors[tid]=observation.copy()

    def _remember(self, query, obj, ids, method, evidence):
        tid = super()._remember(query, obj, ids, method, evidence)
        if tid:
            self._seen[tid] = obj
            if query in ("plate", "basket"):
                anchor = describe(obj)
                if anchor:
                    self._anchor(tid, anchor)
        return tid

    def _instance(self, tid, fresh_only=False):
        if not isinstance(tid, str):
            return None
        scene = self._scene()
        obj = next((row for row in scene["instances"] if row["id"] == self.ids.get(tid, tid)), None)
        if obj is not None:
            self._seen[tid] = obj
            return obj
        return None if fresh_only else self._seen.get(tid)

    def detect_3d(self, query, camera="agentview"):
        if camera not in ("agentview", "wrist"):
            return []
        terms = ("drawer handle", "cabinet") if query in ("middle drawer handle", "drawer handle", "cabinet") else (query,)
        if query in base.PACKAGES:
            terms = ("can", "carton", *base.PACKAGES)
        scene = self._scene() if camera=="agentview" else self._scene(camera, terms)
        label = "drawer handle" if query=="middle drawer handle" else query
        rows = []
        grid=None
        if camera=="wrist":
            from basket_v5 import depth_grid,wrist_camera
            intr=self.obs["camera_intrinsics"]
            k=intr.get("robot0_eye_in_hand",intr.get("wrist"))
            if k is not None:
                grid=depth_grid(self.obs["depth"]["wrist"],k,wrist_camera(self.obs))
        for obj in self._instances(scene, label):
            if grid is not None:
                mask=base.geometry.mask(obj)
                if mask is not None and mask.shape==grid.shape[:2]:
                    obj={**obj,"points":grid[mask]}
            item = describe(obj)
            if item is None:
                continue
            if camera == "agentview":
                self._seen[obj["id"]] = obj
                if query in ("plate", "basket"):
                    self._anchor(obj["id"],item)
            item["verified_product"] = next((q for q in base.PACKAGES if self.names.get(obj["id"])==q), None)
            rows.append(item)
        if camera == "agentview" and query in ("middle drawer handle","drawer handle","cabinet"):
            fitted = self._drawer_frame(scene)
            if fitted:
                model = fitted[1]
                for item in rows:
                    item["front_normal_xy"] = model.outward[:2].tolist()
                    item["middle_handle"] = item["id"] == model.handle["id"]
        return rows

    def _drawer_frame(self, scene=None):
        scene = self._scene() if scene is None else scene
        handles, cabinets = (self._instances(scene, q) for q in ("drawer handle","cabinet"))
        shape = np.asarray(self.obs["depth"]["agentview"]).squeeze().shape
        robot = base.public_panda_surface(shape).render(self.obs)
        handles = base.geometry.drawer_reference_patches(handles, self.obs, robot)
        cabinets = base.geometry.drawer_reference_patches(cabinets, self.obs, robot)
        fits = [(cab, model, handles) for cab in cabinets if (model:=base.drawer_geometry(handles, cab)) is not None]
        return fits[0] if len(fits)==1 else None

    def read_package(self, cand_id=None, query=None, side="auto"):
        if query is None and cand_id in base.PACKAGES:
            query, cand_id = cand_id, None
        start = self.turns
        if query not in base.PACKAGES or side not in ("auto","left","right"):
            return {"verified":False, "reason":"a product name and valid side are required", "macros_used":0}
        tid = self.locate(query)
        if tid is None and cand_id is not None:
            self.inspect_instance(cand_id, query, side)
            tid = self.locate(query)
        elif tid is None:
            tid = self.look_closer(query)
        matched = tid is not None and (cand_id is None or tid==cand_id)
        obj = self._instance(tid, True) if matched else None
        result = describe(obj) if obj is not None else {}
        proof = (obj or {}).get("identity") or {}
        return {**(result or {}), "id":tid if matched else None, "verified":matched,
                "matched_query":query if matched else None, "ocr_text":proof.get("ocr_text") or proof.get("text"),
                "macros_used":self.turns-start}

    def _support(self, obj):
        support = base.table_height(base.rgbd_cloud(self.obs, [obj], stride=3), base.points(obj))
        if support is not None:
            self._table = support
        return support

    def _geometry_grasps(self, obj, kind):
        p = base.points(obj)
        desc = describe(obj)
        if desc is None or len(p)<12:
            return []
        floor = self._support(obj)
        if floor is None:
            return []
        lo, hi = np.array(desc["min_xyz"]), np.array(desc["max_xyz"])
        top = hi[2]
        axis_angle = down_rotation(self._heading)
        jaw = Rotation.from_rotvec(axis_angle).as_matrix()[:2, 1].copy()
        values = []
        if kind=="rim":
            rim = p[p[:,2]>=max(floor+.018,top-.013)]
            if len(rim)<8:
                return []
            xy = np.quantile(rim[:,:2],[.08,.92],axis=0).mean(axis=0)
            radius = float(np.quantile(abs((rim[:,:2]-xy)@jaw),.90))
            z = max(floor+.017, float(np.median(rim[:,2]))-.022)
            for sign in (1.,-1.):
                values.append((np.r_[xy+sign*radius*jaw,z],axis_angle,.003,"opposed_rim",xy))
        elif kind=="can":
            fit = base.cylinder_fit(p)
            xy = fit.xy if fit is not None else (lo[:2]+hi[:2])/2
            z = floor+.55*(top-floor)
            for yaw in (self._heading, self._heading+np.pi/2):
                values.append((np.r_[xy,z],down_rotation(yaw),.014,"upright_body",xy))
        return [self._grasp_record(at, rot, width, source, xy, floor) for at, rot, width, source, xy in values]

    def _grasp_record(self, at, rot, minimum, source, center_xy, floor):
        at, rot = xyz(at), xyz(rot)
        direction = Rotation.from_rotvec(rot).as_matrix()[:,2]
        return {"grasp_xyz":at.tolist(), "pre_xyz":(at-.085*direction).tolist(),
                "rot_aa":rot.tolist(),"yaw_rad":float(np.arctan2(-direction[1],-direction[0])) if abs(direction[2])<.95 else self._heading,
                "approach_dir":direction.tolist(),"min_opening_m":float(minimum),"width_m":None,
                "source":source,"object_center_xy":np.asarray(center_xy).tolist(),"table_z":float(floor)}

    def propose_grasps(self, obj_or_xyz, kind="auto"):
        if isinstance(obj_or_xyz,str):
            obj = self._instance(obj_or_xyz,True)
        else:
            at = xyz(obj_or_xyz)
            nearby = [o for o in self._scene()["instances"] if base.position(o) is not None and np.linalg.norm(base.position(o)-at)<.04]
            obj = nearby[0] if len(nearby)==1 else None
        if obj is None:
            return []
        kind = {"bowl":"rim","black bowl":"rim","drawer handle":"handle"}.get(obj.get("label"),"can") if kind=="auto" else kind
        if kind=="handle":
            found = self._drawer_frame()
            if found is None or found[1].handle["id"]!=obj["id"]:
                return []
            model = found[1]
            pose = self._drawer_pose(model)
            row = self._grasp_record(pose[:3,3],Rotation.from_matrix(pose[:3,:3]).as_rotvec(),
                                     .002,"measured_handle",base.center(obj)[:2],self._support(obj) or 0.)
            row["outward_xy"]=model.outward[:2].tolist()
            return [row]
        rows = self._geometry_grasps(obj,kind)
        if kind not in ("rim","can") or not rows:
            return rows
        p=base.points(obj)
        for generated, score in self.grasps.candidates(p,role=self.names.get(obj["id"],kind)):
            if not base.rigid(generated) or not np.isfinite(score):
                continue
            pose=self.cal.from_generator(generated,self.obs["eef_quat"],self.obs["gripper_qpos"])
            at=pose[:3,3]
            if pose[2,2]>-.65 or at[2]<rows[0]["table_z"]+.012 or np.min(np.linalg.norm(p-at,axis=1))>.035:
                continue
            rot=Rotation.from_matrix(pose[:3,:3]).as_rotvec()
            if any(np.linalg.norm(at-np.asarray(row["grasp_xyz"]))<.012 and
                   np.linalg.norm((Rotation.from_rotvec(row["rot_aa"]).inv()*Rotation.from_rotvec(rot)).as_rotvec())<.35
                   for row in rows):
                continue
            row=self._grasp_record(at,rot,rows[0]["min_opening_m"],"GraspGen",rows[0]["object_center_xy"],rows[0]["table_z"])
            row["score"]=float(score)
            rows.append(row)
            if len(rows)>=6:
                break
        return rows
