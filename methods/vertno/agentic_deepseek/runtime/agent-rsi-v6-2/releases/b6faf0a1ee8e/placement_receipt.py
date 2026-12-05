"""Describe existing placement decisions. No new candidate search, motion, or jaw calls."""
from contextvars import ContextVar
from functools import wraps
import sys

NO_SITE = "no container position fits the observed object footprint"
NO_SINGLE = "no single payload site in the measured support"
NO_PAIR = "single payload sites exist but no reserved pair fits"
REASONS = frozenset((NO_SINGLE, NO_PAIR))
ACTIVE = ContextVar("v6_active_place", default=None)
SEARCH = ContextVar("v6_current_site_search", default=None)

def known_reasons(original):
    return frozenset(original()) | REASONS

def limit_for(single, two):
    if single == 0:
        return NO_SINGLE
    if single is not None and single > 0 and two is False:
        return NO_PAIR
    return None

def fact(counts, reserve, pair, *, transport=None, step=None):
    counts = {k: v for k,v in (counts or {}).items() if type(v) is int}
    single = counts.get("feasible")
    out = {"single_sites":single, "reserve_slot":reserve, "two_slot_found":pair,
           "transport_started":transport, "limit":limit_for(single, pair)}
    if counts:
        out["counts"] = counts
    if step is not None:
        out["step"] = step
    return out

def historical_place(receipt):
    """Only the first grid before an optional internal re-survey was logged in V5."""
    args = receipt.get("arguments") or {}
    reserve = args.get("reserve_slot", False)
    reason = receipt.get("reason")
    traces = receipt.get("placement_trace", [])
    first = next((e for e in traces if e.get("phase")=="landing_sites"), None)
    counts = first.get("counts") if first else None
    single = (counts or {}).get("feasible")
    pre = reason == NO_SITE or any(e.get("phase") in ("tracking","container_geometry")
                                    and "reserve_slot" in (e.get("unread") or ()) for e in traces)
    transport = False if pre else True if receipt.get("result") is True else None
    # A failed final spot implies the earlier spot was also rejected. Do not infer a pair count,
    # a second grid, or a check for occupied/final-item placements.
    pair = False if (reason==NO_SITE and reserve and not args.get("avoid") and single is not None and single>0) else None
    res = fact(counts,reserve,pair,transport=transport,step=first["step"] if first else receipt["end_step"])
    res["scan"] = "first_before_optional_resurvey" if first else "not_measured"
    for e in traces:
        side=e.get("next_survey_side")
        if side is not None:
            res["next_survey_side"]=side
    if res["limit"] is None and pre:
        res["limit"] = reason
    return res

def instrument(original_place, geometry_classes):
    """Install only inside a new V6 worker process, after the V5 runtime is initialized."""
    code = original_place.__code__
    for cls in geometry_classes:
        original_sites = cls.__dict__.get("candidate_sites")
        if original_sites and not getattr(original_sites, "_v6_observer", False):
            def wrap_sites(method):
                @wraps(method)
                def sites(self, *args, **kwargs):
                    value = method(self,*args,**kwargs)
                    active = SEARCH.get()
                    if active is not None and active[0] is self:
                        active[1].update(value[1])
                    return value
                sites._v6_observer = True
                return sites
            cls.candidate_sites = wrap_sites(original_sites)
        original_spot = cls.__dict__.get("spot")
        if original_spot and not getattr(original_spot, "_v6_observer", False):
            def wrap_spot(method):
                @wraps(method)
                def spot(self, footprint, occupied=(), reserve_slot=False):
                    active = ACTIVE.get()
                    if active is None or sys._getframe(1).f_code is not active[0]:
                        return method(self,footprint,occupied,reserve_slot)
                    counts = {}
                    token = SEARCH.set((self,counts))
                    try:
                        xy = method(self,footprint,occupied,reserve_slot)
                    finally:
                        SEARCH.reset(token)
                    pair = bool(xy is not None) if reserve_slot and not occupied and counts.get("feasible",0)>0 else None
                    record=fact(counts,reserve_slot,pair,transport=False,step=int(active[2].obs["step"]))
                    record["site_selected"]=xy is not None
                    active[1].append(record)
                    return xy
                spot._v6_observer = True
                return spot
            cls.spot = wrap_spot(original_spot)

    @wraps(original_place)
    def place(self,*args,**kwargs):
        records = []
        token = ACTIVE.set((code,records,self))
        try:
            return original_place(self,*args,**kwargs)
        finally:
            ACTIVE.reset(token)
            self._v6_last_site_searches = records
    return place

def instrument_motion(original_move):
    @wraps(original_move)
    def move(self, goal, ignored=(), payload=None, protected_ids=(), **kwargs):
        active=ACTIVE.get()
        record=(active[1][-1] if active and active[2] is self and active[1] and payload is not None else None)
        turns=self.turns if record and record.get("site_selected") else None
        try:
            return original_move(self,goal,ignored,payload,protected_ids,**kwargs)
        finally:
            if turns is not None and self.turns>turns:
                record["transport_started"]=True
    return move

def add_to_receipt(receipt, searches):
    # Returned robot result is untouched; the extra fields are handed to both policy families.
    historic = historical_place(receipt)
    if searches:
        enriched = dict(searches[-1])
        if historic["transport_started"] is not None:
            enriched["transport_started"] = historic["transport_started"]
        if "next_survey_side" in historic:
            enriched["next_survey_side"] = historic["next_survey_side"]
        receipt["site_searches"] = [dict(x) for x in searches]
    else:
        enriched = historic
    receipt["placement"] = enriched
    if receipt.get("reason") == NO_SITE and enriched["limit"] in REASONS:
        receipt["reason"] = enriched["limit"]
    return receipt

def install():
    import policy_v2, reason_history, skills_v2
    from basket_v5 import RegisteredLocalBasket, LocalBasket
    from providers.grasp_geometry import Container
    from runtime_v5 import install as install_v5
    from copy import deepcopy
    skills_cls, _ = install_v5(feedback=False)
    if getattr(policy_v2.SkillInterface,"_v6_receipts",False):
        return
    skills_cls.place = instrument(skills_v2.Skills.place,(Container,LocalBasket,RegisteredLocalBasket))
    skills_cls._move = instrument_motion(skills_cls._move)
    prior_reasons = reason_history.known_reasons
    reason_history.known_reasons = lambda: known_reasons(prior_reasons)
    previous = policy_v2.SkillInterface
    class PublicInterface(previous):
        _v6_receipts = True
        def _finish(self,name,args,before,turns,result,error=None):
            if name!="place":
                return super()._finish(name,args,before,turns,result,error)
            sink = self._sink
            self._sink = None
            try:
                super()._finish(name,args,before,turns,result,error)
            finally:
                self._sink = sink
            add_to_receipt(self._last, getattr(self._skills,"_v6_last_site_searches",[]))
            if sink:
                sink({"kind":"skill_receipt","step":self._last["end_step"],**deepcopy(self._last)})
    policy_v2.SkillInterface=PublicInterface
