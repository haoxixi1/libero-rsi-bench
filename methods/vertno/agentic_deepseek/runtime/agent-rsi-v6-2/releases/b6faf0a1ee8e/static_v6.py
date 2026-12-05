"""Explain all four fixed-seed modules' compiler feedback within its single static-only repair."""
import ast
import json
import re


def diagnostics(original):
    from evolution_v3 import normalize,review
    try:
        data=normalize(json.loads(original["prior_output"]))
    except (TypeError,ValueError):
        return original
    modules=data.get("modules")
    if not isinstance(modules,dict):
        return original
    outcomes=[]
    for task in ("spatial","object","goal","long","shared_helper"):
        if task=="shared_helper" and task not in data:
            continue
        source=data.get(task) if task=="shared_helper" else modules.get(task)
        if not isinstance(source,str):
            outcomes.append(f"{task}.py: expected a complete source string")
            continue
        try:
            review(source,helper=(task=="shared_helper"))
        except (TypeError,ValueError,SyntaxError) as exc:
            reason=str(exc)
            match=re.search(r"line (\d+)",reason)
            line=int(match.group(1)) if match else getattr(exc,"lineno",None)
            source_lines=source.splitlines()
            excerpt=source_lines[line-1].strip() if line and 0<line<=len(source_lines) else ""
            outcomes.append(f"{task}.py: {reason}. Source: {excerpt}")
        else:
            outcomes.append(f"{task}.py: static validation passed")
    return dict(original,static_error=original["static_error"]+"\nPer-module diagnostics (no robot has run):\n"+"\n".join(outcomes)+
                "\nUse the per-method allowed names and argument values in Permitted Python below. Return the full JSON object including all four modules.")


def check():
    from policy_review_v2 import QUERIES,CANDIDATE_QUERIES,PACKAGES,PATCH_FIELDS,METHODS,check_skill_literals,review
    from bowl_v5 import SPATIAL_TERMS,INSPECTION_TERMS
    import prompt_v6 as p
    from contract_v6 import FIELDS
    assert p.QUERIES==tuple(QUERIES) and p.PRINTED==tuple(PACKAGES) and p.PROPOSALS==tuple(CANDIDATE_QUERIES)
    assert set(p.SPATIAL)==SPATIAL_TERMS and set(p.INSPECT)==set(QUERIES)&INSPECTION_TERMS
    assert set(FIELDS["required"])==set(PATCH_FIELDS)
    assert METHODS["open_drawer"]==(0,("approach_m","trial_m","travel_m","pull_steps"))
    def accepted(method,param,value):
        return check_skill_literals(method,{param:ast.Constant(value=value)}) is None
    tested={}
    domain=set(p.PROPOSALS)|set(p.SPATIAL)|{"__invalid__"}
    for method,expected in [("locate",p.QUERIES),("look_closer",p.PRINTED),("candidates",p.PROPOSALS),("inspect_instance",p.QUERIES)]:
        assert {v for v in domain if accepted(method,"query",v)}==set(expected);tested[method]=len(expected)
    for method,param,items in [("look_closer","side",p.SIDES),("inspect_instance","side",p.SIDES),
                              ("observe_container","side",p.BASKET_SIDES),("pick","kind",p.KINDS),
                              ("grasp_options","kind",p.KINDS),("carry_segment","segment",p.SEGMENTS)]:
        assert all(accepted(method,param,i) for i in items) and not accepted(method,param,"__invalid__")
    illegal={"spatial":"skills.locate('middle drawer handle')","object":"skills.look_closer('basket')",
             "goal":"skills.locate('middle drawer handle')","long":"skills.look_closer('plate')"}
    src=lambda call:"def run(api, skills, task_meta):\n    "+call+"\n"
    fixture={"prior_output":json.dumps({"modules":{k:src(v) for k,v in illegal.items()}}),"static_error":"first error"}
    summary=diagnostics(fixture)["static_error"]
    for k,call in illegal.items():
        assert f"{k}.py: line 2:" in summary and call in summary
    # The published loop example must pass the original static compiler.
    review("def run(api, skills, task_meta):\n    xs = skills.candidates('can')\n    for i in range(3):\n        if i < len(xs):\n            return xs[i]\n")
    return {"query_methods_checked":tested,"literal_values_and_runtime_domains":True,
            "all_four_diagnostic_messages":True,"bounded_index_loop":True}
