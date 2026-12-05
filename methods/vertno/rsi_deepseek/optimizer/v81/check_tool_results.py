"""Offline advisory checks for the public robot API. Does not execute or rewrite policies."""
import argparse
import ast
import json
from pathlib import Path


# These actions return dictionaries on both success and failure in the frozen V8.1 API.
FIELDS = {
    "move_delta": "ok", "move_to": "ok", "open_gripper": "ok", "close_gripper": "ok",
    "pick_at": "ok", "place_at": "ok", "pull_linear": "ok", "read_package": "verified",
    "rank_between": "status == 'accepted'",
}

def operation(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        obj = node.func.value
        if isinstance(obj, ast.Name) and obj.id == "skills" and node.func.attr in FIELDS:
            return node.func.attr
    return None

def inspect_program(source):
    tree = ast.parse(source)
    warnings = []
    for node in tree.body:
        if isinstance(node, ast.Import) and any(x.name == "math" for x in node.names):
            warnings.append({"line": node.lineno, "code": "prebound_math",
                             "message": "The runner already supplies math. Omit import math; imports are not in the policy language."})
    def block(stmts, names):
        names = dict(names)
        for stmt in stmts:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                method = operation(stmt.value, names)
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        if method:
                            names[target.id] = method
                        else:
                            names.pop(target.id, None)
            if isinstance(stmt, ast.If):
                test = stmt.test
                while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                    test = test.operand
                method = operation(test, names)
                if method:
                    field = FIELDS[method]
                    check = "result.get('status') == 'accepted'" if method == "rank_between" else "result.get("+repr(field)+")"
                    warnings.append({"line": stmt.lineno, "code": "truth_of_result_record", "operation": method,
                             "message": f"{method} can return a nonempty failure dictionary. Test {check} to check its outcome."})
                yes = block(stmt.body, names)
                no = block(stmt.orelse, names)
                names = {k:v for k,v in yes.items() if no.get(k)==v}
            if isinstance(stmt, (ast.For, ast.While)):
                changed = block(stmt.body, names)
                names = {k:v for k,v in names.items() if changed.get(k)==v}
                names = block(stmt.orelse, names)
        return names
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef):
            block(fn.body, {})
    return warnings

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy",type=Path)
    args=parser.parse_args()
    if args.policy.suffix==".json":
        data=json.loads(args.policy.read_bytes())
        policies={k:v["task"] for k,v in data.items() if isinstance(v,dict) and isinstance(v.get("task"),str)}
        if not policies:parser.error("Expected a bindings JSON containing task source strings")
    else:policies={args.policy.name:args.policy.read_text(encoding="utf-8-sig")}
    print(json.dumps({k:inspect_program(v) for k,v in policies.items()},indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
