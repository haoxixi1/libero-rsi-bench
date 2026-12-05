"""Review and apply one task-scoped, old-text-anchored RSI edit. No model code runs here."""
import ast
import difflib
import hashlib
import math

TASKS = ("spatial", "object", "goal", "long")
METHODS = {
    "candidates": (1, ("query",)),
    "grasp_options": (2, ("track_id","kind","approach_m")),
    "last_status": (0, ()),
    "locate": (1, ("query","between","exclude")),
    "look_closer": (1, ("query","exclude","side")),
    "holding": (0, ("track_id",)),
    "helper": (1, ("action","track_id","container_id")),
    "pick": (2, ("track_id","kind","approach_m","lift_m","grasp_rank")),
    "place": (2, ("track_id","container_id","avoid","reserve_slot","clearance_m","drop_gap_m")),
    "in_container": (2, ("track_id","container_id")),
    "observe_container": (1, ("container_id","side")),
    "container_report": (1, ("container_id","track_id")),
    "carry_segment": (2, ("track_id","container_id","segment","clearance_m")),
    "open_drawer": (0, ("approach_m","trial_m","travel_m","pull_steps")),
}
QUERIES = ("black bowl", "plate", "ramekin", "alphabet soup", "tomato sauce", "basket")
PACKAGES = ("alphabet soup", "tomato sauce")
CANDIDATE_QUERIES = (*QUERIES,"drawer handle","middle drawer handle","cabinet","can","carton")
RANGES = {
    "pick": {"approach_m": (.035, .085), "lift_m": (.025, .055), "grasp_rank": (0, 2)},
    "grasp_options": {"approach_m": (.035, .085)},
    "place": {"clearance_m": (.025, .080), "drop_gap_m": (.010, .024)},
    "carry_segment": {"clearance_m": (.025,.080)},
    "open_drawer": {"approach_m": (.035, .075), "trial_m": (.012, .025),
                    "travel_m": (.090, .200), "pull_steps": (3, 6)},
}
SKILL_METHODS = set(METHODS)
BUILTINS = {"abs": abs, "bool": bool, "float": float, "int": int, "len": len,
            "max": max, "min": min, "range": range, "round": round}
META = {"instruction", "standard_steps", "extended_steps", "max_macro_turns", "control_mode"}
NODES = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Expr, ast.Constant, ast.Return,
         ast.If, ast.For, ast.Break, ast.Continue, ast.Pass, ast.Assign, ast.AugAssign, ast.Name, ast.Store,
         ast.Load, ast.Call, ast.keyword, ast.Attribute, ast.BoolOp, ast.And, ast.Or, ast.Compare,
         ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn,
         ast.UnaryOp, ast.Not, ast.UAdd, ast.USub, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
         ast.Tuple, ast.List, ast.Dict, ast.IfExp, ast.Subscript)
RESERVED = {"api", "skills", "task_meta", "run", *BUILTINS}
MAX_DIFF_LINES = 48
PATCH_FIELDS = frozenset(("task","parent_sha256","hypothesis","expected_stage","edits"))
DIAGNOSIS_LIMIT = 600


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def canonical_source(source):
    if isinstance(source, bytes):
        source = source.decode("utf-8-sig")
    if not isinstance(source, str) or len(source.encode("utf-8")) > 24576:
        raise ValueError("Task module must be UTF-8 and at most 24 KiB")
    return source.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"


def literal_loop(node):
    if isinstance(node, (ast.List, ast.Tuple)):
        return len(node.elts) <= 12 and all(isinstance(v, (ast.Constant, ast.Name)) for v in node.elts)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        args = [v.value for v in node.args if isinstance(v, ast.Constant) and type(v.value) is int]
        if node.keywords or len(args) != len(node.args) or not 1 <= len(args) <= 3:
            return False
        try:
            return len(range(*args)) <= 12
        except (ValueError, OverflowError):
            return False
    return False


def number_literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        signed = number_literal(node.operand)
        if signed is not None:
            return -signed if isinstance(node.op, ast.USub) else signed
    return None


def valid_counter(update, fn, nodes):
    # Limit += and -= to numeric counters with a prior unconditional initialization.
    if (not isinstance(update.target, ast.Name) or not isinstance(update.op, (ast.Add, ast.Sub))
            or number_literal(update.value) is None):
        return False
    name = update.target.id
    assignments = [n for n in nodes if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    if any(isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == name for n in nodes):
        return False
    return (any(n in fn.body and n.lineno < update.lineno for n in assignments)
            and all(number_literal(n.value) is not None for n in assignments))


def check_skill_literals(method, arguments):
    for name, value in arguments.items():
        if name == "query" and isinstance(value, ast.Constant):
            allowed = PACKAGES if method == "look_closer" else CANDIDATE_QUERIES if method == "candidates" else QUERIES
            if value.value not in allowed:
                return "unknown public query for " + method
        if name == "side" and isinstance(value,ast.Constant):
            options=("center","near","far","left","right") if method=="observe_container" else ("auto","left","right")
            if value.value not in options:return "Unknown side for "+method
        if name=="segment" and isinstance(value,ast.Constant) and value.value not in ("lift","over"):
            return "Unknown carrying segment"
        if name == "kind" and isinstance(value, ast.Constant) and value.value not in ("rim", "can"):
            return "unknown public grasp kind"
        if name == "reserve_slot" and isinstance(value, ast.Constant) and type(value.value) is not bool:
            return "reserve_slot is a boolean"
        bounds = RANGES.get(method, {}).get(name)
        if bounds and (isinstance(value, ast.Constant) or number_literal(value) is not None):
            number = number_literal(value)
            if number is None or not bounds[0] <= number <= bounds[1] or (name in ("pull_steps","grasp_rank") and type(number) is not int):
                return f"{method}.{name} is outside the public parameter range"
    return None


def review(source, *, helper=False):
    text = canonical_source(source)
    tree = ast.parse(text)
    body = list(tree.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body.pop(0)
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef) or body[0].name != "run":
        raise ValueError("Submit one function: def run(api, skills, task_meta)")
    fn = body[0]
    args = fn.args
    if (fn.decorator_list or fn.returns or args.vararg or args.kwarg or args.posonlyargs or args.kwonlyargs
            or args.defaults or [a.arg for a in args.args] != ["api", "skills", "task_meta"]
            or any(a.annotation for a in args.args)):
        raise ValueError("The run signature is fixed")
    if sum(1 for n in ast.walk(tree) if isinstance(n, ast.For)) > 3:
        raise ValueError("Use at most three short loops")
    nodes = list(ast.walk(tree))
    parents = {id(c):n for n in nodes for c in ast.iter_child_nodes(n)}
    local_names = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx,ast.Store)}
    if len(nodes) > 1800:
        raise ValueError("Task module is too complex to review")
    for n in nodes:
        detail = None
        if not isinstance(n, NODES) or (isinstance(n, ast.FunctionDef) and n is not fn):
            detail = "unsupported Python construct " + type(n).__name__
        elif isinstance(n, ast.Name) and (n.id.startswith("_") or isinstance(n.ctx, ast.Store) and n.id in RESERVED):
            detail = "reserved name"
        elif isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load):
            parent=parents.get(id(n))
            if n.id not in local_names|RESERVED:
                detail="undefined local name"
            elif n.id in ("api","skills","task_meta"):
                allowed=(n.id=="skills" and isinstance(parent,ast.Attribute) and parent.value is n
                         or n.id=="task_meta" and isinstance(parent,ast.Subscript) and parent.value is n)
                if not allowed:detail="public interface objects may not be aliased or passed as values"
            elif n.id in BUILTINS and not (isinstance(parent,ast.Call) and parent.func is n):
                detail="builtin functions may only be called directly"
        elif isinstance(n, ast.Assign) and not all(isinstance(t, ast.Name) for t in n.targets):
            detail = "only local names may be assigned"
        elif isinstance(n, ast.AugAssign) and not valid_counter(n, fn, nodes):
            detail = "only a numeric local with an earlier top-level literal initializer may use += or -= with a literal"
        elif isinstance(n, ast.For) and (not isinstance(n.target, ast.Name) or not literal_loop(n.iter) or
                any(isinstance(k, ast.For) for child in n.body + n.orelse for k in ast.walk(child))):
            detail = "only a bounded, unnested loop is allowed"
        elif isinstance(n, ast.Call):
            direct = isinstance(n.func, ast.Name) and n.func.id in BUILTINS
            skill = (isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                     and n.func.value.id == "skills" and n.func.attr in SKILL_METHODS)
            if not (direct or skill) or any(k.arg is None for k in n.keywords):
                detail = "call outside the frozen skill interface"
            elif skill:
                required,order=METHODS[n.func.attr]
                keys=[kw.arg for kw in n.keywords];used=list(order[:len(n.args)])+keys
                if (len(n.args)>len(order) or any(k not in order for k in keys) or len(set(used))!=len(used)
                        or any(k not in used for k in order[:required])):
                    detail="skill arguments do not match the public method signature"
                else:
                    arguments = dict(zip(order, n.args))
                    arguments.update((kw.arg, kw.value) for kw in n.keywords)
                    detail = check_skill_literals(n.func.attr, arguments)
        elif isinstance(n, ast.Attribute):
            if not (isinstance(n.value, ast.Name) and n.value.id == "skills" and n.attr in SKILL_METHODS
                    and any(isinstance(call, ast.Call) and call.func is n for call in nodes)):
                detail = "only direct frozen skill calls are allowed"
        elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "task_meta":
            allowed_meta=META|{"helper_action","helper_target","helper_destination"} if helper else META
            if not isinstance(n.slice, ast.Constant) or n.slice.value not in allowed_meta:
                detail = "nonpublic task metadata"
        elif isinstance(n, ast.Constant):
            if type(n.value) not in (str, int, float, bool, type(None)):
                detail = "unsupported public literal"
            if isinstance(n.value, str) and len(n.value)>1500:
                detail = "excessive string literal"
            if type(n.value) in (int, float) and (abs(n.value)>100000 or not math.isfinite(n.value)):
                detail = "out-of-range numeric literal"
        if helper and isinstance(n,ast.Attribute) and n.attr=="helper":
            detail="A helper cannot call itself or another helper"
        if detail:
            raise ValueError(f"line {getattr(n, 'lineno', 1)}: {detail}")
    compile(tree, "<reviewed task>", "exec", dont_inherit=True)
    return text


def load_task(source, *, helper=False):
    source = review(source,helper=helper)
    namespace = {"__builtins__": dict(BUILTINS)}
    exec(compile(source, "<frozen task module>", "exec", dont_inherit=True), namespace)
    return namespace["run"]


def validate_reply_fields(request, required):
    if not isinstance(request, dict) or not required <= request.keys() <= required | {"diagnosis"}:
        raise ValueError("Unexpected or missing model response fields")
    if "diagnosis" in request:
        note = request["diagnosis"]
        if not isinstance(note, str) or not note.strip() or len(note) > DIAGNOSIS_LIMIT:
            raise ValueError(f"diagnosis must be a nonempty public note of at most {DIAGNOSIS_LIMIT} characters")


def apply_edit(base, request, task):
    base = canonical_source(base)
    validate_reply_fields(request, PATCH_FIELDS)
    if task not in TASKS or request.get("task") != task or request.get("parent_sha256") != checksum(base.encode()):
        raise ValueError("Task or parent SHA-256 does not match the selected lineage")
    if not isinstance(request.get("hypothesis"), str) or not request["hypothesis"].strip() or request.get("expected_stage") not in ("S1","S2","S3","S4","S5"):
        raise ValueError("Supply one failure hypothesis and one expected_stage S1-S5")
    edits = request.get("edits")
    if not isinstance(edits, list) or not 1 <= len(edits) <= 4:
        raise ValueError("Supply one to four exact old/new code spans")
    spans=[]
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {"old","new"}:
            raise ValueError("Each edit contains exactly old and new")
        old,new=edit["old"],edit["new"]
        if not isinstance(old,str) or not old or not isinstance(new,str) or old == new or base.count(old) != 1:
            raise ValueError("Each old span must uniquely match its unmodified parent")
        lo=base.index(old)
        spans.append((lo,lo+len(old),new))
    spans.sort()
    if any(b[0]<a[1] for a,b in zip(spans,spans[1:])):
        raise ValueError("Overlapping edits")
    text=base
    for lo,hi,new in reversed(spans):
        text=text[:lo]+new+text[hi:]
    result=review(text)
    before,after=base.splitlines(True),result.splitlines(True)
    changed=sum((b-a)+(d-c) for op,a,b,c,d in difflib.SequenceMatcher(None,before,after,autojunk=False).get_opcodes() if op!="equal")
    if not 1 <= changed <= MAX_DIFF_LINES:
        raise ValueError(f"Patch changes {changed} added/removed lines; limit is {MAX_DIFF_LINES}")
    diff="".join(difflib.unified_diff(before,after,fromfile="a/task_"+task+".py",tofile="b/task_"+task+".py"))
    return result,diff


def public_contract():
    return {
        "signature":"def run(api, skills, task_meta)", "skill_methods":sorted(SKILL_METHODS),
        "queries":list(QUERIES), "candidate_queries":list(CANDIDATE_QUERIES), "numeric_ranges_inclusive":RANGES,
        "syntax": {
            "module":"One unannotated run function, optional docstring. Return a value or return early.",
            "values":"Local names, strings, numbers, booleans, None, tuple/list/dict literals, subscripts, "
                     "if/elif/else, conditional expressions, and/or/not, comparisons, + - * /.",
            "loops":"At most three non-nested for loops per module, at most 12 iterations each. Use a literal "
                    "list/tuple of names or constants, or range with integer literal arguments. break and continue are allowed.",
            "counters":"A local initialized unconditionally at function level to a numeric literal may use += or -= "
                       "with a numeric literal. Use ordinary local assignments for other expressions.",
            "builtins":sorted(BUILTINS), "optional_metadata_keys":sorted(META),
            "access":"Call skills.method(...) directly. Use literal keys for task_meta. No attribute reads, api calls, "
                     "method aliases, .get/.append/.format, imports, helper functions, comprehensions, while, "
                     "exception handling, tuple unpacking or file/network access.",
        },
        "max_source_bytes":24576, "max_changed_lines":MAX_DIFF_LINES, "max_exact_edits":4,
        "patch_fields":sorted(PATCH_FIELDS), "optional_diagnosis":f"brief public observation, up to {DIAGNOSIS_LIMIT} characters",
    }

