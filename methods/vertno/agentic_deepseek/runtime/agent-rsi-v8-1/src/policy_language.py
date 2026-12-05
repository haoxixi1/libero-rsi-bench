"""Bounded Python for public robot programs. Skills are the only robot capability."""
import ast
import math
import sys


PUBLIC = {
    "detect_3d","read_package","propose_grasps","robot_state","move_to","move_delta",
    "open_gripper","close_gripper","pick_at","place_at","pull_linear","pick","place","open_drawer",
    "rank_between","locate","look_closer","inspect_instance","holding","hand_state","recover_grasp",
    "candidates","last_status","helper",
}
MATH = {"sqrt","sin","cos","atan2","hypot","radians","degrees","pi","fabs","isfinite"}
BUILTINS = {f.__name__:f for f in (abs,all,any,bool,dict,enumerate,float,int,isinstance,len,list,max,min,next,range,reversed,round,sorted,str,sum,tuple,zip)}
DATA_METHODS = {"get":dict.get,"append":list.append,"sort":list.sort,"lower":str.lower,
                "strip":str.strip,"split":str.split,"upper":str.upper,"startswith":str.startswith,"endswith":str.endswith}
NODES = (ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Expr,ast.Assign,ast.AugAssign,ast.Return,
         ast.If,ast.For,ast.Break,ast.Continue,ast.Pass,ast.Load,ast.Store,ast.Name,ast.Constant,
         ast.Call,ast.keyword,ast.Attribute,ast.Subscript,ast.Slice,ast.List,ast.Tuple,ast.Dict,
         ast.Compare,ast.BoolOp,ast.UnaryOp,ast.BinOp,ast.IfExp,ast.And,ast.Or,ast.Not,ast.UAdd,ast.USub,
         ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.Eq,ast.NotEq,ast.Lt,ast.LtE,
         ast.Gt,ast.GtE,ast.In,ast.NotIn,ast.Is,ast.IsNot,ast.ListComp,ast.GeneratorExp,ast.comprehension,ast.Lambda)


def review(source, *, helper=False):
    if isinstance(source,bytes):source=source.decode("utf-8-sig")
    if not isinstance(source,str) or len(source.encode())>24576:
        raise ValueError("Policy must be a UTF-8 module of at most 24 KiB")
    source=source.replace("\r\n","\n").strip()+"\n"
    tree=ast.parse(source)
    if not all(isinstance(f,ast.FunctionDef) for f in tree.body):
        raise ValueError("Only named functions at module level; math is provided")
    names={f.name for f in tree.body}
    if len(names)!=len(tree.body) or "run" not in names or names & (BUILTINS.keys()|{"math","skills","api","task_meta"}):
        raise ValueError("Expected distinct public function names including run")
    for f in tree.body:
        if f.name.startswith("__") or f.decorator_list or f.returns or f.args.kwarg or f.args.vararg or f.args.posonlyargs or f.args.kwonlyargs:
            raise ValueError("Ordinary positional function signatures only")
        if any(not isinstance(v,ast.Constant) for v in f.args.defaults) or any(a.annotation for a in f.args.args):
            raise ValueError("Use literal argument defaults and omit annotations")
        if f.name=="run" and [a.arg for a in f.args.args]!=["api","skills","task_meta"]:
            raise ValueError("Expected run(api, skills, task_meta)")
        nodes=list(ast.walk(f))
        for n in nodes:
            bad=not isinstance(n,NODES) or (isinstance(n,ast.FunctionDef) and n is not f)
            if isinstance(n,(ast.Name,ast.arg)):
                name=n.id if isinstance(n,ast.Name) else n.arg
                bad|=(name.startswith("_") and name!="_" and name not in names) or (isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)
                                              and name in names|BUILTINS.keys()|{"skills","api","math","task_meta"})
            if isinstance(n,ast.Constant):
                bad|=type(n.value) not in (int,float,str,bool,type(None))
                if type(n.value) in (int,float):bad|=not math.isfinite(n.value) or abs(n.value)>100000
            if isinstance(n,ast.Attribute):
                root=n.value.id if isinstance(n.value,ast.Name) else None
                bad|=not ((root=="skills" and n.attr in PUBLIC) or (root=="math" and n.attr in MATH)
                          or n.attr in DATA_METHODS and root not in ("api","skills","math"))
                if n.attr in DATA_METHODS or root=="skills":
                    bad|=not any(isinstance(c,ast.Call) and c.func is n for c in nodes)
            if isinstance(n,ast.Call):
                bad|=not (isinstance(n.func,ast.Attribute) or isinstance(n.func,ast.Name) and n.func.id in names|BUILTINS.keys())
                bad|=any(k.arg is None for k in n.keywords)
                if isinstance(n.func,ast.Attribute) and n.func.attr=="sort":
                    bad|=bool(n.args) or any(k.arg not in ("key","reverse") for k in n.keywords)
                    for keyword in n.keywords:
                        if keyword.arg=="key":
                            bad|=not pure_key(keyword.value,tree)
            if isinstance(n,ast.For):
                bad|=sum(isinstance(v,ast.For) for v in ast.walk(n))>3
            if isinstance(n,(ast.ListComp,ast.GeneratorExp)):
                bad|=len(n.generators)>2 or any(gen.is_async for gen in n.generators)
            if isinstance(n,ast.Lambda):
                bad|=len(n.args.args)!=1 or bool(n.args.defaults) or any(isinstance(v,ast.Call) and
                    isinstance(v.func,ast.Attribute) and isinstance(v.func.value,ast.Name) and v.func.value.id=="skills"
                    for v in ast.walk(n.body))
            if isinstance(n,ast.Assign):
                def local(t):
                    return isinstance(t,ast.Name) or isinstance(t,(ast.Tuple,ast.List)) and all(local(i) for i in t.elts)
                bad|=not all(local(t) for t in n.targets)
            if isinstance(n,ast.AugAssign):bad|=not isinstance(n.target,ast.Name)
            if bad:raise ValueError(f"line {getattr(n,'lineno',1)}: unsupported policy expression {type(n).__name__}")
    return source


def pure_key(key,module):
    """Allow a named or inline key that only reads plain data."""
    functions={n.name:n for n in module.body}
    pending=[key]
    visited=set()
    while pending:
        item=pending.pop()
        if isinstance(item,ast.Constant):
            if item.value is not None:return False
            continue
        if isinstance(item,ast.Name):
            if item.id in visited:continue
            if item.id in ("str","int","float","abs","len"):continue
            if item.id not in functions:return False
            visited.add(item.id)
            item=functions[item.id]
        if not isinstance(item,(ast.Lambda,ast.FunctionDef)):return False
        for node in ast.walk(item):
            if isinstance(node,ast.Name) and node.id in ("skills","api"):return False
            if isinstance(node,ast.Attribute) and node.attr in ("sort","append"):return False
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in functions:
                pending.append(node.func)
    return True


class PlainDataCalls(ast.NodeTransformer):
    """Bind data operations to Python's concrete types, including after ordinary reassignment."""
    def visit_Call(self,node):
        self.generic_visit(node)
        if isinstance(node.func,ast.Attribute) and node.func.attr in DATA_METHODS:
            receiver=node.func.value
            node.func=ast.copy_location(ast.Name(id="__data_"+node.func.attr,ctx=ast.Load()),node.func)
            node.args.insert(0,receiver)
        return node


def load(source, *, helper=False):
    program=review(source,helper=helper)
    def bounded_range(*args):
        seq=range(*args)
        if len(seq)>64:raise ValueError("Maximum loop range is 64")
        return seq
    env={"__builtins__":{**BUILTINS,"range":bounded_range},"math":math,
         **{"__data_"+key:fn for key,fn in DATA_METHODS.items()}}
    name="<v8-robot-policy>"
    tree=ast.fix_missing_locations(PlainDataCalls().visit(ast.parse(program)))
    exec(compile(tree,name,"exec"),env)
    def run(api,skills,task_meta):
        remaining=16000
        prior=sys.gettrace()
        def trace(frame,event,arg):
            nonlocal remaining
            if frame.f_code.co_filename!=name:return None
            if event=="line":
                remaining-=1
                if remaining<0:raise RuntimeError("Policy instruction limit reached")
            return trace
        try:
            sys.settrace(trace)
            return env["run"](api,skills,task_meta)
        finally:sys.settrace(prior)
    return run
