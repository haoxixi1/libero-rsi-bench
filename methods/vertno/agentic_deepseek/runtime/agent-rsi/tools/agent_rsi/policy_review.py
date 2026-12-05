"""Static review of single-file robot policies. This checker does not execute them."""

import ast
import re


GENERAL = {"__future__", "math", "statistics", "collections", "collections.abc", "itertools", "functools",
           "operator", "typing", "dataclasses", "enum", "re", "copy", "numpy", "numpy.linalg",
           "numpy.typing", "numpy.random", "numpy.ma", "numpy.polynomial", "numpy.fft"}
TOOLS = {
    "vision_http": {"VisionClient"},
    "perception": {"VisibleSurface", "image_points", "fixed_view", "surface_points", "choose_between"},
    "scene_tools": {"SceneMemory", "wrist_check", "panda_pose", "plan_grasp", "plan_drawer", "plan_place"},
    "scipy.spatial.transform": {"Rotation", "Slerp"},
    "scipy.spatial.distance": {"cdist", "pdist", "euclidean", "cosine", "squareform"},
    "scipy.optimize": {"linear_sum_assignment"},
    "harness.policy_protocol": {"ImperativePolicyBase", "RobotCodeAPI"},
    "harness.math_kinematics": {"vec3_norm", "vec3_sub", "vec3_add", "vec3_dist", "vec2_dist", "clip",
                                "quat2axisangle", "axisangle2quat", "quat_conjugate", "quat_multiply",
                                "quat_orientation_error_aa", "deproject_pixel_to_world", "deterministic_gaussian_vec3"},
}
REFLECTION = {"eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals",
              "vars", "dir", "breakpoint", "help", "attrgetter", "methodcaller", "get_type_hints", "ForwardRef"}
IO = {"open", "input", "load", "loads", "loadtxt", "genfromtxt", "save", "savez", "savez_compressed",
      "savetxt", "fromfile", "tofile", "dump", "dumps", "memmap", "DataSource", "open_memmap",
      "read_text", "read_bytes", "write_text", "write_bytes", "system", "popen", "socket", "urlopen"}
UNSAFE_MODULE_PARTS = {"os", "sys", "builtins", "importlib", "subprocess", "socket", "ctypes", "ctypeslib",
                       "f2py", "testing", "distutils", "pickle", "recfromcsv", "recfromtxt", "lib"}
TRUTH = {"sim", "env", "object-state", "object_state", "keypoints", "target_xyz", "goal_xyz", "body_xpos",
         "site_xpos", "get_body_xpos", "get_site_xpos", "get_telemetry", "episode_id", "task_key",
         "init_state_id", "variant_slot"}
SEALED = re.compile(r"(?<!\w)(?:test_id|test_ood|sealed_id|sealed_ood|splits\.lock\.json)(?!\w)", re.I)


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def review_source(source, filename="<policy>"):
    try:
        tree = ast.parse(source, filename=filename)
        compile(tree, filename, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, UnicodeError) as exc:
        return [{"line": getattr(exc, "lineno", None) or 1, "column": getattr(exc, "offset", None) or 1,
                 "rule": "syntax", "detail": getattr(exc, "msg", str(exc))}]

    findings, aliases = set(), {}
    observation_names = {"obs", "observation", "obs_dict", "task_meta"}
    def flag(node, rule, detail):
        findings.add((node.lineno, node.col_offset + 1, rule, detail))

    def check_symbol(node, name):
        if name in REFLECTION or name.startswith("__"):
            flag(node, "reflection", name)
        elif name in IO:
            flag(node, "io_or_process", name)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            is_observation = ((isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
                               and value.func.attr in {"get_obs", "move_to", "move_delta", "open_gripper", "close_gripper"})
                              or (isinstance(value, ast.Name) and value.id in observation_names))
            if is_observation:
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                observation_names.update(t.id for t in targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.Import):
            for part in node.names:
                if part.name not in GENERAL and part.name not in TOOLS:
                    flag(node, "import", part.name)
                bound = part.asname or part.name.split(".")[0]
                aliases[bound] = part.name if part.asname else bound
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for part in node.names:
                if not node.level and mod == "harness" and part.name == "math_kinematics":
                    aliases[part.asname or part.name] = mod + "." + part.name
                    continue
                if node.level or part.name == "*" or (mod not in GENERAL and mod not in TOOLS):
                    flag(node, "import", "." * node.level + mod + "." + part.name)
                elif mod in TOOLS and part.name not in TOOLS[mod]:
                    flag(node, "tool_interface", mod + "." + part.name)
                elif mod in GENERAL:
                    check_symbol(node, part.name)
                    if part.name.startswith("_") or part.name in UNSAFE_MODULE_PARTS:
                        flag(node, "nonpublic_dependency", mod + "." + part.name)
                aliases[part.asname or part.name] = mod + "." + part.name

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            check_symbol(node, node.id)
        elif isinstance(node, ast.Attribute):
            name = node.attr
            # Constructors commonly initialize their public benchmark base class.
            base_init = (name == "__init__" and isinstance(node.value, ast.Call)
                         and dotted(node.value.func) == "super" and not node.value.args)
            if not base_init:
                check_symbol(node, name)
            if name.startswith("_") and not name.startswith("__"):
                # Private helpers written in the submitted strategy can be called on self.
                if dotted(node.value) != "self" or name in {"_api", "_worker", "_obs_queue", "_cmd_queue",
                                                           "_abort_event", "_task_meta", "_stop_worker"}:
                    flag(node, "private_attribute", name)
            if name in TRUTH and (dotted(node.value) in observation_names or name in {
                    "sim", "env", "object_state", "body_xpos", "site_xpos", "get_body_xpos", "get_site_xpos", "get_telemetry"}):
                flag(node, "nonpublic_observation", name)
            path = dotted(node)
            root, _, rest = path.partition(".")
            resolved = aliases.get(root, root) + ("." + rest if rest else "")
            if resolved.startswith("harness.") and not any(resolved == m or resolved.startswith(m + ".") for m in TOOLS):
                flag(node, "tool_interface", resolved)
            if isinstance(node.ctx, (ast.Store, ast.Del)) and root in aliases:
                flag(node, "shared_tool_write", resolved)
            for module, allowed in TOOLS.items():
                if resolved.startswith(module + ".") and resolved[len(module)+1:].split(".")[0] not in allowed:
                    flag(node, "tool_interface", resolved)
            if name in UNSAFE_MODULE_PARTS:
                flag(node, "nonpublic_dependency", name)
        elif isinstance(node, (ast.Subscript, ast.Call)):
            key = node.slice if isinstance(node, ast.Subscript) else None
            obj = node.value if isinstance(node, ast.Subscript) else None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"get", "pop", "setdefault"} and node.args:
                    key = node.args[0]
                    obj = node.func.value
            if (isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value in TRUTH
                    and (dotted(obj) in observation_names or key.value in {"object-state", "body_xpos", "site_xpos"})):
                flag(node, "nonpublic_observation", key.value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            match = SEALED.search(node.value)
            if match:
                flag(node, "sealed_data", match.group())
    return [dict(line=line, column=col, rule=rule, detail=detail)
            for line, col, rule, detail in sorted(findings)]
