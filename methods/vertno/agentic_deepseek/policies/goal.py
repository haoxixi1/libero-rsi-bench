def run(api, skills, task_meta):
    ok = skills.open_drawer()
    if not ok:
        ok = skills.open_drawer()
    if not ok:
        ok = skills.open_drawer()
    return ok
