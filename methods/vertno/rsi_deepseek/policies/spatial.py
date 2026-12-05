def run(api, skills, task_meta):
    bowl = None
    plate = None
    r = skills.rank_between('black bowl', 'plate', 'ramekin')
    if not (isinstance(r, dict) and r.get('status') == 'accepted'):
        r = skills.rank_between('bowl', 'plate', 'ramekin')
    if isinstance(r, dict) and r.get('status') == 'accepted':
        bowl = r.get('target_id')
        plate = r.get('first_id')
    if bowl is None:
        bowl = skills.locate('black bowl')
    if bowl is None:
        bowl = skills.locate('bowl')
    if plate is None:
        plate = skills.locate('plate')
    if plate is None:
        cands = skills.detect_3d('plate')
        if cands:
            n = len(cands)
            for i in range(n):
                cid = cands[i].get('id')
                if cid is not None:
                    plate = cid
                    break
    if bowl is None:
        cands = skills.detect_3d('black bowl')
        if not cands:
            cands = skills.detect_3d('bowl')
        if cands:
            n = len(cands)
            for i in range(n):
                cid = cands[i].get('id')
                if cid is not None:
                    bowl = cid
                    break
    if bowl is None or plate is None:
        return False
    ok = skills.pick(bowl, 'rim')
    if not ok:
        ok = skills.pick(bowl, 'rim')
    if not ok:
        return False
    ok = skills.place(bowl, plate)
    if not ok:
        ok = skills.place(bowl, plate)
    return ok
