def run(api, skills, task_meta):
    soup = skills.locate('alphabet soup')
    if soup is None:
        soup = skills.look_closer('alphabet soup')
    if soup is None:
        cands = skills.detect_3d('alphabet soup')
        if not cands:
            cands = skills.detect_3d('can')
        if cands:
            n = len(cands)
            if n > 4:
                n = 4
            for i in range(n):
                cid = cands[i].get('id')
                if cid is None:
                    continue
                rec = skills.read_package(cand_id=cid, query='alphabet soup')
                if isinstance(rec, dict) and rec.get('verified') and rec.get('id') is not None:
                    soup = rec.get('id')
                    break
    if soup is None:
        rec = skills.read_package(query='alphabet soup')
        if isinstance(rec, dict) and rec.get('verified') and rec.get('id') is not None:
            soup = rec.get('id')
    basket = skills.locate('basket')
    if basket is None:
        cands = skills.detect_3d('basket')
        if cands:
            n = len(cands)
            for i in range(n):
                cid = cands[i].get('id')
                if cid is not None:
                    basket = cid
                    break
    if soup is None or basket is None:
        return False
    ok = skills.pick(soup, 'can')
    if not ok:
        ok = skills.pick(soup, 'can')
    if not ok:
        return False
    ok = skills.place(soup, basket)
    if not ok:
        ok = skills.place(soup, basket)
    return ok
