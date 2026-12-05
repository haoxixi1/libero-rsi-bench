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
            if n > 5:
                n = 5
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
    sauce = skills.locate('tomato sauce')
    if sauce is None:
        sauce = skills.look_closer('tomato sauce')
    if sauce is None:
        cands = skills.detect_3d('tomato sauce')
        if not cands:
            cands = skills.detect_3d('can')
        if cands:
            n = len(cands)
            if n > 5:
                n = 5
            for i in range(n):
                cid = cands[i].get('id')
                if cid is None:
                    continue
                rec = skills.read_package(cand_id=cid, query='tomato sauce')
                if isinstance(rec, dict) and rec.get('verified') and rec.get('id') is not None:
                    sauce = rec.get('id')
                    break
    if sauce is None:
        rec = skills.read_package(query='tomato sauce')
        if isinstance(rec, dict) and rec.get('verified') and rec.get('id') is not None:
            sauce = rec.get('id')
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
    if soup is None or sauce is None or basket is None:
        return False
    ok = skills.pick(soup, 'can')
    if not ok:
        ok = skills.pick(soup, 'can')
    if not ok:
        return False
    placed = skills.place(soup, basket, reserve_slot=True)
    if not placed:
        placed = skills.place(soup, basket)
    if not placed:
        return False
    ok = skills.pick(sauce, 'can')
    if not ok:
        ok = skills.pick(sauce, 'can')
    if not ok:
        return False
    placed = skills.place(sauce, basket, avoid=(soup,))
    if not placed:
        placed = skills.place(sauce, basket, avoid=(soup,))
    return placed
