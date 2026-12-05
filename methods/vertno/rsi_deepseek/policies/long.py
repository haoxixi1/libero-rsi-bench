def best_can(skills, exclude, want):
    cands = skills.detect_3d('can')
    best = None
    best_score = 0.0
    if not cands:
        return None
    for c in cands:
        cid = c.get('id')
        if cid is None:
            continue
        if cid in exclude:
            continue
        if c.get('label') != 'can':
            continue
        vp = c.get('verified_product')
        if vp is not None and want not in str(vp).lower():
            continue
        score = float(c.get('score') or 0.0)
        if best is None or score > best_score:
            best = cid
            best_score = score
    return best


def run(api, skills, task_meta):
    soup = skills.locate('alphabet soup')
    for side in ('auto', 'left', 'right'):
        if soup is not None:
            break
        st = skills.robot_state()
        rem = st.get('macros_remaining')
        if rem is None:
            rem = 25
        if int(rem) < 22:
            break
        got = skills.look_closer('alphabet soup', side=side)
        if got:
            soup = got

    sauce = skills.locate('tomato sauce')
    ex = ()
    if soup is not None:
        ex = (soup,)
    for side in ('auto', 'left', 'right'):
        if sauce is not None:
            break
        st = skills.robot_state()
        rem = st.get('macros_remaining')
        if rem is None:
            rem = 25
        if int(rem) < 22:
            break
        got = skills.look_closer('tomato sauce', side=side, exclude=ex)
        if got:
            sauce = got

    basket = skills.locate('basket')
    if basket is None:
        cands = skills.detect_3d('basket')
        if cands:
            for c in cands:
                cid = c.get('id')
                if cid is not None:
                    basket = cid
                    break
    if basket is None:
        return False

    if soup is None:
        if sauce is not None:
            soup = best_can(skills, (sauce,), 'alphabet')
        else:
            soup = best_can(skills, (), 'alphabet')

    if sauce is None:
        if soup is not None:
            sauce = best_can(skills, (soup,), 'tomato')
        else:
            sauce = best_can(skills, (), 'tomato')

    targets = []
    if soup is not None:
        targets.append(soup)
    if sauce is not None and sauce != soup:
        targets.append(sauce)
    if not targets:
        return False

    placed = []
    for tid in targets:
        ok = skills.pick(tid, 'can')
        if not ok:
            st = skills.robot_state()
            rem = st.get('macros_remaining')
            if rem is None:
                rem = 0
            if int(rem) > 9:
                ok = skills.pick(tid, 'can')
        if not ok:
            return False
        if len(targets) > 1 and len(placed) == 0:
            p = skills.place(tid, basket, reserve_slot=True)
        else:
            p = skills.place(tid, basket, avoid=tuple(placed))
        if not p:
            p = skills.place(tid, basket)
        if not p:
            return False
        placed.append(tid)
    return len(placed) == len(targets)
