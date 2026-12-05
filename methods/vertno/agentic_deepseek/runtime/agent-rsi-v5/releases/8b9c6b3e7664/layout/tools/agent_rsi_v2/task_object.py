def run(api, skills, task_meta):
    basket = skills.locate("basket")
    soup = skills.locate("alphabet soup")
    if basket and not soup:
        soup = skills.look_closer("alphabet soup")
    if basket and soup and skills.pick(soup, "can", approach_m=0.055, lift_m=0.032):
        return skills.place(soup, basket)
    return False

