def run(api, skills, task_meta):
    basket = skills.locate("basket")
    if not basket:
        return False
    soup = skills.locate("alphabet soup")
    if not soup:
        soup = skills.look_closer("alphabet soup")
    if not soup:
        return False
    tomato = skills.locate("tomato sauce", exclude=(soup,))
    if not tomato:
        tomato = skills.look_closer("tomato sauce", exclude=(soup,))
    if not tomato or tomato == soup:
        return False
    if not skills.pick(soup, "can"):
        return False
    if not skills.place(soup, basket, reserve_slot=True):
        return False
    if not skills.pick(tomato, "can"):
        return False
    if not skills.place(tomato, basket, avoid=(soup,)):
        return False
    return skills.in_container(soup, basket)

