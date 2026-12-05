def run(api, skills, task_meta):
    plate = skills.locate("plate")
    ramekin = skills.locate("ramekin")
    if not plate or not ramekin:
        return False
    bowl = skills.locate("black bowl", between=(plate, ramekin))
    if bowl and skills.pick(bowl, "rim", approach_m=0.055, lift_m=0.032):
        return skills.place(bowl, plate)
    return False

