"""Family corrections that survive loading new nominal optics strengths."""


def install_correction_knob(env, name, add):
    """Keep a family nominal and route its dependants through a corrected total.

    Parameters
    ----------
    env : xtrack.Environment
        Environment to modify in place.
    name : str
        Existing nominal family variable. Its value or expression is preserved.
    add : xdeps expression or float
        Correction term to append, in the same units as the family variable.
        Referenced variables must already exist; their values are unchanged.

    Notes
    -----
    On first installation, existing dependants are redirected to
    ``name.total``, defined as ``name + add``. Loading new nominal strengths
    into ``name`` therefore preserves the correction.
    Further corrections on the same family append to the total without
    renaming it again or resetting earlier trims.
    """
    total = name + '.total'
    if total not in env.vars:
        env.vars.rename(name, total)
        expression = env.vars.get_expr(total)
        env[name] = env[total] if expression is None else expression
        env[total] = env.ref[name]
    env.ref[total] += add
