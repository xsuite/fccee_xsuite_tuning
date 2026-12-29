"""Correction family offsets and the common nonlinear-strength switch."""

from contextlib import contextmanager
import numpy as np
import xtrack as xt


def correction_knob_names(line):
    """Return every installed trim to save and restore, including disabled families."""
    circuits = line.metadata['correction_knobs']
    knobs = circuits['orbit']['x']['knobs'] + circuits['orbit']['y']['knobs']
    for family in ('coupling', 'optics', 'tunes', 'chromaticity'):
        knobs.extend(circuits[family]['knobs'])
    return list(dict.fromkeys(knobs))


@contextmanager
def nominal_family_probes(line, family, response):
    """Enable one zeroed trim family for numerical probes, leaving cached fits untouched."""
    if response is not None:
        yield
        return
    circuits = line.metadata['correction_knobs']
    knobs = circuits[family]['knobs']
    switch = circuits['switches'][family]
    saved, enabled = line.get(knobs), line[switch]
    try:
        line.set(knobs, np.zeros(len(knobs)))
        line[switch] = 1.
        yield
    finally:
        line[switch] = enabled
        line.set(knobs, saved)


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


def install_nonlinear_switch(line):
    """Attach on_nonlinear to magnetic strengths of sextupole order and higher.

    Preserve existing expressions and scale relative errors only when they do
    not already follow a ramped main strength. Record and return the affected
    magnet names. Call once, before installing nonlinear correction trims.
    """
    line['on_nonlinear'] = 1.0
    controlled = []
    magnet_types = (
        xt.Bend,
        xt.RBend,
        xt.Quadrupole,
        xt.Sextupole,
        xt.Octupole,
        xt.Multipole,
    )
    for name in dict.fromkeys(line.element_names):
        element = line.element_dict[name]
        if not isinstance(element, magnet_types):
            continue
        main_is_nonlinear = isinstance(element, (xt.Sextupole, xt.Octupole)) or (
            isinstance(element, xt.Multipole) and element.main_order >= 2
        )
        changed = False
        # Preserve existing family expressions, including currently zero ones.
        for field in ('k2', 'k2s', 'k3', 'k3s'):
            if hasattr(element, field):
                strength = getattr(line.ref[name], field)
                strength *= line.ref['on_nonlinear']
                setattr(line.ref[name], field, strength)
                changed = True
        fields = ['knl', 'ksl']
        # Relative errors in sextupoles/octupoles/etc. already follow their
        # ramped main strength. Multiplying these again would give a squared
        # ramp. Relative nonlinear errors in dipoles/quads need the knob here.
        if not main_is_nonlinear:
            fields += ['knl_rel', 'ksl_rel']
        for field in fields:
            if not hasattr(element, field):
                continue
            for order in range(2, len(getattr(element, field))):
                ref = getattr(line.ref[name], field)[order]
                if getattr(element, field)[order] != 0 or ref._expr is not None:
                    getattr(line.ref[name], field)[order] *= line.ref['on_nonlinear']
                    changed = True
        if changed:
            controlled.append(name)

    circuits = line.metadata.setdefault('correction_knobs', {})
    circuits['nonlinear_magnets'] = controlled
    circuits.setdefault('switches', {})['nonlinear'] = 'on_nonlinear'
    return controlled
