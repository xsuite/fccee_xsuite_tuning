"""Physical magnets and monitors shared by nominal and seeded FCC-ee lines."""

import numpy as np


def bpm_names(table):
    """Return unique BPMs in lattice order, before cycling the machine."""
    return list(dict.fromkeys(name for name in table.env_name if name.startswith('bpm_')))


def magnet_inventory(line):
    """Group touching magnet pieces across thin inserts, keeping inserts separate."""
    tt = line.get_table()
    groups = []
    previous_thick = None
    for name, kind, s, end in zip(tt.env_name, tt.element_type, tt.s_start, tt.s_end):
        if kind not in ('Bend', 'RBend', 'Quadrupole', 'Sextupole', 'Octupole', 'Multipole'):
            continue
        if name.startswith(('hcor_', 'vcor_', 'inj_kick')):
            continue
        el = line.get(name)
        if kind == 'Multipole':
            # Include installed higher-order IR magnets, including zero settings.
            if not name.startswith(('oc', 'dec')):
                raise ValueError(f'Unclassified multipole {name}')
            order = 4 if name.startswith('dec') else 3
        else:
            order = {'Bend': 0, 'RBend': 0, 'Quadrupole': 1, 'Sextupole': 2,
                     'Octupole': 3}[kind]
        # Beam suffixes follow the piece index in the combined lattice.
        family = name.removesuffix('.p').removesuffix('.e').rsplit('.', 1)[0]
        strength = float(el.main_strength) / (float(el.length) or 1.0)
        signature = (family, kind, strength)
        # An octupole/decapole at the centre of an IR sextupole is a separate
        # error source, but does not divide the sextupole's alignment or trim
        # circuit. Keep the last finite-length magnet across such thin inserts.
        if (previous_thick is not None and previous_thick['signature'] == signature
                and np.isclose(s, previous_thick['end'], atol=1e-8, rtol=0)
                and end > s):
            previous_thick['names'].append(name)
            previous_thick['end'] = float(end)
        else:
            group = dict(names=[name], kind=kind, order=order,
                         s=float(s), end=float(end), signature=signature)
            groups.append(group)
            if end > s:
                previous_thick = group
    for group in groups:
        group['centre'] = (group['s'] + group['end']) / 2
    return tt, groups


def set_multipole_orders(line, groups):
    """Identify thin octupoles and decapoles even when their strength is zero."""
    for group in groups:
        if group['kind'] == 'Multipole':
            for name in group['names']:
                line.env[name].main_order = group['order']


def sextupole_groups(line, inventory=None):
    """Use the original physical grouping, before any trims or errors were applied."""
    if inventory is None and 'tuning_errors' in line.metadata:
        # Existing machines already record the physical groups in installation order.
        magnets = line.metadata['tuning_errors']['magnets']
        sextupoles = set(line.get_table().rows.match(element_type='Sextupole').env_name)
        return [g['names'] for g in magnets.values() if g['names'][0] in sextupoles]
    if inventory is None:
        _, inventory = magnet_inventory(line)
    return [g['names'] for g in inventory if g['kind'] == 'Sextupole']
