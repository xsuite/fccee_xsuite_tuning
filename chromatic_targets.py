"""Real and imaginary coupling targets for both chromatic corrections."""


def coupling_targets(measurement, delta, ip_scale, bpm_scale, value):
    """Keep the real and imaginary parts separate for phase-sensitive predictions."""
    reference = measurement.reference
    prefix = f'off_{delta:+.4f}_' if delta else ''
    for key in ('f1001', 'f1010'):
        for part in ('real', 'imag'):
            for at, indices, scale in [('ip', reference.ip_indices, ip_scale),
                                       ('bpm', reference.bpm_indices, bpm_scale)]:
                def read(reading, key=key, part=part, indices=indices):
                    return getattr(reading[delta][key], part)[indices]
                yield measurement.target(read, value=value, weight=1/scale, tag=f'{prefix}{at}_{key}_{part}')
