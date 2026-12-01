"""Clean-optics matching for the continuous beta-increase scan."""

import xtrack as xt


IPS = ['ipa', 'ipd', 'ipg', 'ipj']
IP = 'ipd'
START = 'end_ds_start_straight_ipd.p'
END = 'end_straight_start_ds_ipd.p'
KNOBS_LEFT = ['kqd16l', 'kqf17l', 'kqd18l', 'kqf19l', 'kqd20l',
              'kqd8m', 'kqf9m', 'kqd10m']
KNOBS_RIGHT = ['kqf17r', 'kqd18r', 'kqf19r', 'kqd20r',
               'kqd8mr', 'kqf9mr', 'kqd10mr']
KNOBS_LEFT = [name + '.p' for name in KNOBS_LEFT]
KNOBS_RIGHT = [name + '.p' for name in KNOBS_RIGHT]
OPTICS_KNOBS = KNOBS_LEFT + KNOBS_RIGHT + ['kqf2.p', 'kqd1.p', 'ksf1.p', 'ksd1.p']


def match_beta_optics(line, reference, beta_factor, *, max_betx_right=2000.,
                      delta_chrom=1e-6, alpha_ip=(0., 0.)):
    """Match both straight halves, then restore reference tunes and chroma.

    Uses fixed nominal boundary conditions. The caller chooses starting strengths and the beta
    ceiling; return optimizers and Twiss tables for interactive inspection.
    """
    init_left = reference.get_twiss_init(START)
    init_right = reference.get_twiss_init(END)
    targets_ip = [
        xt.Target('betx', at=IP, value=beta_factor * reference['betx', IP],
                  tol=1e-8, weight=10),
        xt.Target('bety', at=IP, value=beta_factor * reference['bety', IP],
                  tol=1e-10, weight=1000),
        xt.TargetSet(alfx=alpha_ip[0], alfy=alpha_ip[1], at=IP, tol=1e-7),
    ]
    opt_left = line.match(
        solve=False, method='4d', chrom=False, start=START, end=IP, init=init_left,
        vary=xt.VaryList(KNOBS_LEFT, step=1e-8), targets=targets_ip,
        n_steps_max=80)
    opt_left.solve()
    opt_right = line.match(
        solve=False, method='4d', chrom=False, start=IP, end=END, init=init_right, init_at=END,
        vary=xt.VaryList(KNOBS_RIGHT, step=1e-8), targets=targets_ip,
        n_steps_max=80)
    opt_right.solve()
    opt_right = opt_right.clone(add_targets=[
        xt.Target(lambda tw: tw.betx.max(), xt.LessThan(max_betx_right),
                  tol=1e-3, weight=1e-3, tag='max_betx')])
    opt_right.solve()
    tw_local = line.twiss4d(start=START, end=END, init=init_left, chrom=False)
    opt_tunes = line.match(
        solve=False, method='4d', chrom=False,
        vary=xt.VaryList(['kqf2.p', 'kqd1.p'], step=1e-8),
        targets=xt.TargetSet(qx=reference.qx, qy=reference.qy, tol=1e-8))
    opt_tunes.solve()
    opt_chroma = line.match(
        solve=False, method='4d', delta_chrom=delta_chrom,
        vary=xt.VaryList(['ksf1.p', 'ksd1.p'], step=1e-5),
        targets=xt.TargetSet(dqx=reference.dqx, dqy=reference.dqy, tol=1e-3))
    opt_chroma.solve()
    tw = line.twiss4d(delta_chrom=delta_chrom)
    return dict(opt_left=opt_left, opt_right=opt_right, opt_tunes=opt_tunes,
                opt_chroma=opt_chroma, tw_local=tw_local, tw=tw)
