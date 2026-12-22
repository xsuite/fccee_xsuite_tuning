"""Common interface for the independently defined corrections."""

from functools import partial

from xtrack.match import OptimizeLine


class CorrectionOptimizer(OptimizeLine):
    """An ordinary line optimizer with correction metrics and stopping goals.

    Builders supply ordinary functions from their correction modules. Each
    function receives this optimizer as its first argument; callers only supply
    action results and any reporting options. Diagnostics never run actions.
    The workflow owns evaluation, sequencing and whole-machine rollback.
    """

    def __init__(self, line, reference_twiss, *, settings, compute_metrics, goal,
                 print_metrics=None,
                 action_results=None, **kwargs):
        if action_results is None:
            action_results = [reference_twiss]
        super().__init__(line=line, action_results=action_results,
                         assert_within_tol=False, show_call_counter=False, **kwargs)
        self.reference = reference_twiss
        self.settings = settings
        self.compute_metrics = partial(compute_metrics, self)
        self.goal = partial(goal, self)
        if print_metrics is not None:
            self.print_metrics = partial(print_metrics, self)

    def correction_direction(self, measured, *, knob_regularization_weight=0.,
                             knob_regularization_target=None):
        """Propose physical increments from a retained reading at the current knobs."""
        return self.compute_lstsq_step(
            action_results={self.measurement: measured},
            knob_regularization_weight=knob_regularization_weight,
            knob_regularization_target=knob_regularization_target)

    def run_lstsq(self, *args, tag_outcome=False, **kwargs):
        """Apply a correction without evaluating or tagging its outcome by default."""
        return super().run_lstsq(*args, tag_outcome=tag_outcome, **kwargs)

    def print_metrics(self, tw, *, log=print):
        log(f'{self.name}:', self.compute_metrics(tw))
