"""Common interface for the independently defined corrections."""

from xtrack.match import OptimizeLine


class CorrectionOptimizer(OptimizeLine):
    """An ordinary line optimizer with correction metrics and stopping goals.

    Builders supply ordinary functions from their correction modules. Each
    function receives this optimizer as its first argument; callers only supply
    Twiss and any reporting options. Diagnostics never run actions.
    The workflow owns evaluation, sequencing and whole-machine rollback.
    """

    def __init__(self, line, reference_twiss, *, settings, compute_metrics, goal,
                 print_metrics=None, nominal_knob_values=None, **kwargs):
        super().__init__(line=line, action_results=[reference_twiss],
                         assert_within_tol=False, show_call_counter=False, **kwargs)
        self.reference = reference_twiss
        self.settings = settings
        # Store functions, not partials containing self: the latter create
        # optimizer -> callback -> optimizer cycles retaining dense responses.
        self._compute_metrics_function = compute_metrics
        self._goal_function = goal
        self._print_metrics_function = print_metrics
        self.nominal_knob_values = dict.fromkeys((v.name for v in self.vary), 0.)
        if nominal_knob_values is not None:
            self.nominal_knob_values.update(nominal_knob_values)

    def run_lstsq(self, *args, tag_outcome=False, **kwargs):
        """Apply a correction without evaluating or tagging its outcome by default."""
        self._check_response_lifetime()
        return super().run_lstsq(*args, tag_outcome=tag_outcome, **kwargs)

    def step(self, *args, **kwargs):
        self._check_response_lifetime()
        return super().step(*args, **kwargs)

    def set_response(self, response):
        result = super().set_response(response)
        self._response_released = False
        return result

    def release_response(self):
        """Free dense response/SVD caches, keeping diagnostics and knob state."""
        self.set_response(None)
        self._response_released = True

    def _check_response_lifetime(self):
        if getattr(self, '_response_released', False):
            raise RuntimeError('Correction response released; rebuild before solving')

    def compute_metrics(self, tw):
        return self._compute_metrics_function(self, tw)

    def goal(self, tw):
        return self._goal_function(self, tw)

    def print_metrics(self, tw, *, log=print):
        if self._print_metrics_function is None:
            log(f'{self.name}:', self.compute_metrics(tw))
        else:
            self._print_metrics_function(self, tw, log=log)
