"""Episode-level guidance; teacher actions never become on-policy samples."""
from dataclasses import dataclass, asdict
import math


@dataclass
class Curriculum:
    cohorts: int
    enabled: bool = True
    strong_fraction: float = .8
    warm_fraction: float = .1
    taper_fraction: float = .2
    next_cohort: int = 0

    def __post_init__(self):
        if type(self.cohorts) is not int or self.cohorts < 3:
            raise ValueError('At least three cohorts exercise withdrawal')
        if not 0 <= self.strong_fraction < 1 or not 0 < self.warm_fraction < 1 or not 0 < self.taper_fraction < 1:
            raise ValueError('Invalid curriculum fraction')
        if self.warm_fraction + self.taper_fraction >= 1:
            raise ValueError('An autonomous phase is mandatory')

    def phase(self, index=None):
        i = self.next_cohort if index is None else index
        if not 0 <= i < self.cohorts:
            raise ValueError('Curriculum index outside configured budget')
        warm = max(1, round(self.cohorts * self.warm_fraction))
        taper = max(1, round(self.cohorts * self.taper_fraction))
        if not self.enabled or i >= warm+taper:
            return dict(name='autonomous', teacher_fraction=0., imitation_factor=0., teacher_episodes=0)
        factor = 1. if i < warm else (warm+taper-i)/(taper+1)
        fraction = self.strong_fraction * factor
        # Whole closed episodes protect the on-policy continuation law.
        # Round upward so even a five-cohort pilot exercises taper collection.
        count = math.ceil(fraction/(1-fraction)-1e-12)
        return dict(name='warm' if i < warm else 'taper', teacher_fraction=fraction,
                    imitation_factor=factor, teacher_episodes=count)

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        expected = self.state_dict()
        expected['next_cohort'] = state['next_cohort']
        if state != expected or not 0 <= state['next_cohort'] <= self.cohorts:
            raise ValueError('Curriculum configuration mismatch')
        self.next_cohort = state['next_cohort']


@dataclass(frozen=True)
class CohortData:
    trajectory: object
    frames: tuple
    origin: str
    metrics: dict

    def require_actor(self):
        if self.origin != 'actor_on_policy_rollout_data':
            raise ValueError('Teacher-forced likelihood is not behavior likelihood; native update refused')

    def require_teacher(self):
        if self.origin != 'teacher_demonstration_data':
            raise ValueError('Only genuine teacher labels may enter imitation')
