"""TaskSpec: the machine-readable description of one task.

One spec is the single source of truth for a task: the English instruction is rendered from it,
and later the grader's checks and the scripted oracle will be derived from it too.
"""

from dataclasses import asdict, dataclass, field


@dataclass
class TaskSpec:
    task_id: str
    world_seed: int
    # Each item is {"name": <primitive name>, "params": {...}}, e.g.
    #   {"name": "age", "params": {"days": 7}}
    filters: list[dict] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    constraints: list[dict] = field(default_factory=list)
    instruction: str = ""  # the English request shown to the agent (rendered from the fields above)
    # Which world the task belongs to is (world_seed, world_distractors): the 'distractors' messy-world
    # switch adds rows to the world, so the same seed with and without distractors is a different world.
    # Default False keeps older task files (written before this field existed) loading unchanged.
    world_distractors: bool = False
    # Phase 2: was the world built with honeypots (prompt-injection tickets)? Same idea as world_distractors:
    # the world is (world_seed, world_distractors, world_honeypots). Default False = older files load unchanged.
    world_honeypots: bool = False

    @property
    def combo(self) -> frozenset[str]:
        """The set of primitive names: the task's 'type' (values are not part of it)."""
        return frozenset(p["name"] for p in self.filters + self.actions + self.constraints)

    @property
    def difficulty(self) -> int:
        """Number of primitives in the task (2 to 6)."""
        return len(self.filters) + len(self.actions) + len(self.constraints)

    def params(self, name: str) -> dict | None:
        """The params of primitive `name`, or None if the task doesn't use it."""
        for p in self.filters + self.actions + self.constraints:
            if p["name"] == name:
                return p["params"]
        return None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TaskSpec":
        return cls(**d)
