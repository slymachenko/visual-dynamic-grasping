"""Static layout of the table: where the slots are (robot frame) and what sits in them."""

from dataclasses import dataclass, field
from spatialmath import SE3


@dataclass
class Slot:
    name: str
    T_B_S: SE3  # slot pose in robot base frame
    content: str | None = None  # "cylinder", "cylinder+roller", None


@dataclass
class Workcell:
    slots: list[Slot] = field(default_factory=list)

    def free_slot(self) -> Slot:
        raise NotImplementedError

    def slot_with(self, content: str) -> Slot:
        raise NotImplementedError
