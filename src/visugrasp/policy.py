"""The task logic as an explicit sequence of steps."""

from visugrasp.hardware.robot import Robot
from visugrasp.perception import Perception
from visugrasp.workcell import Workcell


class StackingPolicy:
    """One cycle:
        1. pick a cylinder (perception)      -> place in a free slot
        2. pick a roller (perception)        -> place over the cylinder, cylinder goes through the hole
        3. pick the cylinder out of the roller -> place in another free slot
    then repeat."""

    def __init__(self, robot: Robot, perception: Perception, workcell: Workcell):
        self.robot, self.perception, self.workcell = robot, perception, workcell

    def run_cycle(self) -> None:
        self.cylinder_to_slot()
        self.roller_on_cylinder()
        self.cylinder_out_of_roller()

    def cylinder_to_slot(self) -> None:
        raise NotImplementedError

    def roller_on_cylinder(self) -> None:
        raise NotImplementedError

    def cylinder_out_of_roller(self) -> None:
        raise NotImplementedError

    def run(self, n_cycles: int | None = None) -> None:
        raise NotImplementedError
