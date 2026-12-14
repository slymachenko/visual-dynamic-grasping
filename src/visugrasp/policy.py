"""The task logic as an explicit sequence of steps. Deliberately a plain class, no state-machine library.

Everything is inferred from what the camera sees, there is no fixed slot layout. One cycle:
    1. detect all cylinders and rollers on the table
    2. stack: pick a random roller, put it over a random cylinder, until rollers or cylinders run out
    3. unstack: take each cylinder out of its roller, one by one, and put it where that roller was taken from
After a cycle the cylinders and rollers have swapped places, so the next cycle can start with a fresh detection.
Objects that found no partner stay where they are.

Assumptions: the cylinder is taller than the roller (it can be grasped through it); the roller stays at the
cylinder's old position when the cylinder is pulled out."""

import logging
import random
from dataclasses import dataclass

from spatialmath import SE3

from visugrasp.hardware.robot import Robot
from visugrasp.perception import DetectedObject, Perception

log = logging.getLogger(__name__)


class NothingToPick(RuntimeError):
    pass


@dataclass
class Stack:
    cylinder: DetectedObject  # where the cylinder (and now the stack) stands
    roller: DetectedObject  # where the roller came from: the cylinder goes there when unstacked


class StackingPolicy:
    def __init__(
        self, robot: Robot, perception: Perception, rng: random.Random | None = None
    ):
        self.robot, self.perception = robot, perception
        self.rng = rng or random.Random()

    def run_cycle(self) -> None:
        cylinders, rollers = self.detect()
        logging.info(f"DETECTED {len(cylinders)} cylinders and {len(rollers)} rollers")
        logging.info(f"STACKING NOW...")
        stacks = self.stack_all(cylinders, rollers)
        logging.info(f"STACKED ALL")
        logging.info(f"UNSTACKING NOW...")
        self.unstack_all(stacks)
        logging.info(f"UNSTACKED ALL")

    def detect(self) -> tuple[list[DetectedObject], list[DetectedObject]]:
        self.robot.go_home()  # get the arm out of the camera view
        detections = self.perception.detect()
        cylinders = [d for d in detections if d.obj.name == "cylinder"]
        rollers = [d for d in detections if d.obj.name == "roller"]
        log.info("detected %d cylinders, %d rollers", len(cylinders), len(rollers))
        if not cylinders or not rollers:
            raise NothingToPick(
                "Need at least one cylinder and one roller on the table"
            )
        return cylinders, rollers

    def stack_all(
        self, cylinders: list[DetectedObject], rollers: list[DetectedObject]
    ) -> list[Stack]:
        """Random roller onto random cylinder, until one of the two kinds is used up."""
        cylinders, rollers = list(cylinders), list(rollers)
        self.rng.shuffle(cylinders)
        self.rng.shuffle(rollers)
        stacks = []
        for cylinder, roller in zip(cylinders, rollers):
            self.robot.pick(roller.obj.grasp_pose(roller.T_B_O))
            roller_base = cylinder.T_B_O * SE3(0, 0, cylinder.obj.height)
            self.robot.place(roller_base * roller.obj.T_O_G)
            stacks.append(Stack(cylinder, roller))
        return stacks

    def unstack_all(self, stacks: list[Stack]) -> None:
        """Cylinder out of its roller, into the place the roller was taken from. The roller stays."""
        for stack in stacks:
            cyl = stack.cylinder
            self.robot.pick(cyl.obj.grasp_pose(cyl.T_B_O))
            self.robot.place(stack.roller.T_B_O * cyl.obj.T_O_G)

    def run(self, n_cycles: int | None = None) -> None:
        """Run cycles until n_cycles is reached (None = until a cycle finds nothing to do)."""
        done = 0
        try:
            while n_cycles is None or done < n_cycles:
                self.run_cycle()
                done += 1
                log.info("cycle %d done", done)
        except NothingToPick as e:
            log.warning("Stopping: %s", e)
        finally:
            self.robot.go_home()
