"""One class per physical object: knows its name, size and HOW TO GRAB IT."""

from abc import ABC, abstractmethod

from spatialmath import SE3


class GraspableObject(ABC):
    name: str
    height: float = 0.0  # [m], object top above the table
    tcp_offset: float = -0.01  # [m], tool center point 5 mm below object top
    symmetric: bool = (
        False  # True: rotation about z is meaningless, only position matters
    )

    @property
    @abstractmethod
    def T_O_G(self) -> SE3:
        """Grasp frame relative to the object frame (like T_O_G in 07-grasping.py)."""

    def grasp_pose(self, T_B_O: SE3) -> SE3:
        return T_B_O * self.T_O_G
