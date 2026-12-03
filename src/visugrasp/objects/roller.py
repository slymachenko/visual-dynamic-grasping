from spatialmath import SE3

from visugrasp.objects.base import GraspableObject


class Roller(GraspableObject):
    name = "roller"
    height = 0.01  # TODO measure
    symmetric = True

    @property
    def T_O_G(self) -> SE3:
        return SE3(0, 0, self.height) * SE3.RPY(
            180, 0, 0, unit="deg"
        )  # TODO: grasp on rim or through the hole?
