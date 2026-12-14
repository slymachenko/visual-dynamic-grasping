from spatialmath import SE3

from visugrasp.objects.base import GraspableObject


class Cylinder(GraspableObject):
    name = "cylinder"
    height = 0.04
    symmetric = True  # circular in top view

    @property
    def T_O_G(self) -> SE3:
        return SE3(0, 0, self.height + self.tcp_offset) * SE3.RPY(
            -180, 0, 0, unit="deg"
        )
