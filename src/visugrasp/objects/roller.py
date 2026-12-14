from spatialmath import SE3

from visugrasp.objects.base import GraspableObject


class Roller(GraspableObject):
    name = "roller"
    height = 0.02
    symmetric = True
    inner_radius = 0.0125  # [m] 125mm
    outer_radius = 0.0275  # [m] 275mm

    @property
    def T_O_G(self) -> SE3:
        # displacement = IR + (OR - IR) / 2
        displacement = (
            Roller.inner_radius + (Roller.outer_radius - Roller.inner_radius) / 2
        )
        return SE3(0, displacement, self.height + self.tcp_offset) * SE3.RPY(
            -180, 0, 0, unit="deg"
        )
