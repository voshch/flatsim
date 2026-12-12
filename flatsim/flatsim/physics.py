"""Physics engine of a world: Box2D on the host, Warp or the batched core on a device (CUDA when visible), `auto` taking Warp when a CUDA device is visible."""

from __future__ import annotations

import typing

from flatsim.params import Dynamics, Physics
from flatsim.world import FlatWorld

if typing.TYPE_CHECKING:
    from flatsim.batch_world import BatchWorld
    from flatsim.warp_world import WarpWorld

    World = FlatWorld | WarpWorld | BatchWorld


def resolve(physics: Physics) -> Physics:
    """The engine `physics` stands for."""
    if physics is not Physics.AUTO:
        return physics
    import warp as wp

    wp.config.quiet = True
    wp.init()
    return Physics.WARP if wp.is_cuda_available() else Physics.BOX2D


def make_world(dt: float, dynamics: Dynamics = Dynamics.RIGID, physics: Physics = Physics.BOX2D) -> World:
    if physics is Physics.BATCH:
        import warp as wp

        from flatsim.batch_world import BatchWorld

        wp.config.quiet = True
        wp.init()
        return BatchWorld(dt, dynamics, 'cuda' if wp.is_cuda_available() else 'cpu')
    if resolve(physics) is Physics.WARP:
        from flatsim.warp_world import WarpWorld

        return WarpWorld(dt, dynamics)
    return FlatWorld(dt, dynamics)
