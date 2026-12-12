"""
A cogrid feature that computes the movable distance from
the type of object to the agent.
"""

from collections import deque
from enum import IntEnum

from cogrid.backend import xp
from cogrid.core.features import Feature, register_feature_type
from cogrid.core.objects import get_object_id_from_char, object_to_idx


class ObjectType(IntEnum):
    """The different types of objects that can be in the environment."""
    ONION_DISPENSER = 0
    TOMATO_DISPENSER = 1
    BROCCOLI_DISPENSER = 2
    MUSHROOM_DISPENSER = 3
    POT_1 = 4
    POT_2 = 5
    POT_3 = 6
    POT_4 = 7
    DISH_DISPENSER_1 = 8
    DISH_DISPENSER_2 = 9
    DISH_DISPENSER_3 = 10
    DISH_DISPENSER_4 = 11
    DELIVERY_1 = 12
    DELIVERY_2 = 13

    def environment_value(self, scope: str) -> int:
        """Return the value of the object type in the environment."""
        match self:
            case ObjectType.ONION_DISPENSER:
                return object_to_idx("onion_stack", scope=scope)
            case ObjectType.TOMATO_DISPENSER:
                return object_to_idx("tomato_stack", scope=scope)
            case ObjectType.BROCCOLI_DISPENSER:
                return object_to_idx("broccoli_stack", scope=scope)
            case ObjectType.MUSHROOM_DISPENSER:
                return object_to_idx("mushroom_stack", scope=scope)
            case ObjectType.POT_1 | ObjectType.POT_2 | ObjectType.POT_3 | ObjectType.POT_4:
                return object_to_idx("pot", scope=scope)
            case ObjectType.DISH_DISPENSER_1 | ObjectType.DISH_DISPENSER_2 | ObjectType.DISH_DISPENSER_3 | ObjectType.DISH_DISPENSER_4:
                return object_to_idx("plate_stack", scope=scope)
            case ObjectType.DELIVERY_1 | ObjectType.DELIVERY_2:
                return object_to_idx("delivery_zone", scope=scope)

    def order_number(self) -> int:
        """Return the order number of the object type."""
        match self:
            case ObjectType.ONION_DISPENSER | ObjectType.TOMATO_DISPENSER | ObjectType.BROCCOLI_DISPENSER | ObjectType.MUSHROOM_DISPENSER:
                return 0
            case ObjectType.POT_1 | ObjectType.DISH_DISPENSER_1 | ObjectType.DELIVERY_1:
                return 0
            case ObjectType.POT_2 | ObjectType.DISH_DISPENSER_2 | ObjectType.DELIVERY_2:
                return 1
            case ObjectType.POT_3 | ObjectType.DISH_DISPENSER_3:
                return 2
            case ObjectType.POT_4 | ObjectType.DISH_DISPENSER_4:
                return 3


def build_bfs_distance_map(
    object_type: ObjectType,
    layout: xp.ndarray,
    scope: str = "overcooked",
) -> xp.ndarray:
    """
    Build a BFS distance map from the given object type to each cell in the layout.

    Args:
        object_type: The type of object to compute distances from.
        layout: The layout of the environment as a 2D array.
    Returns:
        A 2D array of the same shape as layout, where each cell contains the distance
        from the object type to that cell. Cells that are not reachable will have a distance of -1.
    """
    distance_map = xp.full(layout.shape, -1, dtype=xp.int32)

    # The desired value to find in the layout
    desired_value = object_type.environment_value(scope)
    # The desired idx of the object type in the layout
    desired_idx = object_type.order_number()

    # Find the start cell for the given object type
    start_cell: tuple[int, int] | None = None
    # The number of the given object type observed
    num_observed: int = 0

    # Find the start cell for the given object type in the layout
    for y in range(layout.shape[0]):
        for x in range(layout.shape[1]):
            if layout[y, x] == desired_value:
                if num_observed == desired_idx:
                    start_cell = (y, x)
                    break
                num_observed += 1
        if start_cell is not None:
            break

    # If we can't find the start cell, return the distance map with all
    # -1s
    if start_cell is None:
        return distance_map

    distance_map_values = [[-1 for _ in range(layout.shape[1])] for _ in range(layout.shape[0])]
    start_y, start_x = start_cell
    distance_map_values[start_y][start_x] = 0

    queue = deque([(start_y, start_x)])
    while queue:
        y, x = queue.popleft()
        next_distance = distance_map_values[y][x] + 1

        for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if not (0 <= next_y < layout.shape[0] and 0 <= next_x < layout.shape[1]):
                continue

            if distance_map_values[next_y][next_x] != -1:
                continue

            cell_value = layout[next_y, next_x]
            # In a cogrid object-type map, empty/free floor cells are encoded
            # as 0 and 1. Objects and walls are impassable.
            if int(cell_value) not in (0, 1) and (next_y, next_x) != start_cell:
                continue

            distance_map_values[next_y][next_x] = next_distance
            queue.append((next_y, next_x))

    return xp.array(distance_map_values, dtype=xp.int32)

@register_feature_type("object_distances")
class ObjectDistancesFeature(Feature):
    """
    A feature that calculates the BFS distance from each object type
    to each cell in the environment.  The agent then queries this 
    feature to get the distance from its current position to each
    of the object types.
    """
    per_agent = True
    focal_only = True
    obs_dim = len(ObjectType)

    @classmethod
    def build_feature_fn(cls, scope: str, env_config: dict | None = None):
        """
        Compute the BFS distance map from each object type to each cell
        in the environment, returning the result as an xp.array
        """
        if env_config is None:
            raise ValueError("ObjectDistancesFeature requires env_config with a grid layout.")

        layout_id = env_config.get("grid", {}).get("layout")
        if layout_id is None:
            raise ValueError("ObjectDistancesFeature requires env_config['grid']['layout'].")

        from cogrid.core.grid.layouts import get_layout

        layout_strings, _ = get_layout(layout_id)
        layout_values = [[0 for _ in row] for row in layout_strings]
        for y, row in enumerate(layout_strings):
            for x, char in enumerate(row):
                if char not in (" ", "+"):
                    object_id = get_object_id_from_char(char, scope=scope)
                    layout_values[y][x] = object_to_idx(object_id, scope=scope)
        layout = xp.array(layout_values, dtype=xp.int32)

        distance_maps = xp.stack(
            [
                build_bfs_distance_map(object_type, layout, scope=scope)
                for object_type in ObjectType
            ],
            axis=0,
        )

        def feature_fn(state, agent_idx):
            y, x = state.agent_pos[agent_idx]
            return distance_maps[:, y, x]

        return feature_fn
