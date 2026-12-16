string name
Ring[] rings   # each ring becomes two-sided wall segments
float64 z_min  # lower end of the z extent, m
float64 z_max  # upper end of the z extent, m
bool dynamic   # a rigid body physics moves, its pose on /flatsim/object_poses
float64 mass   # kg of a dynamic outline
float64 x      # body origin of a dynamic outline, map frame, m
float64 y
float64 yaw    # rad
