# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
import numpy as np
cimport numpy as np
from libc.math cimport sqrt, atan2, fabs, M_PI


def forward_clear_fast(np.ndarray[np.float32_t, ndim=2] pts_body,
                       double clear_cone_deg,
                       double clear_range):
    cdef Py_ssize_t n = pts_body.shape[0]
    cdef Py_ssize_t i
    cdef float x, y, z
    cdef double ang, dist

    for i in range(n):
        x = pts_body[i, 0]
        y = pts_body[i, 1]
        z = pts_body[i, 2]
        ang = atan2(y, x) * 180.0 / M_PI
        if fabs(ang) < clear_cone_deg:
            dist = sqrt(x * x + y * y + z * z)
            if dist < clear_range:
                return False
    return True


def nearest_distance_along_dir_fast(np.ndarray[np.float32_t, ndim=2] pts_body,
                                    np.ndarray[np.float32_t, ndim=1] dir_body,
                                    double ang_tol_deg):
    cdef Py_ssize_t n = pts_body.shape[0]
    cdef Py_ssize_t i
    cdef float x, y, z
    cdef double dir_ang, ang, diff
    cdef double dist, min_dist

    if n == 0:
        return 999.0

    dir_ang = atan2(dir_body[1], dir_body[0]) * 180.0 / M_PI
    min_dist = 1e12

    for i in range(n):
        x = pts_body[i, 0]
        y = pts_body[i, 1]
        z = pts_body[i, 2]
        ang = atan2(y, x) * 180.0 / M_PI
        diff = ang - dir_ang
        while diff > 180.0:
            diff -= 360.0
        while diff < -180.0:
            diff += 360.0
        if fabs(diff) <= ang_tol_deg:
            dist = sqrt(x * x + y * y + z * z)
            if dist < min_dist:
                min_dist = dist

    if min_dist == 1e12:
        return 999.0
    return min_dist


def segment_is_safe_fast(np.ndarray[np.float32_t, ndim=1] drone_pos,
                         np.ndarray[np.float32_t, ndim=1] dir_world,
                         np.ndarray[np.float32_t, ndim=2] pts_world,
                         double step,
                         double sample_step,
                         double stop_radius):
    cdef Py_ssize_t n = pts_world.shape[0]
    cdef double t
    cdef double px, py, pz
    cdef float ox, oy, oz
    cdef double dx, dy, dz
    cdef double r2 = stop_radius * stop_radius

    if n == 0:
        return True

    t = 0.0
    while t <= step + 1e-6:
        px = drone_pos[0] + dir_world[0] * t
        py = drone_pos[1] + dir_world[1] * t
        pz = drone_pos[2] + dir_world[2] * t
        for i in range(n):
            ox = pts_world[i, 0]
            oy = pts_world[i, 1]
            oz = pts_world[i, 2]
            dx = ox - px
            dy = oy - py
            dz = oz - pz
            if dx * dx + dy * dy + dz * dz < r2:
                return False
        t += sample_step

    return True
