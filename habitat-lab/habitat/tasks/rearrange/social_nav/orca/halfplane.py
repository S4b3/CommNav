

from __future__ import division

import itertools

from numpy import dot, clip, array, sqrt
from numpy.linalg import det


class Line(object):
    """A line in space."""
    def __init__(self, point, direction):
        super(Line, self).__init__()
        self.point = array(point)
        self.direction = normalized(array(direction))


def get_closest_point(lines, optimal_point):
    """Find the point closest to optimal_point in the intersection of the
    closed half-planes defined by lines which are in Hessian normal form
    (point-normal form)."""
    
    point = optimal_point
    for i, line in enumerate(lines):
        # If this half-plane already contains the current point, all is well.
        if dot(point - line.point, line.direction) >= 0:
            continue

        # Otherwise, the new optimum must lie on the newly added line. Compute
        # the feasible interval of the intersection of all the lines added so
        # far with the current one.
        prev_lines = itertools.islice(lines, i)
        left_dist, right_dist = intersection(line, prev_lines)

        # Now project the optimal point onto the line segment defined by the
        # the above bounds. This gives us our new best point.
        point = project_point_on_line(line, optimal_point, left_dist, right_dist)
    return point

def project_point_on_line(line, point, left_bound, right_bound):
    """Project point onto the line segment defined by line, which is in
    point-normal form, and the left and right bounds with respect to line's
    anchor point."""
    new_dir = perp(line.direction)
    proj_len = dot(point - line.point, new_dir)
    clamped_len = clip(proj_len, left_bound, right_bound)
    return line.point + new_dir * clamped_len


def intersection(line, other_lines):
    """Compute the signed offsets of the interval on the edge of the
    half-plane defined by line that is included in the half-planes defined by
    other_lines.

    The offsets are relative to line's anchor point, in units of line's
    direction.

    """

    left_dist = float("-inf")
    right_dist = float("inf")

    for prev_line in other_lines:
        num1 = dot(prev_line.direction, line.point - prev_line.point)
        den1 = det((line.direction, prev_line.direction))
        
        # Situazione 1: if den=0 --> parallel lines
        if den1 == 0:
            # parallel half-planes
            if num1 < 0:
                # The intersection of the half-planes is empty; there is no solution.
                raise ArithmeticError('Parallel half-planes')
            else:
                # The half-planes intersect, but their lines don't cross, so ignore.
                continue

        # Signed offset of the point of intersection, relative to the line's
        # anchor point, in units of the line's direction.
        offset = num1 / den1
        if den1 > 0:
            # Point of intersection is to the right.
            right_dist = min((right_dist, offset))
        else:
            # Point of intersection is to the left.
            left_dist = max((left_dist, offset))

        if left_dist > right_dist:
            # The interval is inconsistent, so the feasible region is empty.
            raise ArithmeticError('Inconsistent half-planes')
    return left_dist, right_dist

def perp(a):
    """
    Returns the perpendicular vector to the input vector.

    Args:
        a (array-like): The input vector.

    Returns:
        array-like: The perpendicular vector to the input vector.

    """
    return array((a[1], -a[0]))

def norm_sq(x):
    """
    Computes the squared norm of a vector.

    Parameters:
    x (array-like): The input vector.

    Returns:
    float: The squared norm of the input vector.
    """
    return dot(x, x)

def norm(x):
    """
    Compute the Euclidean norm of a vector.

    Parameters:
    x (list or tuple): The input vector.

    Returns:
    float: The Euclidean norm of the input vector.
    """
    return sqrt(norm_sq(x))

def normalized(x):
    """
    Normalize a vector.

    Args:
        x (numpy.ndarray): The input vector.

    Returns:
        numpy.ndarray: The normalized vector.

    Raises:
        AssertionError: If the length of the input vector is zero.

    """
    l = norm_sq(x)
    assert l >= 0, (x, l)
    if l == 0 :
        return x
    return x / sqrt(l)





