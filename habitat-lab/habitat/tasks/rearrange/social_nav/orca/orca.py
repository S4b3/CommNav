from __future__ import division
import numpy
from numpy import array, sqrt, copysign, dot
from numpy.linalg import det

from habitat.tasks.rearrange.social_nav.orca.halfplane import (
    get_closest_point,
    Line,
    perp,
)

# For each robot A and potentially colliding robot B, compute smallest change
# in relative velocity 'avoidance_velocity' that avoids collision.
# Find normal 'normal_vector' to VO at that point.
# For each such velocity 'avoidance_velocity' and normal 'normal_vector', find half-plane.
# Intersect half-planes and pick velocity closest to A's preferred velocity.


# create the agents
# TODO: controllare questa classe nel nostro caso
class Agent(object):
    """A disk-shaped agent."""

    def __init__(self, position, velocity, radius, max_speed, pref_velocity):
        super(Agent, self).__init__()
        self.position = array(position)
        self.velocity = array(velocity)
        self.radius = radius
        self.max_speed = max_speed
        self.pref_velocity = array(pref_velocity)


# Compute ORCA solution for agent.
def orca(agent, colliding_agents, t, dt):
    """
    Project the ORCA constraints for the current agent with respect to all colliding agents
    and return the optimized half-plane for collision avoidance.
    """

    orca_lines = []

    for collider in colliding_agents:
        # avoidance velocity = u = the change in velocity needed for the agent to avoid colliding with the collider.
        # normal vector = n = the direction perpendicular to the line of collision, used to determine the direction in which the agent should adjust its velocity.
        u, n = avoidance_velocity(agent, collider, t, dt)
        if (collider.velocity == 0).all():
            orca_line = Line(agent.velocity + (u), n)
        # Create the ORCA constraint lines
        elif (agent.velocity == 0).all():
            orca_line = Line(agent.velocity, n)
        else:
            orca_line = Line(agent.velocity + (u / 2), n)
        orca_lines.append(orca_line)

    # return the closest point in the intersection region of all ORCA constraints + all ORCA constraints
    return get_closest_point(orca_lines, agent.pref_velocity)


def avoidance_velocity(agent, collider, t, dt):
    """
    Compute avoidance velocities for current agent and collider agent on time horizon t and time step dt.

    A collision situation happens if: ||displacement + rel_vel*t|| < sum_radii
    In other words, two agents collide at time t if their distance, considering their position and velocity,
    is less than the sum of their radii.

    Now: ||displacement + rel_vel*t|| < sum_radii =
         ||displacement/t + rel_vel|| < sum_radii/t =
         || rel_vel - (-displacement/t)|| < sum_radii/t

    || rel_vel - (-displacement/t)|| < sum_radii/t = D(-displacement/t; sum_radii/t) --> a disk with center and radius

    The velocity obstacle for A given B is the union of all disks D(-displacement/t; sum_radii/t) for t=0,...,time_horizon
    with time_horizon = tau
    """

    # inizializzazione delle variabili che ci servono
    displacement = -(agent.position - collider.position)
    rel_vel = agent.velocity - collider.velocity
    somma_raggi = agent.radius + collider.radius
    displacement_len_sq = norm_sq(displacement)

    # If the squared magnitude of the relative displacement is greater than or equal to the squared collision radius,
    # the agents are not intersecting.
    if displacement_len_sq >= somma_raggi * somma_raggi:

        # Compute agent adjusted center to make it time consistent
        center = (
            displacement
            / t
            * (1 - (somma_raggi * somma_raggi) / displacement_len_sq)
        )

        # Ortogonal vectors, a collision is not immediately happening but the agents are moving towards each other.
        if dot(rel_vel - center, center) < 0:

            # compute the adjusted velocity with respect to the time_horizon
            # this adjustment takes into account the movement of the agents over the time horizon and provides
            # a relative velocity vector that reflects their motion within time -> quanto velocemente si stanno muovendo
            # l'uno verso l'altro (per questo usiamo adjusted_velocity)

            adjusted_velocity = (
                rel_vel - displacement / t
            )  # spazio/tempo = displacement/time_horizon = mi da la velocità
            # u = smallest change in velocity
            u = (
                normalized(adjusted_velocity) * somma_raggi / t
            ) - adjusted_velocity
            n = normalized(adjusted_velocity)

        # Non-ortogonal vectors: agents are not moving towards each other but may still collide on the side.
        else:

            # step 1: rotate the relative displacement vector to align it with the sides of the cone.
            # This helps us understand how the current relative velocity relates to these boundaries.

            # Calculate the length of the leg of the triangle formed by the displacement and the cone sides
            leg_len = sqrt(displacement_len_sq - somma_raggi * somma_raggi)
            sine = copysign(somma_raggi, det((rel_vel, displacement)))

            # Create a rotation matrix to align the displacement with the cone sides
            rot = array(((leg_len, sine), (-sine, leg_len)))

            # Rotate the displacement to align it with the cone sides
            rotated_displacement = rot.dot(displacement) / displacement_len_sq

            # Calculate the perpendicular vector to the rotated displacement
            n = perp(rotated_displacement)

            # Ensure that the normal vector points outward from the cone's boundaries
            if sine < 0:
                n = -n

            # Compute the avoidance velocity based on the projection of the relative velocity onto the rotated displacement
            u = (
                rotated_displacement * dot(rel_vel, rotated_displacement)
                - rel_vel
            )

    # Immediate collision, adjust velocities to act immediately
    else:
        adjusted_velocity = rel_vel - displacement / dt
        u = (
            normalized(adjusted_velocity) * somma_raggi / dt
        ) - adjusted_velocity
        n = normalized(adjusted_velocity)

    return u, n


def norm_sq(x):
    """
    Computes the squared norm of a vector.

    Parameters:
    x (array-like): The input vector.

    Returns:
    float: The squared norm of the input vector.
    """
    return dot(x, x)


def normalized(x):
    """
    Normalize a vector.

    Parameters:
    x (numpy.ndarray): The input vector to be normalized.

    Returns:
    numpy.ndarray: The normalized vector.

    Raises:
    AssertionError: If the input vector has a norm of 0.

    """
    l = norm_sq(x)
    assert l >= 0, (x, l)
    if l == 0 :
        return x
    return x / sqrt(l)


def dist_sq(a, b):
    """
    Calculates the squared Euclidean distance between two points.

    Parameters:
        a (numpy.ndarray): The first point.
        b (numpy.ndarray): The second point.

    Returns:
        float: The squared Euclidean distance between the two points.
    """
    return norm_sq(b - a)
