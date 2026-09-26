
from orca import Agent, avoidance_velocity, orca, normalized, perp
from numpy import array, rint, linspace, pi, cos, sin
import time

import itertools
import random

# SETUP 
num_agents = 3
r = 1 # radius
speed = 10

# Define the agents --> va cambiato in base ai nostri agenti
agents = []
for i in range(num_agents):
    theta = 2 * pi * i / num_agents
    x = r * array((cos(theta), sin(theta)))
    vel = normalized(-x) * speed
    pos = (random.uniform(-20, 20), random.uniform(-20, 20))
    agents.append(Agent(pos, (0., 0.), 1., speed, vel))

print("The agents are: ", agents)


# ORCA parameters
time_step = 1/20 # time step: how frequently the simulation updates the positions and velocities of the agents 
tau = 5 # how far into the future the algorithm considers potential collisions.


# Initialization
cycle = 0

while cycle < 2: # 10 l'ho messo solo per provare
    start_time = time.time()  # Record the start time of the loop
    

    # Calculate new velocities and update positions within each iteration
    new_vel = [None] * len(agents)
    for i, agent in enumerate(agents):
        candidates = agents[:i] + agents[i + 1:]
        new_vel[i], _= orca(agent, candidates, tau, time_step)

    # Update velocities and positions for all agents
    for i, agent in enumerate(agents):
        agent.velocity = new_vel[i]
        print("agent", i, "updated velocities", agent.velocity)
        agent.position += agent.velocity * time_step
        print("agent", i, "updated positions", agent.position)

    cycle += 1

    # Calculate elapsed time and sleep if necessary in order to maintain 
    # a consistent time step between iterations of the loop.
    elapsed_time = time.time() - start_time
    if elapsed_time < time_step:
        time.sleep(time_step - elapsed_time)
