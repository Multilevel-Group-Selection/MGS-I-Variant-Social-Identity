import random


# -----------
# PARAMETERS
# -----------

# Set size of social space.
ROWS, COLS = 22, 22

# Set initial conditions.
INITIAL_PROSOCIAL_FRACTION = .1
DENSITY = 0.7

# Set game parameters
PRESSURE = 1.06
SYNERGY = 2.4

# Set simulation length.
TICK_MAX = 200

# Model choices where this code and the 2023 JASSS article differ.
# False keeps this code's behavior; True follows the article.
TORUS = False            # True: neighborhoods wrap around the edges
INCLUSIVE_PRESSURE = False  # True: unsatisfied when score <= PRESSURE


# --------------------
# CLASSES & FUNCTIONS
# --------------------

class Agent():
    """Represents an agent in the simulation.
    
       agent ids start at 1
       agent locs are world coordinates
       agent policy is binary
       agent group_patience is real in [0, 1)
       agent policy_patience is real in [0, 1)
       agent group is a list of agents in agent's group
       agent score is the payoff from the agent's policy and group"""
    
    def __init__(self, agent_id, spot_loc, agent_policy, *,
                group_patience=0.0,
                policy_patience=0.0):
        self.id = agent_id
        self.loc = spot_loc 
        self.policy = agent_policy
        self.group_patience = group_patience
        self.policy_patience = policy_patience
        self.group = []
        self.score = 0.
        
    def __str__(self):
        return (f'{self.__class__.__name__}: '
                f'{self.id} is at '
                f'{self.loc} with policy value '
                f'{self.policy}, group patience '
                f'{self.group_patience}, policy patience '
                f'{self.policy_patience}, and current score '
                f'{self.score})')
    
    def __repr__(self):
        return (f'{self.__class__.__name__}('
                f'{self.id}, '
                f'{self.loc}, '
                f'{self.policy}, '
                f'{self.group_patience}, '
                f'{self.policy_patience}, '
                f'{self.score})')

    def update_score(self):
        """Updates agent's score based on its current group."""
        contribution = 0
        group_size = len(self.group)
        if group_size > 1:
            for groupmember in self.group:
                contribution += groupmember.policy
            self.score = (1 - self.policy) + SYNERGY * contribution / group_size
        else:
            self.score = 1
        
    def wants_to_change_group(self):
        """Returns True if agent decides to change groups."""
        if random.random() >= self.group_patience:
            return True
        else:
            return False
    
    def wants_to_change_policy(self):
        """Returns True if agent decides to change its policy."""
        if random.random() >= self.policy_patience:
            return True
        else:
            return False
    
    def change_policy(self):
        """Changes an agent's policy"""
        self.policy = (self.policy + 1) % 2
    

def setup(agents, world, population):
    """Creates agent population according to simulation parameters."""
    for agent_id in range(1, population + 1):
        spot = (random.randrange(ROWS), random.randrange(COLS))
        while world[spot]:
            spot = (random.randrange(ROWS), random.randrange(COLS))
        world[spot] = Agent(agent_id, spot, 0)
        agents.append(world[spot])
    
    initialprosocial = int(population * INITIAL_PROSOCIAL_FRACTION)
    for agent in agents[:initialprosocial]:
        agent.policy = 1


def neighbor_spots():
    """Returns a dict from each spot to a list of its Moore neighbors."""
    neighbors = {}
    for x in range(ROWS):
        for y in range(COLS):
            spots = set()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if TORUS:
                        nx, ny = nx % ROWS, ny % COLS
                    if 0 <= nx < ROWS and 0 <= ny < COLS:
                        spots.add((nx, ny))
            spots.discard((x, y))
            neighbors[(x, y)] = list(spots)
    return neighbors


def update_groups(agents, world, neighbors):
    """Updates each agent's group list by looking up its neighboring spots."""
    for agent in agents:
        agent.group = [agent]
        for spot in neighbors[agent.loc]:
            other = world[spot]
            if other is not None:
                agent.group.append(other)


def is_unsatisfied(agent):
    """Returns True if the agent cannot withstand the pressure."""
    if INCLUSIVE_PRESSURE:
        return agent.score <= PRESSURE
    return agent.score < PRESSURE


def relocate(agents_moving, world):
    """Moves each agent to a random spot that is open or being vacated."""
    # Vacate every moving agent's spot first, so that no later step can erase
    # an agent that has already arrived.
    available_spots = list(empty_spots(world))
    for agent in agents_moving:
        available_spots.append(agent.loc)
        world[agent.loc] = None

    for agent in agents_moving:
        # The agent stays put if its own spot is the only one left.
        index = random.randrange(len(available_spots))
        while available_spots[index] == agent.loc and len(available_spots) > 1:
            index = random.randrange(len(available_spots))
        agent.loc = available_spots.pop(index)
        world[agent.loc] = agent


def count_agents(value, agentset):
    """Counts agents in agentset with with value as their policy."""
    count = 0
    for agent in agentset:
        if value == agent.policy:
            count += 1
    return count


def empty_spots(world):
    """Generator of empty spots in world."""
    for spot, occupant in world.items():
        if occupant is None:
            yield spot


# ----------
# SIMULATION
# ----------                        

def simulate(seed=None):
    """Runs one simulation. Pass a seed to make the run repeatable."""
    random.seed(seed)

    # Prepare empty lists.
    time, prosocial_fraction = [], []
    world = {(x, y): None for x in range(ROWS) for y in range(COLS)}
    neighbors = neighbor_spots()
    agents = []

    # Calculate population size is the product of size of the social space and density.
    population = int(DENSITY * COLS * ROWS)
    if not 1 <= population <= ROWS * COLS:
        raise ValueError(f'DENSITY of {DENSITY} gives a population of {population} '
                         f'on {ROWS * COLS} spots')

    # Setup the world.
    setup(agents, world, population)

    # Set up time and book keeping
    tick = 0
    time.append(tick)
    prosocial_fraction.append(count_agents(1, agents) / population)

    while True:
        tick += 1
        
        # Update group membership for all agents.
        update_groups(agents, world, neighbors)
        
        # Calculate agent satisfaction for all agents.
        for agent in agents:
            agent.update_score()
    
        # Check agent satisfaction and allow all unsatisfied agents to choose actions.
        agents_moving = []
        agents_switching = []
        unsatisfied = 0
        for agent in agents:
            if is_unsatisfied(agent):
                unsatisfied += 1
                if agent.wants_to_change_group():
                    agents_moving.append(agent)
                if agent.wants_to_change_policy():
                    agents_switching.append(agent)
    
        # End the simulation if all agents are satisfied.               
        if unsatisfied == 0:
            break
            
        # Relocate all agents that are moving.
        relocate(agents_moving, world)

        # Update policies for all agents that are changing.
        for agent in agents_switching:
            agent.change_policy()
    
            
        # Perform end of tick book keeping.
        time.append(tick)
        prosocial_fraction.append(count_agents(1, agents) / population)
    
        # End the simulation if out of time. 
        if tick >= TICK_MAX:
            break
    return (time, prosocial_fraction)

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    (time, prosocial_fraction) = simulate()
    
    # PLOTTING
    plt.plot(time, prosocial_fraction)
    plt.ylim(ymin=0., ymax=1.)
    plt.title('Contributors')
    plt.xlabel('ticks')
    plt.ylabel('fraction of population')
    plt.show()
