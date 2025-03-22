import numpy as np


def building_model(T_in, setpoint, t, external_temp=10.0, infiltration=0.05):
    """
    A naive building model that tries to move indoor temperature T_in toward 'setpoint'.
    We also consider an external temperature and infiltration factor that cools or warms the building.

    Returns:
      T_in_next: the new indoor temperature
      energy_used: an estimate of HVAC energy needed at this time step
    """
    # We do a simple linear approach:
    # 1) The infiltration factor drives T_in partially toward external_temp
    # 2) The HVAC tries to push T_in toward 'setpoint'

    # Time-step is 1 hour (assuming schedule is hourly).
    # infiltration step: T_in moves 5% (infiltration=0.05) toward external_temp
    T_in_after_infiltration = T_in + infiltration * (external_temp - T_in)

    # The HVAC tries to move T_in_after_infiltration closer to setpoint
    # We'll define a simple proportion, e.g., 20% of the difference
    hvac_factor = 0.2
    T_in_next = T_in_after_infiltration + hvac_factor * (
        setpoint - T_in_after_infiltration
    )

    # Estimate energy usage: let's say it's proportional to how big the difference is
    # from infiltration result to setpoint
    energy_used = abs(setpoint - T_in_after_infiltration) * 0.1

    return T_in_next, energy_used


def simulate_schedule(schedule, building_model, price_series, comfort_temp=21.0):
    """
    Evaluate cost + comfort penalty for a given 24-hour schedule of setpoints.

    schedule: array of setpoints, e.g. 24 hours, each with a desired temperature
    building_model: function or class that simulates T_indoor
    price_series: cost of electricity at each hour
    comfort_temp: desired comfort temperature
    """
    total_cost = 0.0
    T_in = 21.0  # initial indoor temperature
    comfort_penalty = 0.0

    for t in range(len(schedule)):
        setpoint = schedule[t]
        # building_model returns next T_in given current T_in, setpoint, etc.
        T_in_next, energy_used = building_model(T_in, setpoint, t)

        # cost from electricity usage
        cost_t = energy_used * price_series[t]
        total_cost += cost_t

        # comfort penalty if T_in is too far from comfort_temp
        dev = abs(T_in - comfort_temp)
        if dev > 1.0:
            # e.g., penalty grows quadratically once you're >1°C off
            comfort_penalty += (dev - 1.0) ** 2

        T_in = T_in_next

    return total_cost + comfort_penalty


def simulated_annealing(
    building_model,
    price_series,
    n_hours=24,
    n_iterations=1000,
    init_temp=10.0,
    alpha=0.995,
    comfort_temp=21.0,
):
    """
    Perform simulated annealing to find an optimal setpoint schedule that minimizes cost + discomfort.

    building_model: function that simulates indoor temperature and returns (T_in_next, energy_used)
    price_series: array of length n_hours with electricity price at each hour
    n_hours: number of hours in the schedule (24 by default)
    n_iterations: number of annealing iterations
    init_temp: initial "temperature" for SA
    alpha: cooling rate
    comfort_temp: occupant's preferred temperature

    Returns:
      best_schedule: the best setpoint schedule found
      best_cost: the cost associated with that schedule
    """
    # 1. Initialize a random or baseline schedule
    current_schedule = [comfort_temp] * n_hours  # e.g. constant 21C
    current_cost = simulate_schedule(
        current_schedule, building_model, price_series, comfort_temp
    )

    best_schedule = current_schedule[:]
    best_cost = current_cost

    T = init_temp

    for i in range(n_iterations):
        # 2. Propose a neighbor
        new_schedule = current_schedule[:]
        idx = np.random.randint(n_hours)
        # small random shift in setpoint
        new_schedule[idx] += np.random.uniform(-1.0, 1.0)
        # clamp between 18C and 24C
        new_schedule[idx] = np.clip(new_schedule[idx], 18.0, 24.0)

        # 3. Evaluate new cost
        new_cost = simulate_schedule(
            new_schedule, building_model, price_series, comfort_temp
        )

        # 4. Accept or reject
        delta = new_cost - current_cost
        if delta < 0 or np.random.rand() < np.exp(-delta / T):
            current_schedule = new_schedule
            current_cost = new_cost
            if current_cost < best_cost:
                best_schedule = current_schedule[:]
                best_cost = current_cost

        # 5. Decrease temperature
        T *= alpha

    return best_schedule, best_cost


def main():
    """
    Demonstration of a simulated annealing approach to HVAC setpoint optimization.
    """
    # Let's define a 24-hour price series, e.g. some random or sample data
    # We might say from 0..23 hours, we have variable electricity price
    np.random.seed(42)
    price_series = [
        0.3 + 0.2 * np.sin((i / 24) * 2 * np.pi) + 0.1 * np.random.rand()
        for i in range(24)
    ]
    price_series = np.maximum(price_series, 0.05)  # ensure price is never negative

    # We'll do 24 hours, 1000 iterations
    n_hours = 24
    n_iterations = 500  # reduce for faster demonstration
    init_temp = 10.0
    alpha = 0.995
    comfort_temp = 21.0

    # Run simulated annealing
    best_schedule, best_cost = simulated_annealing(
        building_model=building_model,
        price_series=price_series,
        n_hours=n_hours,
        n_iterations=n_iterations,
        init_temp=init_temp,
        alpha=alpha,
        comfort_temp=comfort_temp,
    )

    print("Best schedule found (°C) over 24 hours:")
    for h, temp in enumerate(best_schedule):
        print(f"Hour {h}: {temp:.2f}°C")

    print(f"\nTotal cost + comfort penalty = {best_cost:.4f}")


if __name__ == "__main__":
    main()
