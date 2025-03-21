import numpy as np


def rc_building_model(
    T_in,
    setpoint,
    t,
    external_temp=10.0,
    R_hvac=0.5,
    R_loss=2.0,
    C=10.0,
    dt=1.0,
    efficiency=0.9,
):
    """
    A simple RC building model simulation.

    Parameters:
      T_in : float
          Current indoor temperature.
      setpoint : float
          Desired setpoint temperature for the current time step.
      t : int
          Current time step (hour index, can be used for time-varying parameters).
      external_temp : float, optional
          Outside temperature (default is 10°C).
      R_hvac : float, optional
          Thermal resistance for HVAC heating.
      R_loss : float, optional
          Thermal resistance for heat loss to the environment.
      C : float, optional
          Thermal capacitance of the building.
      dt : float, optional
          Time step in hours.
      efficiency : float, optional
          HVAC efficiency factor.

    Returns:
      T_in_next : float
          Estimated indoor temperature at the next time step.
      energy_used : float
          Estimated energy used by the HVAC system during this time step.
    """
    # Calculate HVAC effect (attempt to reach the setpoint)
    hvac_effect = (setpoint - T_in) / R_hvac
    # Calculate loss effect (drift toward external temperature)
    loss_effect = (external_temp - T_in) / R_loss

    # Euler integration: total temperature change over dt
    dT = dt * (hvac_effect + loss_effect) / C
    T_in_next = T_in + dT

    # Estimate energy used: only when heating (setpoint higher than T_in)
    if setpoint > T_in:
        energy_used = (setpoint - T_in) * dt / efficiency
    else:
        energy_used = 0.0

    return T_in_next, energy_used


def simulate_schedule(schedule, building_model, price_series, comfort_temp=21.0):
    """
    Simulate the building response over 24 hours given a schedule of setpoints.

    Parameters:
      schedule : list of floats
          A 24-hour array with desired setpoints.
      building_model : function
          Function simulating indoor temperature evolution.
      price_series : list or array of floats
          Electricity price for each hour.
      comfort_temp : float, optional
          Target comfort temperature (default is 21°C).

    Returns:
      total_cost : float
          Combined cost from energy usage and comfort penalty.
    """
    total_cost = 0.0
    T_in = comfort_temp  # Start at comfort temperature
    comfort_penalty = 0.0

    for t in range(len(schedule)):
        setpoint = schedule[t]
        T_in_next, energy_used = building_model(T_in, setpoint, t)
        cost_t = energy_used * price_series[t]
        total_cost += cost_t

        # Penalize if the indoor temperature deviates more than 1°C from comfort
        deviation = abs(T_in - comfort_temp)
        if deviation > 1.0:
            comfort_penalty += (deviation - 1.0) ** 2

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
    Optimize a 24-hour HVAC setpoint schedule using simulated annealing.

    Parameters:
      building_model : function
          Function to simulate indoor temperature.
      price_series : array-like
          Electricity price for each hour.
      n_hours : int, optional
          Number of hours in the schedule.
      n_iterations : int, optional
          Total iterations for optimization.
      init_temp : float, optional
          Initial temperature for SA.
      alpha : float, optional
          Cooling rate.
      comfort_temp : float, optional
          Target comfort temperature.

    Returns:
      best_schedule : list of floats
          The optimized HVAC setpoint schedule.
      best_cost : float
          The associated total cost.
    """
    current_schedule = [comfort_temp] * n_hours
    current_cost = simulate_schedule(
        current_schedule, building_model, price_series, comfort_temp
    )
    best_schedule = current_schedule[:]
    best_cost = current_cost

    T = init_temp
    for i in range(n_iterations):
        new_schedule = current_schedule[:]
        idx = np.random.randint(n_hours)
        new_schedule[idx] += np.random.uniform(-1.0, 1.0)
        new_schedule[idx] = np.clip(new_schedule[idx], 18.0, 24.0)

        new_cost = simulate_schedule(
            new_schedule, building_model, price_series, comfort_temp
        )
        delta = new_cost - current_cost

        if delta < 0 or np.random.rand() < np.exp(-delta / T):
            current_schedule = new_schedule
            current_cost = new_cost
            if current_cost < best_cost:
                best_schedule = current_schedule[:]
                best_cost = current_cost

        T *= alpha

    return best_schedule, best_cost


def main():
    # For demo purposes, generate a simple synthetic electricity price series over 24 hours.
    np.random.seed(42)
    hours = np.arange(24)
    price_series = 0.3 + 0.2 * np.sin(2 * np.pi * hours / 24) + 0.1 * np.random.rand(24)
    price_series = np.maximum(price_series, 0.05)

    n_hours = 24
    n_iterations = 500  # Fewer iterations for a quick demo
    init_temp = 10.0
    alpha = 0.995
    comfort_temp = 21.0

    best_schedule, best_cost = simulated_annealing(
        building_model=rc_building_model,
        price_series=price_series,
        n_hours=n_hours,
        n_iterations=n_iterations,
        init_temp=init_temp,
        alpha=alpha,
        comfort_temp=comfort_temp,
    )

    print("Optimized 24-hour HVAC Setpoint Schedule (°C):")
    for hour, temp in enumerate(best_schedule):
        print(f"Hour {hour}: {temp:.2f}°C")
    print(f"\nTotal cost + comfort penalty = {best_cost:.4f}")


if __name__ == "__main__":
    main()
