import numpy as np


def binary_rc_building_model(
    T_in,
    is_on,  # Binary control input (0 = off, 1 = on)
    t,
    target_temp=21.0,  # Target temperature when on
    external_temp=10.0,
    R_hvac=0.5,
    R_loss=2.0,
    C=10.0,
    dt=1.0,
    efficiency=0.9,
    power_rating=1.0,  # Power rating of the electronic component
):
    """
    A simple RC building model with binary on/off control.

    Parameters:
      T_in : float
          Current indoor temperature.
      is_on : int
          Binary control signal (0 = off, 1 = on).
      t : int
          Current time step (hour index).
      target_temp : float, optional
          Target temperature when the component is on.
      external_temp : float, optional
          Outside temperature (default is 10°C).
      R_hvac : float, optional
          Thermal resistance for heating.
      R_loss : float, optional
          Thermal resistance for heat loss to the environment.
      C : float, optional
          Thermal capacitance of the building.
      dt : float, optional
          Time step in hours.
      efficiency : float, optional
          Energy conversion efficiency.
      power_rating : float, optional
          Power rating of the electronic component when on.

    Returns:
      T_in_next : float
          Estimated indoor temperature at the next time step.
      energy_used : float
          Energy used during this time step.
    """
    # Calculate loss effect (always present)
    loss_effect = (external_temp - T_in) / R_loss
    
    # Calculate heating effect only when on
    if is_on:
        hvac_effect = (target_temp - T_in) / R_hvac
    else:
        hvac_effect = 0.0
    
    # Euler integration for temperature change
    dT = dt * (hvac_effect + loss_effect) / C
    T_in_next = T_in + dT
    
    # Energy used is based on the binary control
    energy_used = power_rating * is_on * dt / efficiency
    
    return T_in_next, energy_used


def simulate_binary_schedule(schedule, building_model, price_series, comfort_temp=21.0):
    """
    Simulate the building response over 24 hours given a binary control schedule.

    Parameters:
      schedule : list of ints
          A 24-hour array with binary control values (0 = off, 1 = on).
      building_model : function
          Function simulating indoor temperature evolution with binary control.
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
        is_on = schedule[t]
        T_in_next, energy_used = building_model(
            T_in, is_on, t, target_temp=comfort_temp
        )
        cost_t = energy_used * price_series[t]
        total_cost += cost_t

        # Penalize if the indoor temperature deviates more than 1°C from comfort
        deviation = abs(T_in - comfort_temp)
        if deviation > 1.0:
            comfort_penalty += (deviation - 1.0) ** 2

        T_in = T_in_next

    #return total_cost + comfort_penalty

    # compare the calcalted cost 


def binary_simulated_annealing(
    building_model,
    price_series,
    n_hours=24,
    n_iterations=1000,
    init_temp=10.0,
    alpha=0.995,
    comfort_temp=21.0,
):
    """
    Optimize a 24-hour binary control schedule using simulated annealing.

    Parameters:
      building_model : function
          Function to simulate indoor temperature with binary control.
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
      best_schedule : list of ints
          The optimized binary control schedule (0 = off, 1 = on).
      best_cost : float
          The associated total cost.
    """
    # Initialize with all systems on
    current_schedule = [1] * n_hours
    current_cost = simulate_binary_schedule(
        current_schedule, building_model, price_series, comfort_temp
    )
    best_schedule = current_schedule[:]
    best_cost = current_cost

    T = init_temp
    for i in range(n_iterations):
        # Create a neighbor by flipping one bit
        new_schedule = current_schedule[:]
        idx = np.random.randint(n_hours)
        new_schedule[idx] = 1 - new_schedule[idx]  # Flip 0 to 1 or 1 to 0
        
        # Evaluate new schedule
        new_cost = simulate_binary_schedule(
            new_schedule, building_model, price_series, comfort_temp
        )
        
        # Accept or reject
        delta = new_cost - current_cost
        if delta < 0 or np.random.rand() < np.exp(-delta / T):
            current_schedule = new_schedule
            current_cost = new_cost
            if current_cost < best_cost:
                best_schedule = current_schedule[:]
                best_cost = current_cost
        
        # Cool down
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
    target_temp = 21.0

    # Run binary simulated annealing
    best_schedule, best_cost = binary_simulated_annealing(
        building_model=binary_rc_building_model,
        price_series=price_series,
        n_hours=n_hours,
        n_iterations=n_iterations,
        init_temp=init_temp,
        alpha=alpha,
        comfort_temp=target_temp,
    )

    print("Optimized 24-hour Binary Control Schedule:")
    for hour, state in enumerate(best_schedule):
        status = "ON" if state == 1 else "OFF"
        print(f"Hour {hour}: {status}")
    print(f"\nTotal cost + comfort penalty = {best_cost:.4f}")
    
    # Optionally: Simulate temperature profile with this schedule
    T_in = target_temp
    temps = [T_in]
    for t in range(n_hours):
        T_in, _ = binary_rc_building_model(T_in, best_schedule[t], t, target_temp=target_temp)
        temps.append(T_in)
    
    print("\nResulting Temperature Profile:")
    for hour, temp in enumerate(temps[:-1]):
        print(f"Hour {hour}: {temp:.2f}°C")


if __name__ == "__main__":
    main()