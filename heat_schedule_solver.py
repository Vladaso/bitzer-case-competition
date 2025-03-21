import pulp
import numpy as np

def solve_heatpump_schedule(
    n_hours=24,
    T_init=20.0,
    T_out=None,
    price=None,
    T_min=19.0,
    T_max=23.0,
    alpha=0.5,      # building gain factor
    beta=0.1,       # building loss factor
    P_max=3.0,      # kW if heat pump is on
):
    """
    Solve a simplified 24-hour MILP scheduling problem for a heat pump.

    n_hours: number of hours in scheduling horizon
    T_init: initial indoor temperature
    T_out: array of length n_hours with outdoor temperature
    price: array of length n_hours with cost of electricity
    T_min, T_max: comfort bounds
    alpha, beta: simplified building model parameters
    P_max: power draw (kW) when heat pump is ON (for binary model)
    """

    # If user doesn't supply T_out or price, just use some dummy arrays
    if T_out is None:
        T_out = np.ones(n_hours)*5.0  # 5C outside
    if price is None:
        price = np.ones(n_hours)*0.2  # 0.2 $/kWh

    # Create a PuLP problem
    prob = pulp.LpProblem("HeatPumpScheduling", pulp.LpMinimize)

    # Variables:
    #   U[t] in {0,1} is the heat pump ON/OFF
    #   T_in[t] is indoor temperature
    U = pulp.LpVariable.dicts("U", range(n_hours), lowBound=0, upBound=1, cat=pulp.LpBinary)
    T_in = pulp.LpVariable.dicts("T_in", range(n_hours), lowBound=T_min, upBound=T_max, cat=pulp.LpContinuous)

    # Objective: sum of Price[t] * (U[t] * P_max)
    #  (could also incorporate a comfort penalty if T_in is near the boundaries)
    prob += pulp.lpSum([ price[t]*(U[t]*P_max) for t in range(n_hours) ])

    # Constraints
    #  1) Temperature evolution
    #  T_in[t+1] = T_in[t] + alpha*U[t] - beta*(T_in[t] - T_out[t])
    #  We'll rearrange for linear form:
    #  T_in[t+1] - T_in[t] + beta*T_in[t] = alpha*U[t] + beta*T_out[t]
    #  => T_in[t+1] = (1 - beta)*T_in[t] + alpha*U[t] + beta*T_out[t]
    for t in range(n_hours):
        if t == 0:
            # T_in[0] = T_init
            prob += (T_in[0] == T_init), f"InitialTemp"
        else:
            # T_in[t] = (1-beta)*T_in[t-1] + alpha*U[t-1] + beta*T_out[t-1]
            prob += (T_in[t] == (1-beta)*T_in[t-1] + alpha*U[t-1] + beta*T_out[t-1]), f"ThermalDynamics_{t}"

    #  2) Comfort bounds are already in the definition of T_in variable: [T_min, T_max]
    #     If you wanted a penalty for going outside comfort, you'd do a different approach.

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    # Extract solution
    status = pulp.LpStatus[prob.status]
    obj_val = pulp.value(prob.objective)

    schedule = [pulp.value(U[t]) for t in range(n_hours)]
    indoor_temp = [pulp.value(T_in[t]) for t in range(n_hours)]

    return {
        "status": status,
        "objective_value": obj_val,
        "schedule": schedule,
        "indoor_temp": indoor_temp
    }

if __name__ == "__main__":
    # Example usage
    # Suppose we have 24 hours, random outside temp from 0..10C, random price from 0.1..0.4
    n_hours = 24
    T_out_example = np.random.uniform(low=0, high=10, size=n_hours)
    price_example = np.random.uniform(low=0.1, high=0.4, size=n_hours)

    result = solve_heatpump_schedule(
        n_hours=n_hours,
        T_init=20.0,
        T_out=T_out_example,
        price=price_example,
        T_min=19.0,
        T_max=23.0,
        alpha=0.3,
        beta=0.05,
        P_max=3.0
    )

    print("Solve Status:", result["status"])
    print("Objective Value (Cost):", result["objective_value"])
    print("Heat Pump ON/OFF schedule:", result["schedule"])
    print("Indoor Temperature evolution:", result["indoor_temp"])
