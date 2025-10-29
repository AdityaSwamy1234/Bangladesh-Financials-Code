import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import os

#inputs

# per-unit
price_per_unit = 64200.0         
cost_per_unit = 45000.0           
shipping_per_unit = 4000.0        

# fixed costs & capital
opex_annual = 4500.0              
capex_initial = 45000.0           
tax_rate = 0.20                   

# market & adoption
pilot_units = 10                  
addressable_units = 5000          
years = 10
adoption_curve = "logistic"      
target_market_share_percent = 100
target_market_share = target_market_share_percent / 100.0


logistic_midpoint_year = 5.0
logistic_steepness = 1.0


discount_rate = 0.05  # for NPV


initial_working_cash = capex_initial + pilot_units * (cost_per_unit + shipping_per_unit) + opex_annual #can change

# -----------------------------
# INJECTIONS CONFIG (edit here)
# -----------------------------
# Each injection is a dictionary:
#   {"year": int, "amount": float, "type": "cash" or "loan", ...loan fields...}
# injection happens at end of speicifced year
# for loans include interest_rate and term_years.
#
#
#
injections = [
    # sample default injections (edit/remove as needed)
    {"year": 3, "amount": 0_000.0, "type": "cash"},
    {"year": 5, "amount": 00_000.0, "type": "loan", "interest_rate": 0.08, "term_years": 5},
]


def annuity_payment(principal, annual_rate, n_years):
    """Return annual annuity payment (principal+interest) for amortizing loan."""
    if n_years <= 0:
        return 0.0
    r = annual_rate
    if r == 0:
        return principal / n_years
    return principal * (r / (1 - (1 + r) ** (-n_years)))


years_array = np.arange(0, years + 1)

if adoption_curve == "linear":
    cumulative_fraction = np.linspace(0.0, target_market_share, years + 1)
elif adoption_curve == "logistic":
    t = years_array
    k = logistic_steepness
    t0 = logistic_midpoint_year
    raw = 1.0 / (1.0 + np.exp(-k * (t - t0)))
    raw_min, raw_max = raw.min(), raw.max()
    normalized = (raw - raw_min) / (raw_max - raw_min)
    cumulative_fraction = normalized * target_market_share
else:
    raise ValueError("adoption_curve must be 'linear' or 'logistic'")

cumulative_units_float = cumulative_fraction * addressable_units


if int(round(cumulative_units_float[1])) < pilot_units:
    delta = pilot_units - int(round(cumulative_units_float[1]))
    cumulative_units_float[1:] = np.minimum(cumulative_units_float[1:] + delta, addressable_units)

cumulative_units = np.round(cumulative_units_float).astype(int)
cumulative_units[0] = 0
demand_yearly = np.diff(cumulative_units, prepend=0)


injection_by_year = {inj["year"]: inj for inj in injections}
active_loans = []   # list of loan dicts with keys: id, remaining_principal, rate, payment, years_remaining
loan_id_seq = 0


cash_balance = initial_working_cash - capex_initial
discount_factors = 1.0 / ((1.0 + discount_rate) ** years_array)

rows = []

for i, yr in enumerate(years_array):
    injected_this_year = 0.0
    # handle year 0 separately (capex)
    if yr == 0:
        # if injection scheduled at end of year 0, treat it here
        if 0 in injection_by_year:
            inj = injection_by_year[0]
            amt = inj["amount"]
            if inj["type"] == "cash":
                cash_balance += amt
                injected_this_year = amt
            elif inj["type"] == "loan":
                # loan drawn at end of year0; repayments start at year1
                loan_info = {
                    "id": loan_id_seq,
                    "remaining_principal": amt,
                    "rate": inj["interest_rate"],
                    "years_remaining": inj["term_years"],
                    "payment": annuity_payment(amt, inj["interest_rate"], inj["term_years"])
                }
                loan_id_seq += 1
                active_loans.append(loan_info)
                cash_balance += amt
                injected_this_year = amt

        net_cashflow = -capex_initial + injected_this_year
        rows.append({
            "Year": yr,
            "InjectedThisYear_GBP": injected_this_year,
            "DemandUnits": 0,
            "UnitsProduced": 0,
            "CumulativeUnits_Target": cumulative_units[i],
            "Revenue_GBP": 0.0,
            "VariableCost_PaidUpfront_GBP": 0.0,
            "Opex_GBP": 0.0,
            "InterestExpense_GBP": 0.0,
            "DebtPayment_GBP": 0.0,
            "EBITDA_GBP": 0.0,
            "Tax_GBP": 0.0,
            "NetProfit_GBP": 0.0,
            "EndCashBalance_GBP": cash_balance,
            "NetCashflowThisYear_GBP": net_cashflow,
            "DiscountedCashflow_GBP": net_cashflow * discount_factors[i],
        })
        continue

    
    # Start of year: produce up to what cash allows (cash_balance available)
    
    demand = int(demand_yearly[i])
    unit_upfront_cost = cost_per_unit + shipping_per_unit
    affordable_units = int(np.floor(max(0.0, cash_balance) / unit_upfront_cost))
    units_produced = min(demand, affordable_units)

    # pay production upfront
    var_costs_production = units_produced * unit_upfront_cost
    cash_balance -= var_costs_production

    
    # End of year: revenue, opex, interest, tax, debt principal repayments
    
    revenue = units_produced * price_per_unit
    gross_profit = revenue - var_costs_production
    ebitda = gross_profit - opex_annual

    # interest & debt repayment calculation for active loans
    total_interest = 0.0
    total_principal_repayment = 0.0
    total_debt_payment = 0.0
    for loan in active_loans:
        r = loan["rate"]
        pay = loan["payment"]
        interest = loan["remaining_principal"] * r
        # principal portion of scheduled payment
        principal_paid = 0.0
        if loan["years_remaining"] > 0:
            principal_paid = max(0.0, min(loan["remaining_principal"], pay - interest))
        total_interest += interest
        total_principal_repayment += principal_paid
        total_debt_payment += (interest + principal_paid)

    # taxable income reduced by interest expense
    taxable = ebitda - total_interest
    tax = max(0.0, taxable * tax_rate)
    net_profit = ebitda - total_interest - tax

    # update cash: collect revenue, pay opex, tax, debt payments
    cash_inflow = revenue
    cash_outflow_end = opex_annual + tax + total_debt_payment
    cash_balance += (cash_inflow - cash_outflow_end)

    # apply principal reductions
    for loan in active_loans:
        if loan["years_remaining"] > 0:
            r = loan["rate"]
            pay = loan["payment"]
            interest = loan["remaining_principal"] * r
            principal_paid = max(0.0, min(loan["remaining_principal"], pay - interest))
            loan["remaining_principal"] -= principal_paid
            loan["years_remaining"] = max(0, loan["years_remaining"] - 1)
    # remove paid-off loans
    active_loans = [ln for ln in active_loans if ln["remaining_principal"] > 1e-6 and ln["years_remaining"] > 0]

   
    # Injections scheduled at the end of this year (become available next year)
    
    if yr in injection_by_year:
        inj = injection_by_year[yr]
        amt = inj["amount"]
        if inj["type"] == "cash":
            # cash injection increases cash_balance immediately (available next year)
            cash_balance += amt
            injected_this_year = amt
        elif inj["type"] == "loan":
            # draw loan: principal added to active loans and to cash
            loan_info = {
                "id": loan_id_seq,
                "remaining_principal": amt,
                "rate": inj["interest_rate"],
                "years_remaining": inj["term_years"],
                "payment": annuity_payment(amt, inj["interest_rate"], inj["term_years"])
            }
            loan_id_seq += 1
            active_loans.append(loan_info)
            cash_balance += amt
            injected_this_year = amt

    # net cashflow in this year = -production_upfront + (revenue - opex - tax - debt payments) + injections
    net_cashflow = -var_costs_production + (revenue - (opex_annual + tax + total_debt_payment)) + injected_this_year

    rows.append({
        "Year": yr,
        "InjectedThisYear_GBP": injected_this_year,
        "DemandUnits": demand,
        "UnitsProduced": units_produced,
        "CumulativeUnits_Target": cumulative_units[i],
        "Revenue_GBP": revenue,
        "VariableCost_PaidUpfront_GBP": var_costs_production,
        "Opex_GBP": opex_annual,
        "InterestExpense_GBP": total_interest,
        "DebtPayment_GBP": total_debt_payment,
        "EBITDA_GBP": ebitda,
        "Tax_GBP": tax,
        "NetProfit_GBP": net_profit,
        "EndCashBalance_GBP": cash_balance,
        "NetCashflowThisYear_GBP": net_cashflow,
        "DiscountedCashflow_GBP": net_cashflow * discount_factors[i],
    })


# Results and outputs

df = pd.DataFrame(rows)

total_units_produced = int(df["UnitsProduced"].sum())
total_revenue = float(df["Revenue_GBP"].sum())
npv = float(df["DiscountedCashflow_GBP"].sum())

# payback vs baseline cash after capex (first year where EndCash >= baseline)
baseline = initial_working_cash - capex_initial
payback_year = None
for idx, val in enumerate(df["EndCashBalance_GBP"]):
    if val >= baseline and payback_year is None and idx > 0:
        payback_year = int(df.loc[idx, "Year"])

summary = {
    "Horizon_years": years,
    "Addressable_units": int(addressable_units),
    "Total_units_produced": total_units_produced,
    "Total_revenue_GBP": total_revenue,
    "NPV_GBP": npv,
    "PaybackYear_vs_baseline": payback_year if payback_year is not None else "No payback",
    "Initial_Working_Cash_assumed": initial_working_cash,
    "Injections": injections
}

# print results
print("\n=== Multiple-Injection Cash-Constrained Model ===")
print(df)
print("\n=== Summary ===")
for k, v in summary.items():
    print(f"{k}: {v}")

# Save CSV(s)
out_dir = "."  # change if you want a different folder
csv_path = os.path.join(out_dir, "awh_bgd_model_multi_injections_complete.csv")
df.to_csv(csv_path, index=False)
print(f"\nSaved CSV: {csv_path}")

# -----------------------------
# Plots
# -----------------------------
plt.figure(figsize=(9,4))
plt.plot(df["Year"], df["UnitsProduced"], marker='o')
plt.title("Units Produced per Year (with injections)")
plt.xlabel("Year")
plt.ylabel("Units Produced")
plt.grid(True)
plt.show()

plt.figure(figsize=(9,4))
plt.plot(df["Year"], df["EndCashBalance_GBP"], marker='o')
plt.axhline(0, linestyle='--', linewidth=0.8)
plt.title("End-of-Year Cash Balance (GBP)")
plt.xlabel("Year")
plt.ylabel("Cash Balance")
plt.grid(True)
plt.show()

plt.figure(figsize=(9,4))
plt.plot(df["Year"], df["Revenue_GBP"], marker='o', label="Revenue")
plt.plot(df["Year"], df["VariableCost_PaidUpfront_GBP"], marker='o', label="Variable Cost Paid Upfront")
plt.plot(df["Year"], df["DebtPayment_GBP"], marker='o', label="Debt Payment")
plt.legend()
plt.title("Revenue / Upfront Costs / Debt Payments")
plt.xlabel("Year")
plt.ylabel("GBP")
plt.grid(True)
plt.show()
