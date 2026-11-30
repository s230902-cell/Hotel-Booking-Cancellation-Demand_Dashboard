import pandas as pd
from scipy.stats import chi2_contingency

# Load cleaned hotel booking dataset
df_cleaned = pd.read_csv("data/hotel_bookings_cleaned.csv")

# TASK 2: CHI-SQUARE STATISTICAL ANALYSIS
# HOTEL BOOKING CANCELLATION & DEMAND DASHBOARD
# ============================================================

import pandas as pd
from scipy.stats import chi2_contingency

print("\n========== CHI-SQUARE TEST ANALYSIS ==========")

# Significance level
alpha = 0.05

# Categorical variables to test
categorical_columns = [
    'hotel',
    'market_segment',
    'deposit_type',
    'customer_type',
    'distribution_channel',
    'is_repeated_guest'
]

results = []

for column in categorical_columns:

    print(f"\n===== CHI-SQUARE TEST: {column.upper()} =====")

    # Create contingency table
    contingency_table = pd.crosstab(
        df_cleaned[column],
        df_cleaned['is_canceled']
    )

    # Perform Chi-Square test
    chi2, p_value, dof, expected = chi2_contingency(
        contingency_table
    )

    # Display results
    print("Chi-Square Statistic:", round(chi2, 4))
    print("Degrees of Freedom:", dof)
    print("P-Value:", p_value)

    # Hypothesis decision
    if p_value < alpha:
        decision = "Significant Association"
        print("Result: Reject the Null Hypothesis")
    else:
        decision = "No Significant Association"
        print("Result: Fail to Reject the Null Hypothesis")

    results.append({
        'Variable': column,
        'Chi_Square': chi2,
        'Degrees_of_Freedom': dof,
        'P_Value': p_value,
        'Decision': decision
    })

# Combined results
results_df = pd.DataFrame(results)

print("\n========== COMBINED CHI-SQUARE RESULTS ==========")
print(results_df.round(4).to_string(index=False))

# Save results
# Save Chi-Square results
results_df.to_csv(
    "data/chi_square_results.csv",
    index=False
)

print("\nResults saved to data/chi_square_results.csv")
print("\n========== CHI-SQUARE ANALYSIS COMPLETED ==========")