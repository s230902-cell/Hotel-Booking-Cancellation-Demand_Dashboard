import os
import pandas as pd
import plotly.express as px

# Load cleaned hotel booking dataset
df_cleaned = pd.read_csv("data/hotel_bookings_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset Shape:", df_cleaned.shape)

# Create folder to save graphs
os.makedirs("visualizations", exist_ok=True)

print("\n========== PLOTLY DATA VISUALIZATION ==========")

# TASK 1: COMPLETE PLOTLY DATA VISUALIZATION
# HOTEL BOOKING CANCELLATION & DEMAND DASHBOARD
# ============================================================

import os
import plotly.express as px

print("\n========== PLOTLY DATA VISUALIZATION ==========")

# Create folder to save graphs
os.makedirs("visualizations", exist_ok=True)

# 1. OVERALL BOOKING CANCELLATION DISTRIBUTION

cancel_data = df_cleaned['is_canceled'].value_counts().reset_index()
cancel_data.columns = ['Booking Status', 'Bookings']
cancel_data['Booking Status'] = cancel_data['Booking Status'].map({
    0: 'Not Canceled',
    1: 'Canceled'
})

fig1 = px.pie(
    cancel_data,
    names='Booking Status',
    values='Bookings',
    title='Overall Booking Cancellation Distribution',
    hole=0.4
)
fig1.update_traces(textinfo='label+percent+value')
fig1.write_html("visualizations/01_cancellation_distribution.html")


# 2. HOTEL-WISE CANCELLATION RATE

hotel_data = df_cleaned.groupby('hotel', as_index=False).agg(
    cancellation_rate=('is_canceled', 'mean')
)
hotel_data['cancellation_rate'] *= 100

fig2 = px.bar(
    hotel_data,
    x='hotel',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Hotel-wise Cancellation Rate',
    labels={
        'hotel': 'Hotel Type',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig2.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig2.write_html("visualizations/02_hotel_cancellation.html")


# 3. MONTH-WISE CANCELLATION RATE

month_order = [
    'January', 'February', 'March', 'April',
    'May', 'June', 'July', 'August',
    'September', 'October', 'November', 'December'
]

month_data = df_cleaned.groupby(
    'arrival_date_month', as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

month_data['cancellation_rate'] *= 100
month_data['arrival_date_month'] = pd.Categorical(
    month_data['arrival_date_month'],
    categories=month_order,
    ordered=True
)
month_data = month_data.sort_values('arrival_date_month')

fig3 = px.line(
    month_data,
    x='arrival_date_month',
    y='cancellation_rate',
    markers=True,
    title='Monthly Booking Cancellation Trend',
    labels={
        'arrival_date_month': 'Arrival Month',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig3.update_traces(text=month_data['cancellation_rate'].round(2),
                   mode='lines+markers+text',
                   textposition='top center')
fig3.write_html("visualizations/03_monthly_cancellation.html")


# 4. LEAD TIME CANCELLATION ANALYSIS

lead_bins = [-1, 7, 30, 90, 180, 365, float('inf')]
lead_labels = [
    '0-7 days', '8-30 days', '31-90 days',
    '91-180 days', '181-365 days', 'Above 365 days'
]

lead_data = df_cleaned.copy()
lead_data['lead_group'] = pd.cut(
    lead_data['lead_time'],
    bins=lead_bins,
    labels=lead_labels
)

lead_analysis = lead_data.groupby(
    'lead_group', observed=False, as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

lead_analysis['cancellation_rate'] *= 100

fig4 = px.bar(
    lead_analysis,
    x='lead_group',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Lead Time vs Cancellation Rate',
    labels={
        'lead_group': 'Booking Lead Time',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig4.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig4.write_html("visualizations/04_lead_time_analysis.html")


# 5. MARKET SEGMENT CANCELLATION RATE

market_data = df_cleaned.groupby(
    'market_segment', as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

market_data['cancellation_rate'] *= 100

fig5 = px.bar(
    market_data,
    x='market_segment',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Market Segment-wise Cancellation Rate',
    labels={
        'market_segment': 'Market Segment',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig5.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig5.update_layout(xaxis_tickangle=-30)
fig5.write_html("visualizations/05_market_segment.html")


# 6. DEPOSIT TYPE CANCELLATION RATE

deposit_data = df_cleaned.groupby(
    'deposit_type', as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

deposit_data['cancellation_rate'] *= 100

fig6 = px.bar(
    deposit_data,
    x='deposit_type',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Deposit Type vs Cancellation Rate',
    labels={
        'deposit_type': 'Deposit Type',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig6.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig6.write_html("visualizations/06_deposit_analysis.html")


# 7. ADR DISTRIBUTION

fig7 = px.histogram(
    df_cleaned,
    x='adr',
    nbins=60,
    title='Average Daily Rate (ADR) Distribution',
    labels={'adr': 'Average Daily Rate'}
)
fig7.write_html("visualizations/07_adr_distribution.html")


# 8. SPECIAL REQUESTS VS CANCELLATION RATE

special_data = df_cleaned.groupby(
    'total_of_special_requests', as_index=False
).agg(cancellation_rate=('is_canceled', 'mean'))

special_data['cancellation_rate'] *= 100

fig8 = px.bar(
    special_data,
    x='total_of_special_requests',
    y='cancellation_rate',
    text='cancellation_rate',
    title='Special Requests vs Cancellation Rate',
    labels={
        'total_of_special_requests': 'Number of Special Requests',
        'cancellation_rate': 'Cancellation Rate (%)'
    }
)
fig8.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
fig8.write_html("visualizations/08_special_requests.html")


print("\n========== VISUALIZATION SUMMARY ==========")
print("1. Overall Cancellation Distribution")
print("2. Hotel-wise Cancellation Rate")
print("3. Monthly Cancellation Trend")
print("4. Lead Time Analysis")
print("5. Market Segment Analysis")
print("6. Deposit Type Analysis")
print("7. ADR Distribution")
print("8. Special Requests Analysis")

print("\nAll 8 visualizations saved successfully!")
print("Folder: visualizations")
print("Open the HTML files in your browser to view the graphs.")

print("\n========== VISUALIZATION COMPLETED ==========")