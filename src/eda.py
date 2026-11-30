import pandas as pd
import numpy as np

# Load cleaned hotel booking dataset
df_cleaned = pd.read_csv("data/hotel_bookings_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset Shape:", df_cleaned.shape)

#EDA statiscical summary
print("\nNumerical statistical summary")
print(df_cleaned.describe().to_string())

print("\nCategorial statistical summary")
print(df_cleaned.describe(include='str').to_string())

#cancellation analysis
print("\ncancellation analysis")
cancellation_counts=df_cleaned['is_canceled'].value_counts()

print("\nCancellation Counts:")
print(cancellation_counts)

print("\nCancellation Percentages:")
print(df_cleaned['is_canceled'].value_counts(normalize=True)*100)

#cancellation by hotel type
print("\nCancellations by hotel")
hotel_cancellation=df_cleaned.groupby('hotel')['is_canceled'].value_counts()
print(hotel_cancellation)

hotel_cancellation_rate=(df_cleaned.groupby('hotel')['is_canceled'].mean()*100)
print("\nHotel cancellation rate")
print(hotel_cancellation_rate.round(2))

#monthly cancellation analysis
monthly_cancellations=(df_cleaned.groupby('arrival_date_month')['is_canceled'].mean()*100)
print("\nMonth wise cancellation rates")
print(monthly_cancellations.round(2))

#lead time analysis
print("\nlead time analysis started ")
print(df_cleaned['lead_time'].head())
print("lead time analysis ended")
print("lead time analysis")
bins=[-1,7,30,90,180,365,float('inf')]
labels = ['0-7 days',
'8-30 days',
'31-90 days',
'91-180 days',
'181-365 days',
'above 365 days']
df_cleaned['lead_time_group']=pd.cut(
    df_cleaned['lead_time'],
    bins=bins,
    labels=labels
)
lead_time_analysis=df_cleaned.groupby(
    'lead_time_group',
    observed=False
).agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
lead_time_analysis['cancellation_rate']*=100
print("\nLead Time wise cancellation analysis:")
print(lead_time_analysis.round(2).to_string())

#market segment analysis
print("\nMarket segment analysis")
market_analysis = df_cleaned.groupby('market_segment').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
market_analysis['cancellation_rate']*=100
print(market_analysis.round(2).to_string())
print("\nAnalysis completed")

#deposit type analysis
print("\nDeposit type Analysis")
deposit_analysis=df_cleaned.groupby('deposit_type').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
deposit_analysis['cancellation_rate']*=100
print(deposit_analysis.round(2).to_string())
print("\nAnalysis completed")

#customer type analysis
print("\nCustomer type analysis")
customer_analysis=df_cleaned.groupby('customer_type').agg(
    total_bookings=('is_canceled','count'),
    canceled_boookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
customer_analysis['cancellation_rate']*=100
print(customer_analysis.round(2).to_string())
print("\nAnalysis completed")

#Distrubution channel analysis
print("\nDistribution channel analysis")
channel_analysis=df_cleaned.groupby('distribution_channel').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
channel_analysis['cancellation_rate']*=100
print(channel_analysis.round(2).to_string())
print("\nAnalysis completed")

#ADR analysis
print("nADR analysis")
print("\nOverall ADR Statistics:")
print(df_cleaned['adr'].describe().round(2).to_string())
print("\nADR by cancellation status:")
adr_analysis=df_cleaned.groupby('is_canceled')['adr'].agg(
    ['count','mean','median','min','max']
)
adr_analysis.index=['Not canceled','canceled']
print(adr_analysis.round(2).to_string())
print("\nADR by hotel type:")
hotel_adr=df_cleaned.groupby('hotel')['adr'].agg(
['count','mean','median']
)
print(hotel_adr.round(2).to_string())
print("\nAnalysis completed")

#stay duration analysis
print("\nStay duration time")
df_cleaned['total_nights']=(
    df_cleaned['stays_in_weekend_nights']+
    df_cleaned['stays_in_week_nights']
)
bins=[-1,1,3,5,7,float('inf')]
labels=[
    '0-1 nights',
    '2-3 nights',
    '4-5 nights',
    '6-7 nights',
    'above 7 nights'
]
df_cleaned['stay_group']=pd.cut(
    df_cleaned['total_nights'],
    bins=bins,
    labels=labels
)
stay_analysis=df_cleaned.groupby(
    'stay_group',
    observed=False
).agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
stay_analysis['cancellation_rate']*=100
print("\nStay Duration wise Cancellation Analysis:")
print(stay_analysis.round(2).to_string())
print("\nAverage Stay Duration by Hotel:")
hotel_stay=df_cleaned.groupby('hotel')['total_nights'].mean()
print(hotel_stay.round(2).to_string())
print("Analysis completed")

#special requests analysis
print("\nSpecial REquests analysis")
special_analysis=df_cleaned.groupby(
    'total_of_special_requests'
).agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
special_analysis['cancellation_rate']*=100
print("\nSpecial Requests wise Cancellation Analysis:")
print(special_analysis.round(2).to_string())
print("\nAnalysis completed")

#previous cancellations analysis
print("\n Previous cancellation analysis")
previous_analysis=df_cleaned.groupby('previous_cancellations').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
previous_analysis['cancellation_rate']*=100
print("\nCancellation rate by previous cancellations:")
print(previous_analysis.round(2).to_string())
print("\nRepeat guest analysis")
repeat_analysis=df_cleaned.groupby('is_repeated_guest').agg(
    total_bookings=('is_canceled','count'),
    canceled_bookings=('is_canceled','sum'),
    cancellation_rate=('is_canceled','mean')
)
repeat_analysis['cancellation_rate']*=100
print("\nCancellation rate by Guest type:")
print(repeat_analysis.round(2).to_string())
print("\nAnalysis Completed")

#outlier analysis -ADR
print("\nADR outlier analysis")
Q1=df_cleaned['adr'].quantile(0.25)
Q3=df_cleaned['adr'].quantile(0.75)
IQR=Q3-Q1
lower_limit=Q1-1.5*IQR
upper_limit=Q3+1.5*IQR
outliers=df_cleaned[
    (df_cleaned['adr']<lower_limit)|
    (df_cleaned['adr']>upper_limit)
]
print("Q1:",round(Q1,2))
print("Q3:",round(Q3,2))
print("IQR:",round(IQR,2))
print("Lower Limit:",round(lower_limit,2))
print("upper limit:",round(upper_limit,2))
print("Number od ADR outliers:",len(outliers))
print("Percentage of ADR outliers:",
round(len(outliers)/len(df_cleaned)*100,2),"%")
print(df_cleaned['adr'].nsmallest(5).to_string(index=False))
print("\nHighest ADR values:")
print(df_cleaned['adr'].nlargest(5).to_string(index=False))
print("\nAnalysis completed")

#lead time,adults, total_nights analysis
print("Lead time, Adults, Total_nights Analysis")
columns=['lead_time','adults','total_nights']
for column in columns:
    print(f"\n{column.upper()} outlier analysis")
    Q1=df_cleaned[column].quantile(0.25)
    Q3=df_cleaned[column].quantile(0.75)
    IQR=Q3-Q1
    lower_limit=Q1-1.5*IQR
    upper_limit=Q3+1.5*IQR
    outliers=df_cleaned[
        (df_cleaned[column]<lower_limit)|
        (df_cleaned[column]>upper_limit)
    ]
    print("Q1:",round(Q1,2))
    print("Q3:",round(Q3,2))
    print("IQR:",round(IQR,2))
    print("Lower limit:",round(lower_limit,2))
    print("upper limit:",round(upper_limit,2))
    print("Number of Outliers:",len(outliers))
    percentage=len(outliers)/len(df_cleaned)*100
    print("Outlier Percentage:",round(percentage,2),"%")
print("\nAll outlier analysis completed")
