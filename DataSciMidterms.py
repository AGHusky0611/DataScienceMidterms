import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import textwrap

df = pd.read_excel('OCD-Sports.xlsx', sheet_name="cleaned_ocd-sports")
df = df[~df['Age'].astype(str).str.contains('2026-10-19', na=False)]

cols = df.columns.tolist()
cols[5] = 'Income/Allowance' 
df.columns = cols

df.rename(columns={
    'How often do you go to recreational activities?': 'Frequency',
    'Which type of activities you enjoy the most?\nSelect all that apply.': 'Enjoy_Most',
    'Which recreational activities do you want to engage in?\nSelect all that apply.': 'Desired_Activities',
    'What factors are most important to you when choosing a recreational activity to engage in?': 'Important_Factors'
}, inplace=True)

df['Clean_Activities'] = df['Desired_Activities'].str.replace('Join Events: Conferences, Weddings, theater, etc', 'Join Events')
df['Clean_Activities'] = df['Clean_Activities'].str.replace('Picnics, Sunbathing, Relaxation Activities', 'Relaxation')
df['Clean_Activities'] = df['Clean_Activities'].str.replace('Drinking Alcohol, Socialization, Partying', 'Partying')
df['Clean_Activities'] = df['Clean_Activities'].str.replace('Drinking Alcohol, Partying', 'Partying')
df['Clean_Activities'] = df['Clean_Activities'].str.replace(r'Athletic Sports activities \(Ball games, racket games, track and field\)', 'Athletic Sports', regex=True)

sns.set_theme(style="whitegrid")

print("\n==========================================")
print("--- 1. GENDER DISTRIBUTION (CLI) ---")
print("==========================================")
gender_counts = df['Gender'].value_counts()
for gender, count in gender_counts.items():
    print(f"{gender}: {count} respondents")
print("==========================================\n")

fig, axes = plt.subplots(3, 2, figsize=(26, 20))
fig.suptitle('Descriptive Analytics Overview', fontsize=22, weight='bold', y=0.98)

age_counts = df['Age'].value_counts()
explode_values = [0] + [0.1] * (len(age_counts) - 1)

wedges, texts, autotexts = axes[0, 0].pie(age_counts, autopct='%1.1f%%', startangle=140, 
                                          colors=sns.color_palette('pastel'), explode=explode_values, pctdistance=0.85)
axes[0, 0].set_title('1. Age Group Distribution', fontsize=16, weight='bold')
axes[0, 0].legend(wedges, age_counts.index, title="Age Groups", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))

sns.countplot(data=df, y='Income/Allowance', hue='Income/Allowance', palette='husl', legend=False, ax=axes[0, 1])
axes[0, 1].set_title('2. Income/Allowance Distribution', fontsize=16, weight='bold')

sns.countplot(data=df, x='Frequency', hue='Gender', palette='muted', ax=axes[1, 0])
axes[1, 0].set_title('3. Activity Frequency Breakdown by Gender', fontsize=16, weight='bold')

occ_age_counts = df.value_counts(['Occupation']).reset_index(name='count')
occ_labels = occ_age_counts['Occupation'].astype(str)

wedges2, texts2, autotexts2 = axes[1, 1].pie(occ_age_counts['count'], autopct='%1.1f%%', startangle=90, colors=sns.color_palette('Set3'))
axes[1, 1].set_title('4. Occupation Breakdown', fontsize=16, weight='bold')
axes[1, 1].legend(wedges2, occ_labels, title="Occupations", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))

factors = df['Important_Factors'].dropna().str.split(', ').explode().reset_index(drop=True)
factors = factors.apply(lambda x: textwrap.fill(x, width=25))
sns.countplot(y=factors, order=factors.value_counts().index, hue=factors, palette='rocket', legend=False, ax=axes[2, 0])
axes[2, 0].set_title('5. Most Important Factors for Choosing an Activity', fontsize=16, weight='bold')

activities = df['Clean_Activities'].dropna().str.split(', ').explode().reset_index(drop=True)
sns.countplot(y=activities, order=activities.value_counts().head(10).index, hue=activities, palette='crest', legend=False, ax=axes[2, 1])
axes[2, 1].set_title('6. Top 10 Most Desired Recreational Activities', fontsize=16, weight='bold')

plt.subplots_adjust(left=0.05, right=0.85, top=0.93, bottom=0.05, wspace=0.8, hspace=0.6)
plt.show()

print("Running Association Rule Mining...")

transaction_list = df['Clean_Activities'].dropna().apply(lambda x: [item.strip() for item in x.split(',')]).tolist()

te = TransactionEncoder()
te_ary = te.fit(transaction_list).transform(transaction_list)
df_arm = pd.DataFrame(te_ary, columns=te.columns_)

frequent_itemsets = apriori(df_arm, min_support=0.2, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)

rules['Antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
rules['Consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

mask = ~((rules['Antecedents_str'].str.contains('Partying') & rules['Consequents_str'].str.contains('Socialization')) | 
         (rules['Antecedents_str'].str.contains('Socialization') & rules['Consequents_str'].str.contains('Partying')))
rules = rules[mask].copy()

rules['Rule_Name'] = rules['Antecedents_str'] + '  ->  ' + rules['Consequents_str']
rules['Confidence_Pct'] = rules['confidence'] * 100

print("\n--- TOP ASSOCIATION RULES (FILTERED) ---")
print(rules.sort_values(by=['lift'], ascending=False)[['Antecedents_str', 'Consequents_str', 'support', 'confidence', 'lift']].head(10))

columns_to_export = ['Antecedents_str', 'Consequents_str', 'support', 'confidence', 'Confidence_Pct', 'lift']
export_df = rules.sort_values(by=['lift'], ascending=False)[columns_to_export].copy()

export_df.rename(columns={
    'Antecedents_str': 'If (Antecedent)',
    'Consequents_str': 'Then (Consequent)',
    'support': 'Support',
    'confidence': 'Confidence',
    'Confidence_Pct': 'Confidence (%)',
    'lift': 'Lift'
}, inplace=True)

export_df.to_excel('ARM_Results.xlsx', index=False)
print("\nSUCCESS: ARM Results have been exported to 'ARM_Results.xlsx' in your folder!")

top_10_confidence = rules.sort_values(by=['confidence'], ascending=False).head(10).copy()
top_10_lift = rules.sort_values(by=['lift'], ascending=False).head(10).copy()

top_10_confidence['Wrapped_Rule_Name'] = top_10_confidence['Rule_Name'].apply(lambda x: textwrap.fill(x, width=30))
top_10_lift['Wrapped_Rule_Name'] = top_10_lift['Rule_Name'].apply(lambda x: textwrap.fill(x, width=30))

fig2, axes2 = plt.subplots(1, 2, figsize=(30, 12)) 
fig2.suptitle('Predictive Analytics: Association Rules', fontsize=24, weight='bold', y=1.02)

sns.barplot(data=top_10_confidence, y='Wrapped_Rule_Name', x='Confidence_Pct', hue='Wrapped_Rule_Name', palette='mako', legend=False, ax=axes2[0])
axes2[0].set_title('Top 10 Rules by Confidence (Probability)', fontsize=18, pad=15)
axes2[0].set_xlabel('Confidence (%) - "If they chose X, there is a Y% chance they chose Z"', fontsize=14)
axes2[0].set_ylabel('Association Rule (If X -> Then Y)', fontsize=16)
axes2[0].set_xlim(0, 100)
axes2[0].tick_params(axis='y', labelsize=11, pad=15) 

sns.barplot(data=top_10_lift, y='Wrapped_Rule_Name', x='lift', hue='Wrapped_Rule_Name', palette='coolwarm', legend=False, ax=axes2[1])
axes2[1].set_title('Top 10 Strongest Associations (By Lift)', fontsize=18, pad=15)
axes2[1].set_xlabel('Lift (Overall Strength of the Connection)', fontsize=14)
axes2[1].set_ylabel('')
axes2[1].tick_params(axis='y', labelsize=11, pad=15)

plt.tight_layout(pad=6.0, w_pad=12.0) 
plt.show()