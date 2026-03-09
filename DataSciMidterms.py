# BLOCK A: SETUP & DATA PREPROCESSING
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import textwrap

# Load the dataset
df = pd.read_csv('OCD-Sports.csv')

# Fix duplicated 'Occupation' column
cols = df.columns.tolist()
cols[5] = 'Income/Allowance' 
df.columns = cols

# Rename long columns for easier reference and better chart labels
df.rename(columns={
    'How often do you go to recreational activities?': 'Frequency',
    'Which type of activities you enjoy the most?\nSelect all that apply.': 'Enjoy_Most',
    'Which recreational activities do you want to engage in?\nSelect all that apply.': 'Desired_Activities',
    'What factors are most important to you when choosing a recreational activity to engage in?': 'Important_Factors'
}, inplace=True)

# Clean up overly long activity names
df['Clean_Activities'] = df['Desired_Activities'].str.replace('Join Events: Conferences, Weddings, theater, etc', 'Join Events')
df['Clean_Activities'] = df['Clean_Activities'].str.replace('Picnics, Sunbathing, Relaxation Activities', 'Relaxation')
df['Clean_Activities'] = df['Clean_Activities'].str.replace('Drinking Alcohol, Socialization, Partying', 'Partying')
df['Clean_Activities'] = df['Clean_Activities'].str.replace('Drinking Alcohol, Partying', 'Partying')
df['Clean_Activities'] = df['Clean_Activities'].str.replace(r'Athletic Sports activities \(Ball games, racket games, track and field\)', 'Athletic Sports', regex=True)

# Set plot style
sns.set_theme(style="whitegrid")

# BLOCK B & C: DESCRIPTIVE ANALYSIS

fig, axes = plt.subplots(4, 2, figsize=(20, 20))
fig.suptitle('Descriptive Analytics Overview', fontsize=22, weight='bold', y=0.98)

# Gender Distribution
sns.countplot(data=df, x='Gender', hue='Gender', palette='pastel', legend=False, ax=axes[0, 0])
axes[0, 0].set_title('1. Gender Distribution', fontsize=14)

# Age Distribution
sns.countplot(data=df, x='Age', hue='Age', palette='Set2', legend=False, ax=axes[0, 1])
axes[0, 1].set_title('2. Age Group Distribution', fontsize=14)

# Income/Allowance Distribution
sns.countplot(data=df, y='Income/Allowance', hue='Income/Allowance', palette='viridis', legend=False, ax=axes[1, 0])
axes[1, 0].set_title('3. Income/Allowance Distribution', fontsize=14)

# Frequency of Activities
sns.countplot(data=df, x='Frequency', hue='Frequency', palette='magma', legend=False, ax=axes[1, 1])
axes[1, 1].set_title('4. Frequency of Engaging in Activities', fontsize=14)

# Frequency by Gender
sns.countplot(data=df, x='Frequency', hue='Gender', palette='muted', ax=axes[2, 0])
axes[2, 0].set_title('5. Activity Frequency Breakdown by Gender', fontsize=14)

# Age Group vs. Occupation
sns.countplot(data=df, x='Age', hue='Occupation', palette='deep', ax=axes[2, 1])
axes[2, 1].set_title('6. Occupation Breakdown by Age Group', fontsize=14)

# Top Important Factors
factors = df['Important_Factors'].dropna().str.split(', ').explode().reset_index(drop=True)
factors = factors.apply(lambda x: textwrap.fill(x, width=25)) 
sns.countplot(y=factors, order=factors.value_counts().index, hue=factors, palette='rocket', legend=False, ax=axes[3, 0])
axes[3, 0].set_title('7. Most Important Factors for Choosing an Activity', fontsize=14)

# Top Desired Activities (Now using the cleaned, shorter names!)
activities = df['Clean_Activities'].dropna().str.split(', ').explode().reset_index(drop=True)
sns.countplot(y=activities, order=activities.value_counts().head(10).index, hue=activities, palette='crest', legend=False, ax=axes[3, 1])
axes[3, 1].set_title('8. Top 10 Most Desired Recreational Activities', fontsize=14)

# Force a wider horizontal space between the two columns
plt.subplots_adjust(wspace=0.5, hspace=0.5)

# Show the single big dashboard
plt.show()

# BLOCK D: PREDICTIVE ANALYSIS (ARM)
print("\nRunning Association Rule Mining...")

# Split the cleaned strings into lists
transaction_list = df['Clean_Activities'].dropna().apply(lambda x: [item.strip() for item in x.split(',')]).tolist()

# Encode for Apriori
te = TransactionEncoder()
te_ary = te.fit(transaction_list).transform(transaction_list)
df_arm = pd.DataFrame(te_ary, columns=te.columns_)

# Association Rule Mining
frequent_itemsets = apriori(df_arm, min_support=0.2, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)
rules = rules.sort_values(by=['lift'], ascending=False)

# Print to console for reference
print("\n--- TOP ASSOCIATION RULES ---")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))

# VISUALIZE THE ASSOCIATION RULES

rules['Antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
rules['Consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
rules['Rule_Name'] = rules['Antecedents_str'] + '  ->  ' + rules['Consequents_str']

# Get just the top 10 rules for the bar chart
top_10_rules = rules.head(10)

fig2, axes2 = plt.subplots(1, 2, figsize=(22, 8))
fig2.suptitle('Predictive Analytics: Association Rules', fontsize=20, weight='bold', y=1.05)

# Graph 1: Scatter Plot (Support vs Confidence)
sns.scatterplot(data=rules, x='support', y='confidence', size='lift', hue='lift', 
                sizes=(50, 400), palette='viridis', alpha=0.8, ax=axes2[0])
axes2[0].set_title('Rule Spread: Support vs. Confidence (Size/Color = Lift)', fontsize=14)
axes2[0].set_xlabel('Support (How frequently it occurs)', fontsize=12)
axes2[0].set_ylabel('Confidence (How reliable the rule is)', fontsize=12)
axes2[0].legend(title='Lift', bbox_to_anchor=(1.05, 1), loc='upper left')

# Graph 2: Horizontal Bar Chart of Top 10 Rules by Lift
sns.barplot(data=top_10_rules, y='Rule_Name', x='lift', hue='Rule_Name', palette='coolwarm', legend=False, ax=axes2[1])
axes2[1].set_title('Top 10 Strongest Associations (By Lift)', fontsize=14)
axes2[1].set_xlabel('Lift (Strength of Association)', fontsize=12)
axes2[1].set_ylabel('Association Rule (If X -> Then Y)', fontsize=12)

plt.tight_layout(pad=3.0, w_pad=5.0)
plt.show()