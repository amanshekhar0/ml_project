import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

match = pd.read_csv('matches.csv')
delivery = pd.read_csv('deliveries.csv')

total_score_df = delivery.groupby(['match_id', 'inning']).sum()['total_runs'].reset_index()
total_score_df = total_score_df[total_score_df['inning'] == 1]

match_df = match.merge(total_score_df[['match_id', 'total_runs']], left_on='id', right_on='match_id')
match_df['team1'] = match_df['team1'].replace({'Delhi Daredevils': 'Delhi Capitals', 'Deccan Chargers': 'Sunrisers Hyderabad'})
match_df['team2'] = match_df['team2'].replace({'Delhi Daredevils': 'Delhi Capitals', 'Deccan Chargers': 'Sunrisers Hyderabad'})
teams = [
    'Sunrisers Hyderabad',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Kings XI Punjab',
    'Chennai Super Kings',
    'Rajasthan Royals',
    'Delhi Capitals',
]
match_df = match_df[match_df['team1'].isin(teams) & match_df['team2'].isin(teams)]
match_df = match_df[['match_id', 'city', 'winner', 'total_runs']]

delivery_df = match_df.merge(delivery, on='match_id')
delivery_df = delivery_df[delivery_df['inning'] == 2]
ball_number = delivery_df['over'] * 6 + delivery_df['ball'] - 1
delivery_df['current_score'] = delivery_df.groupby('match_id')['total_runs_y'].cumsum()
delivery_df['runs_left'] = delivery_df['total_runs_x'] - delivery_df['current_score']
delivery_df['balls_left'] = 120 - ball_number

delivery_df['player_dismissed'] = (
    delivery_df['player_dismissed']
    .fillna('0')
    .apply(lambda x: x if x == '0' else '1')
    .astype(int)
)
wickets = delivery_df.groupby('match_id')['player_dismissed'].cumsum().values
delivery_df['wickets'] = 10 - wickets

delivery_df['overs_completed'] = ball_number / 6
delivery_df['crr'] = delivery_df['current_score'] / delivery_df['overs_completed'].replace({0: pd.NA})
delivery_df['crr'] = delivery_df['crr'].fillna(0)
delivery_df['rrr'] = (delivery_df['runs_left'] * 6) / delivery_df['balls_left']

def result(row):
    return 1 if row['batting_team'] == row['winner'] else 0

delivery_df['result'] = delivery_df.apply(result, axis=1)
final_df = delivery_df[
    [
        'batting_team',
        'bowling_team',
        'city',
        'runs_left',
        'balls_left',
        'wickets',
        'total_runs_x',
        'crr',
        'rrr',
        'result',
    ]
]
final_df = final_df.sample(final_df.shape[0], random_state=1)
final_df.dropna(inplace=True)
final_df = final_df[final_df['balls_left'] > 0]

X = final_df.iloc[:, :-1]
y = final_df.iloc[:, -1]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

trf = ColumnTransformer(
    [
        (
            'trf',
            OneHotEncoder(sparse_output=False, drop='first'),
            ['batting_team', 'bowling_team', 'city'],
        )
    ],
    remainder='passthrough',
)

pipe = Pipeline(
    steps=[
        ('step1', trf),
        (
            'step2',
            RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=1,
                n_jobs=-1,
            ),
        ),
    ]
)

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f'accuracy:{acc:.4f}')

with open('pipe.pkl', 'wb') as f:
    pickle.dump(pipe, f)
