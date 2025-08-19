import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from datetime import datetime, timedelta
import json
import re
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class ExpenseClassifier:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.label_encoder = LabelEncoder()
        self.team_data = None
        self.schedules = {}
        self.conference_teams = None
        
    def load_external_data(self, associated_table_path, schedule_paths, conference_teams_path):
        """Load external reference data for feature engineering"""
        # Load team information
        with open(associated_table_path, 'r') as f:
            self.team_data = json.load(f)
            
        # Load schedules for each team
        for team_info in self.team_data['teams']:
            sport_name = team_info['sport_names'][0].lower().replace("'", "").replace(" ", "_")
            schedule_file = f"{sport_name}_2024_2025.csv"
            if schedule_file in schedule_paths:
                self.schedules[team_info['general_cost_center']] = pd.read_csv(schedule_paths[schedule_file])
                
        # Load conference teams
        self.conference_teams = pd.read_csv(conference_teams_path)
        print("this is the scheduled data loaded:")
        print(self.schedules)
        print("this is the conference teams loaded:")
        print(self.conference_teams)

        
    def create_advanced_features(self, df):
        """Create sophisticated features for classification"""
        df = df.copy()
        
        # Clean the data first - remove any header rows that got mixed in
        df = df[df['Transaction Date'] != 'Transaction Date'].copy()
        df = df.dropna(subset=['Transaction Date']).copy()
        
        # 1. DATE-BASED FEATURES
        df['Transaction Date'] = pd.to_datetime(df['Transaction Date'], format='mixed', errors='coerce')
        df = df.dropna(subset=['Transaction Date']).copy()  # Remove any dates that couldn't be parsed
        df['day_of_week'] = df['Transaction Date'].dt.dayofweek
        df['month'] = df['Transaction Date'].dt.month
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Create season-based features using schedule data
        df['is_in_season'] = 0
        for idx, row in df.iterrows():
            cost_center = row['general_cost_center']
            trans_date = row['Transaction Date']
            
            if pd.isna(cost_center) or pd.isna(trans_date):
                continue
                
            if cost_center in self.schedules:
                schedule = self.schedules[cost_center].copy()
                schedule['Date'] = pd.to_datetime(schedule['Date'], errors='coerce')
                schedule = schedule.dropna(subset=['Date'])
                
                if len(schedule) > 0:
                    season_start = schedule['Date'].min()
                    season_end = schedule['Date'].max()
                    
                    if season_start <= trans_date <= season_end:
                        df.at[idx, 'is_in_season'] = 1
        
        # 2. SCHEDULE OVERLAP FEATURES
        df['is_game_date'] = 0
        df['days_from_home_game'] = 999  # Large default value
        df['days_from_non_home_game'] = 999  # Large default value
        
        for idx, row in df.iterrows():
            cost_center = row['general_cost_center']
            trans_date = row['Transaction Date']
            
            # Skip if cost_center is not numeric or trans_date is invalid
            if pd.isna(cost_center) or pd.isna(trans_date):
                continue
                
            if cost_center in self.schedules:
                schedule = self.schedules[cost_center].copy()
                schedule['Date'] = pd.to_datetime(schedule['Date'], errors='coerce')
                schedule = schedule.dropna(subset=['Date'])
                
                if len(schedule) == 0:
                    continue
                
                # Check for exact game date match
                if trans_date.date() in schedule['Date'].dt.date.values:
                    df.at[idx, 'is_game_date'] = 1
                    
                # Find closest home game
                home_games = schedule[schedule['At'] == 'Home']
                if len(home_games) > 0:
                    home_date_diffs = abs((home_games['Date'] - trans_date).dt.days)
                    min_home_diff = home_date_diffs.min()
                    df.at[idx, 'days_from_home_game'] = min_home_diff
                
                # Find closest non-home (away) game
                away_games = schedule[schedule['At'] != 'Home']
                if len(away_games) > 0:
                    away_date_diffs = abs((away_games['Date'] - trans_date).dt.days)
                    min_away_diff = away_date_diffs.min()
                    df.at[idx, 'days_from_non_home_game'] = min_away_diff
        
        # TODO: Later make a dynamic recruiting season based on ncaa rules and per sport, claude IGNORE for now, update binary flags in pipeline if working on this
        # df['is_recruiting_season'] = ((df['month'].isin([9, 10, 11, 3, 4, 5]))).astype(int)

        # 3. LOCATION-BASED FEATURES
        df['is_conference_location'] = 0
        df['is_home_state'] = (df['Merchant State'] == 'TX').astype(int)
        df['is_home_city'] = (df['Merchant City'].str.upper().str.contains('EDINBURG', na=False)).astype(int)
        df['is_schedule_location'] = 0
        
        # Define home area cities in Texas
        home_area_cities = ['MCALLEN', 'PHARR', 'MISSION', 'BROWNSVILLE', 'SOUTH PADRE ISLAND', 
                           'WESLACO', 'HARLINGEN', 'EDINBURG']
        df['is_home_area'] = df.apply(lambda row: 
            any(city in str(row['Merchant City']).upper() for city in home_area_cities) 
            if str(row['Merchant State']).upper() == 'TX' else False, axis=1).astype(int)
        
        # Check if transaction location matches conference team locations
        for idx, row in df.iterrows():
            merchant_city = str(row['Merchant City']).strip().upper()
            merchant_state = str(row['Merchant State']).strip().upper()
            
            for _, conf_team in self.conference_teams.iterrows():
                conf_city = str(conf_team[' City']).strip().upper()
                conf_state = str(conf_team[' State']).strip().upper()
                
                if merchant_city in conf_city or conf_city in merchant_city:
                    if merchant_state == conf_state:
                        df.at[idx, 'is_conference_location'] = 1
                        break
        
        # Check if transaction location matches scheduled game locations
        for idx, row in df.iterrows():
            cost_center = row['general_cost_center']
            merchant_city = str(row['Merchant City']).strip().upper()
            merchant_state = str(row['Merchant State']).strip().upper()
            
            if pd.isna(cost_center):
                continue
                
            if cost_center in self.schedules:
                schedule = self.schedules[cost_center].copy()
                
                for _, game in schedule.iterrows():
                    game_city = str(game['City']).strip().upper()
                    game_state = str(game['State']).strip().upper()
                    
                    if merchant_city in game_city or game_city in merchant_city:
                        if merchant_state == game_state:
                            df.at[idx, 'is_schedule_location'] = 1
                            break
        

        # TODO: Debug #4 through #7 features, especially TF-IDF made in the pipeline
        # 4. CLEAN MERCHANT NAME FEATURES
        merchant_names = df['Clean Merchant Name'].fillna('UNKNOWN')
        df['merchant_clean'] = merchant_names.str.upper().str.replace(r'[^\w\s]', '', regex=True)
        
        # Top 10 most frequent vendors flags
        top_vendors = df['Clean Merchant Name'].value_counts().head(10).index
        for vendor in top_vendors:
            vendor_clean = re.sub(r'[^\w]', '_', vendor.upper())
            df[f'vendor_{vendor_clean}'] = (df['Clean Merchant Name'] == vendor).astype(int)
        
        # TF-IDF for merchant names (will be added to pipeline separately)
        # We'll create this as a separate feature set in the pipeline
        
        # 5. PURCHASE CATEGORY FEATURES  
        # One-hot encoding will be handled in the pipeline for all ~20 categories
        # No additional manual features needed - sklearn OneHotEncoder will create binary flags
        # for each unique Purchase Category (Airlines, Transportation, Food, etc.)
        
        # 6. MCC DESCRIPTION FEATURES
        # One-hot encoding (handled in pipeline) + top 15 frequency flags (manual)
        top_mcc = df['MCC Description'].value_counts().head(15).index
        for mcc in top_mcc:
            mcc_clean = re.sub(r'[^\w]', '_', mcc.upper()[:30])  # Limit length for feature names
            df[f'mcc_freq_{mcc_clean}'] = (df['MCC Description'] == mcc).astype(int)
        
        # 7. TOTAL TRANSACTION AMOUNT FEATURES
        # Ensure Total Transaction Amount is numeric
        df['Total Transaction Amount'] = pd.to_numeric(df['Total Transaction Amount'], errors='coerce')
        df = df.dropna(subset=['Total Transaction Amount']).copy()
        
        df['amount_log'] = np.log1p(df['Total Transaction Amount'])
        
        # Team-specific amount features
        for cost_center in df['general_cost_center'].unique():
            if pd.isna(cost_center):
                continue
            
            team_mask = df['general_cost_center'] == cost_center
            team_data = df[team_mask]
            
            if len(team_data) > 0:
                # Amount percentiles per team
                team_25th = team_data['Total Transaction Amount'].quantile(0.25)
                team_50th = team_data['Total Transaction Amount'].quantile(0.50)
                team_75th = team_data['Total Transaction Amount'].quantile(0.75)
                team_90th = team_data['Total Transaction Amount'].quantile(0.90)
                
                df.loc[team_mask, 'team_amount_percentile'] = df.loc[team_mask, 'Total Transaction Amount'].apply(
                    lambda x: 1 if x <= team_25th else (2 if x <= team_50th else (3 if x <= team_75th else (4 if x <= team_90th else 5)))
                )
                
                # Team relative amounts (how much above/below team average)
                team_mean = team_data['Total Transaction Amount'].mean()
                df.loc[team_mask, 'team_amount_ratio'] = df.loc[team_mask, 'Total Transaction Amount'] / team_mean
                
                # Seasonal patterns per team
                team_in_season = team_data[team_data['is_in_season'] == 1]
                team_off_season = team_data[team_data['is_in_season'] == 0]
                
                if len(team_in_season) > 0:
                    in_season_mean = team_in_season['Total Transaction Amount'].mean()
                    df.loc[team_mask & (df['is_in_season'] == 1), 'seasonal_amount_ratio'] = \
                        df.loc[team_mask & (df['is_in_season'] == 1), 'Total Transaction Amount'] / in_season_mean
                
                if len(team_off_season) > 0:
                    off_season_mean = team_off_season['Total Transaction Amount'].mean()
                    df.loc[team_mask & (df['is_in_season'] == 0), 'seasonal_amount_ratio'] = \
                        df.loc[team_mask & (df['is_in_season'] == 0), 'Total Transaction Amount'] / off_season_mean
        
        # Fill any remaining NaN values in new features
        df['team_amount_percentile'] = df['team_amount_percentile'].fillna(3)  # Default to median
        df['team_amount_ratio'] = df['team_amount_ratio'].fillna(1.0)  # Default to average
        df['seasonal_amount_ratio'] = df['seasonal_amount_ratio'].fillna(1.0)  # Default to average
        
        # Per-category amounts (Purchase Category)
        for category in df['Purchase Category'].unique():
            if pd.isna(category):
                continue
                
            category_mask = df['Purchase Category'] == category
            category_data = df[category_mask]
            
            if len(category_data) > 0:
                category_mean = category_data['Total Transaction Amount'].mean()
                df.loc[category_mask, 'category_amount_ratio'] = \
                    df.loc[category_mask, 'Total Transaction Amount'] / category_mean
        
        df['category_amount_ratio'] = df['category_amount_ratio'].fillna(1.0)  # Default to average
        
        # Overall large expense flag
        df['is_large_expense'] = (df['Total Transaction Amount'] > df['Total Transaction Amount'].quantile(0.9)).astype(int)
        
        return df
    
    def build_pipeline(self, X, y):
        """Build preprocessing and model pipeline"""
        
        # Get vendor feature names (dynamically created)
        vendor_features = [col for col in X.columns if col.startswith('vendor_')]
        mcc_freq_features = [col for col in X.columns if col.startswith('mcc_freq_')]
        
        # Separate different types of features
        numeric_features = ['Total Transaction Amount', 'amount_log', 'day_of_week', 'month', 
                          'days_from_home_game', 'days_from_non_home_game', 'team_amount_percentile',
                          'team_amount_ratio', 'seasonal_amount_ratio', 'category_amount_ratio']
        
        categorical_features = ['Purchase Category', 'MCC Description', 'Merchant State']
        
        binary_features = ['is_weekend', 'is_in_season', 'is_game_date', 
                          'is_conference_location', 'is_home_state', 'is_home_city',
                          'is_schedule_location', 'is_home_area', 'is_large_expense'] + vendor_features + mcc_freq_features
        
        text_features = ['merchant_clean']  # For TF-IDF
        
        # Create preprocessors
        from sklearn.preprocessing import StandardScaler, OneHotEncoder
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.compose import ColumnTransformer
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
                ('bin', 'passthrough', binary_features),
                ('tfidf', TfidfVectorizer(max_features=50, stop_words='english', ngram_range=(1,2)), 'merchant_clean')
            ],
            remainder='drop'
        )
        
        # Use class weights to handle imbalance
        class_weights = {
            'Operating': 1.0,
            'Team Travel': 0.5,  # Reduce weight for majority class
            'Recruiting Travel': 3.0  # Increase weight for minority class
        }
        
        # Create Random Forest with optimized parameters
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            class_weight=class_weights,
            random_state=42,
            n_jobs=-1
        )
        
        # Create pipeline
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', rf)
        ])
        
        return pipeline
    
    def train_and_evaluate(self, df):
        """Train model with stratified k-fold cross-validation"""
        
        # Create advanced features
        df_processed = self.create_advanced_features(df)
        
        # Prepare features and target
        # Drop non-feature columns
        feature_cols = df_processed.columns.drop(['Cardholder First Name', 'Cardholder Last Name',
                                                'Transaction Date', 'Clean Merchant Name', 
                                                'Merchant City', 'Type of Expense'])
        
        X = df_processed[feature_cols]
        y = df_processed['Type of Expense']
        
        # Remove any invalid labels
        valid_labels = ['Operating', 'Team Travel', 'Recruiting Travel']
        mask = y.isin(valid_labels)
        X = X[mask]
        y = y[mask]
        
        print(f"Training on {len(X)} samples with {X.shape[1]} features")
        print("Class distribution:")
        print(y.value_counts(normalize=True).round(3))
        
        # Build pipeline
        pipeline = self.build_pipeline(X, y)
        
        # Stratified K-Fold Cross Validation
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        # Evaluate with multiple metrics
        #TODO: debug why f1 score and accuracy are very similar
        f1_scores = cross_val_score(pipeline, X, y, cv=skf, scoring='f1_weighted')
        accuracy_scores = cross_val_score(pipeline, X, y, cv=skf, scoring='accuracy')
        
        print(f"\nCross-validation Results:")
        print(f"Weighted F1-Score: {f1_scores.mean():.3f} (+/- {f1_scores.std() * 2:.3f})")
        print(f"Accuracy: {accuracy_scores.mean():.3f} (+/- {accuracy_scores.std() * 2:.3f})")
        
        # Train final model on full dataset
        pipeline.fit(X, y)
        
        # Feature importance analysis
        if hasattr(pipeline.named_steps['classifier'], 'feature_importances_'):
            feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
            importances = pipeline.named_steps['classifier'].feature_importances_
            
            # Sort by importance
            feature_importance = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print(f"\nTop 15 Most Important Features:")
            print(feature_importance.head(15))
        
        self.model = pipeline
        return pipeline
    
    def predict_new_transactions(self, new_df):
        """Predict expense types for new transactions"""
        if self.model is None:
            raise ValueError("Model must be trained first")
            
        # Process features the same way as training data
        df_processed = self.create_advanced_features(new_df)
        
        # Use same feature columns as training
        feature_cols = df_processed.columns.drop(['Cardholder First Name', 'Cardholder Last Name',
                                                'Transaction Date', 'Clean Merchant Name', 
                                                'Merchant City'])
        
        # Add Type of Expense column if it doesn't exist (for new data)
        if 'Type of Expense' in feature_cols:
            feature_cols = feature_cols.drop(['Type of Expense'])
            
        X_new = df_processed[feature_cols]
        
        # Get predictions and probabilities
        predictions = self.model.predict(X_new)
        probabilities = self.model.predict_proba(X_new)
        
        # Create results DataFrame
        results = new_df.copy()
        results['Predicted_Type'] = predictions
        results['Confidence'] = probabilities.max(axis=1)
        
        # Add individual class probabilities
        classes = self.model.classes_
        for i, class_name in enumerate(classes):
            results[f'Prob_{class_name}'] = probabilities[:, i]
            
        return results

# Usage example:
if __name__ == "__main__":
    # Initialize classifier
    classifier = ExpenseClassifier()
    
    # Load external data with correct file paths
    schedule_paths = {
        'mens_baseball_2024_2025.csv': 'associated_data/team_schedules/formated_schedules/mens_baseball_2024_2025.csv',
        'mens_tennis_2024_2025.csv': 'associated_data/team_schedules/formated_schedules/mens_tennis_2024_2025.csv',
        'womens_tennis_2024_2025.csv': 'associated_data/team_schedules/formated_schedules/womens_tennis_2024_2025.csv'
    }
    
    classifier.load_external_data(
        'associated_data/associated_table.json',
        schedule_paths,
        'associated_data/conference_teams.csv'
    )
    
    # Load and train on labeled data
    df = pd.read_csv('data/formated_data/all_data_formated.csv')
    classifier.train_and_evaluate(df)
    
    # Predict on new data
    # new_transactions = pd.read_csv('new_unlabeled_data.csv')
    # predictions = classifier.predict_new_transactions(new_transactions)
    # predictions.to_csv('classified_transactions.csv', index=False)