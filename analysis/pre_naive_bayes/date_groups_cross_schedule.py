import pandas as pd
from datetime import datetime
import numpy as np

def parse_date(date_str):
    """Parse date string in MM-DD-YYYY or MM/DD/YYYY format"""
    try:
        if '-' in date_str:
            return datetime.strptime(date_str, '%m-%d-%Y')
        elif '/' in date_str:
            return datetime.strptime(date_str, '%m/%d/%Y')
        else:
            return None
    except:
        return None

def date_overlaps_with_range(game_date, start_date, end_date):
    """Check if a game date falls within a date range"""
    return start_date <= game_date <= end_date

def main():
    # Read the data files
    print("Loading data files...")
    
    # Load women's tennis schedule
    schedule_df = pd.read_csv('team_schedules/formated_schedules/womens_tennis_2024_2025.csv')
    
    # Load date group analysis
    date_groups_df = pd.read_csv('analysis_data/date_group_analysis.csv')
    
    print(f"Loaded {len(schedule_df)} schedule entries and {len(date_groups_df)} date groups")
    
    # Filter for non-home games (Away and Neutral)
    non_home_games = schedule_df[schedule_df['At'].isin(['Away', 'Neutral'])].copy()
    print(f"Found {len(non_home_games)} non-home games")
    
    # Convert dates to datetime objects
    non_home_games['game_date'] = non_home_games['Date'].apply(parse_date)
    date_groups_df['start_date'] = date_groups_df['Start_Date'].apply(parse_date)
    date_groups_df['end_date'] = date_groups_df['End_Date'].apply(parse_date)
    
    # Remove any rows with invalid dates
    non_home_games = non_home_games.dropna(subset=['game_date'])
    date_groups_df = date_groups_df.dropna(subset=['start_date', 'end_date'])
    
    print(f"After date parsing: {len(non_home_games)} games, {len(date_groups_df)} date groups")
    
    # Find overlapping date groups for each non-home game
    matches = []
    
    for _, game in non_home_games.iterrows():
        game_date = game['game_date']
        
        # Find date groups that overlap with this game
        overlapping_groups = date_groups_df[
            (date_groups_df['start_date'] <= game_date) & 
            (date_groups_df['end_date'] >= game_date)
        ]
        
        for _, group in overlapping_groups.iterrows():
            match = {
                # Game information
                'Game_Date': game['Date'],
                'Game_Time': game['Time'],
                'Game_Location': game['At'],
                'Game_City': game['City'],
                'Game_State': game['State'],
                
                # Date group information
                'Group_ID': group['Group_ID'],
                'Group_Start_Date': group['Start_Date'],
                'Group_End_Date': group['End_Date'],
                'Number_of_Transactions': group['Number_of_Transactions'],
                'Dominant_Expense_Type': group['Dominant_Expense_Type'],
                'Operating_Count': group['Operating_Count'],
                'Team_Travel_Count': group['Team_Travel_Count'],
                'Recruiting_Travel_Count': group['Recruiting_Travel_Count'],
                'Operating_Pct': group['Operating_Pct'],
                'Team_Travel_Pct': group['Team_Travel_Pct'],
                'Recruiting_Travel_Pct': group['Recruiting_Travel_Pct'],
                'Total_Amount': group['Total_Amount'],
                'Operating_Amount': group['Operating_Amount'],
                'Team_Travel_Amount': group['Team_Travel_Amount'],
                'Recruiting_Travel_Amount': group['Recruiting_Travel_Amount']
            }
            matches.append(match)
    
    # Create DataFrame from matches
    cross_schedule_df = pd.DataFrame(matches)
    
    print(f"\nFound {len(cross_schedule_df)} matches between non-home games and date groups")
    
    if len(cross_schedule_df) > 0:
        # Convert 'Game_Date' to datetime and sort by it
        cross_schedule_df['Game_Date_dt'] = pd.to_datetime(cross_schedule_df['Game_Date'], errors='coerce')
        cross_schedule_df = cross_schedule_df.sort_values(
            by='Game_Date_dt',
            ascending=True,
            ignore_index=True
        )
        cross_schedule_df = cross_schedule_df.drop(columns=['Game_Date_dt'])
        
        # Save to CSV
        output_file = 'analysis_data/date_groups_cross_schedule.csv'
        cross_schedule_df.to_csv(output_file, index=False)
        print(f"Results saved to: {output_file}")
        
        # Display summary
        print("\nSummary of matches:")
        print("-" * 50)
        for _, row in cross_schedule_df.iterrows():
            print(f"Game: {row['Game_Date']} - {row['Game_City']}, {row['Game_State']} ({row['Game_Location']})")
            print(f"  Group {row['Group_ID']}: {row['Group_Start_Date']} to {row['Group_End_Date']}")
            print(f"  Transactions: {row['Number_of_Transactions']} ({row['Dominant_Expense_Type']})")
            print(f"  Team Travel: {row['Team_Travel_Pct']:.1f}% (${row['Team_Travel_Amount']:.2f})")
            print()
        
        # Additional analysis
        print("Analysis Summary:")
        print(f"Total matched date groups: {cross_schedule_df['Group_ID'].nunique()}")
        print(f"Total transactions in matched groups: {cross_schedule_df['Number_of_Transactions'].sum()}")
        print(f"Average team travel percentage: {cross_schedule_df['Team_Travel_Pct'].mean():.1f}%")
        print(f"Total team travel amount: ${cross_schedule_df['Team_Travel_Amount'].sum():.2f}")
        
    else:
        print("No matches found between non-home games and date groups")
        print("\nDebug information:")
        print("Non-home game dates:")
        for _, game in non_home_games.iterrows():
            print(f"  {game['Date']} - {game['City']}, {game['State']}")
        
        print("\nDate group ranges:")
        for _, group in date_groups_df.head(10).iterrows():
            print(f"  Group {group['Group_ID']}: {group['Start_Date']} to {group['End_Date']}")

if __name__ == "__main__":
    main()