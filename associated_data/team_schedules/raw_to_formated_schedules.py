import pandas as pd
import re
from datetime import datetime
import argparse

def clean_cell_value(value):
    """Remove surrounding quotes and whitespace from cell values"""
    if pd.isna(value):
        return ""
    value = str(value).strip()
    # Remove surrounding quotes if they exist
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        value = value[1:-1]
    return value.strip()

def parse_date(date_str):
    """Parse date string and convert to MM/DD/YYYY format"""
    if not date_str or pd.isna(date_str):
        return ""
    
    date_str = clean_cell_value(date_str)
    
    # Remove day of week in parentheses if present
    date_str = re.sub(r'\s*\([^)]+\)', '', date_str)
    
    # Try different date formats
    date_formats = [
        '%B %d, %Y',      # April 12, 2025
        '%b %d, %Y',      # Apr 12, 2025
        '%m/%d/%Y',       # 4/12/2025
        '%m-%d-%Y',       # 4-12-2025
        '%Y-%m-%d',       # 2025-04-12
    ]
    
    for fmt in date_formats:
        try:
            parsed_date = datetime.strptime(date_str.strip(), fmt)
            return parsed_date.strftime('%m/%d/%Y')
        except ValueError:
            continue
    
    # If no format matches, try to extract with regex
    # Look for Month Day, Year pattern
    month_pattern = r'(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)'
    date_match = re.search(rf'{month_pattern}\s+(\d{{1,2}}),?\s+(\d{{4}})', date_str, re.IGNORECASE)
    
    if date_match:
        month_str, day_str, year_str = date_match.groups()
        
        # Convert month name to number
        month_mapping = {
            'january': 1, 'jan': 1, 'february': 2, 'feb': 2, 'march': 3, 'mar': 3,
            'april': 4, 'apr': 4, 'may': 5, 'june': 6, 'jun': 6,
            'july': 7, 'jul': 7, 'august': 8, 'aug': 8, 'september': 9, 'sep': 9,
            'october': 10, 'oct': 10, 'november': 11, 'nov': 11, 'december': 12, 'dec': 12
        }
        
        month_num = month_mapping.get(month_str.lower())
        if month_num:
            return f"{month_num}/{int(day_str)}/{year_str}"
    
    # If all else fails, return original string
    return date_str

def parse_location(location_str):
    """Parse location string and extract city and state"""
    if not location_str or pd.isna(location_str):
        return "", ""
    
    location_str = clean_cell_value(location_str)
    
    # State abbreviations mapping
    state_abbrevs = {
        'Alabama': 'AL', 'Alaska': 'AK', 'Arizona': 'AZ', 'Arkansas': 'AR', 'California': 'CA',
        'Colorado': 'CO', 'Connecticut': 'CT', 'Delaware': 'DE', 'Florida': 'FL', 'Georgia': 'GA',
        'Hawaii': 'HI', 'Idaho': 'ID', 'Illinois': 'IL', 'Indiana': 'IN', 'Iowa': 'IA',
        'Kansas': 'KS', 'Kentucky': 'KY', 'Louisiana': 'LA', 'Maine': 'ME', 'Maryland': 'MD',
        'Massachusetts': 'MA', 'Michigan': 'MI', 'Minnesota': 'MN', 'Mississippi': 'MS',
        'Missouri': 'MO', 'Montana': 'MT', 'Nebraska': 'NE', 'Nevada': 'NV', 'New Hampshire': 'NH',
        'New Jersey': 'NJ', 'New Mexico': 'NM', 'New York': 'NY', 'North Carolina': 'NC',
        'North Dakota': 'ND', 'Ohio': 'OH', 'Oklahoma': 'OK', 'Oregon': 'OR', 'Pennsylvania': 'PA',
        'Rhode Island': 'RI', 'South Carolina': 'SC', 'South Dakota': 'SD', 'Tennessee': 'TN',
        'Texas': 'TX', 'Utah': 'UT', 'Vermont': 'VT', 'Virginia': 'VA', 'Washington': 'WA',
        'West Virginia': 'WV', 'Wisconsin': 'WI', 'Wyoming': 'WY'
    }
    
    # If there is a '/', split and use the first part for city/state extraction
    if '/' in location_str:
        location_main = location_str.split('/')[0].strip()
    else:
        location_main = location_str

    # Try to match "City, State" or "City, ST" pattern
    location_match = re.search(r'^(.+),\s*([A-Z]{2}|[A-Za-z\s]+)$', location_main)
    
    if location_match:
        city = location_match.group(1).strip()
        state = location_match.group(2).strip()
        
        # Convert full state name to abbreviation if needed
        if len(state) > 2:
            state = state_abbrevs.get(state, state)
        
        return city, state.upper()
    
    # If no comma found, assume entire string is city
    print("assuming entire string is city:", location_main)
    return location_main, ""

def standardize_schedule_data(input_file, output_file):
    """
    Main function to standardize schedule data from CSV
    
    Args:
        input_file (str): Path to input CSV file
        output_file (str): Path to output CSV file
    """
    try:
        # Read the CSV file
        df = pd.read_csv(input_file)
        
        # Create new dataframe with standardized columns
        standardized_data = []
        
        for index, row in df.iterrows():
            # Parse date
            date_standardized = parse_date(row.get('Date', ''))
            
            # Parse time
            time_standardized = parse_time(row.get('Time', ''))
            
            # Clean 'At' field
            at_value = clean_cell_value(row.get('At', ''))
            
            # Parse location
            location_value = row.get('Location', '')
            city, state = parse_location(location_value)
            
            standardized_data.append({
                'Date': date_standardized,
                'Time': time_standardized,
                'At': at_value,
                'City': city,
                'State': state
            })
        
        # Create new dataframe
        result_df = pd.DataFrame(standardized_data)
        
        # Save to CSV
        result_df.to_csv(output_file, index=False)
        
        print(f"Successfully processed {len(result_df)} records")
        print(f"Output saved to: {output_file}")
        
        # Display sample of results
        print("\nSample of standardized data:")
        print(result_df.head(10).to_string(index=False))
        
        return result_df
        
    except Exception as e:
        print(f"Error processing file: {str(e)}")
        return None

def parse_time(time_str):
    """Parse time string and convert to military time (24-hour format)"""
    if not time_str or pd.isna(time_str):
        return ""
    
    time_str = clean_cell_value(time_str).lower()
    
    # Handle common time formats
    # Match patterns like "11 a.m.", "2:30 p.m.", "1pm", "12:00 PM", etc.
    time_patterns = [
        r'(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)',  # 11:30 a.m. or 2:30 PM
        r'(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)',          # 11 a.m. or 2 PM
        r'(\d{1,2}):(\d{2})',                         # 14:30 (already military)
        r'(\d{1,2})'                                  # Just hour (assume AM if < 12, else military)
    ]
    
    for pattern in time_patterns:
        match = re.search(pattern, time_str)
        if match:
            groups = match.groups()
            
            if len(groups) == 3:  # Hour, minute, AM/PM
                hour = int(groups[0])
                minute = int(groups[1])
                period = groups[2].replace('.', '').lower()
                
                # Convert to 24-hour format
                if period.startswith('p') and hour != 12:
                    hour += 12
                elif period.startswith('a') and hour == 12:
                    hour = 0
                    
                return f"{hour:02d}:{minute:02d}"
                
            elif len(groups) == 2 and groups[1] and ('a' in groups[1] or 'p' in groups[1]):  # Hour only with AM/PM
                hour = int(groups[0])
                period = groups[1].replace('.', '').lower()
                
                # Convert to 24-hour format
                if period.startswith('p') and hour != 12:
                    hour += 12
                elif period.startswith('a') and hour == 12:
                    hour = 0
                    
                return f"{hour:02d}:00"
                
            elif len(groups) == 2 and groups[1].isdigit():  # Hour:minute without AM/PM (assume already military)
                hour = int(groups[0])
                minute = int(groups[1])
                return f"{hour:02d}:{minute:02d}"
                
            elif len(groups) == 1:  # Just hour
                hour = int(groups[0])
                if hour <= 12:  # Assume AM for single digit hours
                    return f"{hour:02d}:00"
                else:  # Already in military time
                    return f"{hour:02d}:00"
    
    # Handle special cases
    if 'noon' in time_str:
        return "12:00"
    elif 'midnight' in time_str:
        return "00:00"
    
    # If no pattern matches, return original string
    return time_str

def validate_data(df):
    """Validate the standardized data and report any issues"""
    if df is None:
        return
    
    print("\n" + "="*50)
    print("DATA VALIDATION REPORT")
    print("="*50)
    
    total_rows = len(df)
    
    # Check for empty dates
    empty_dates = df['Date'].isna().sum() + (df['Date'] == '').sum()
    print(f"Empty dates: {empty_dates}/{total_rows} ({empty_dates/total_rows*100:.1f}%)")
    
    # Check for empty locations
    empty_cities = df['City'].isna().sum() + (df['City'] == '').sum()
    print(f"Empty cities: {empty_cities}/{total_rows} ({empty_cities/total_rows*100:.1f}%)")
    
    empty_states = df['State'].isna().sum() + (df['State'] == '').sum()
    print(f"Empty states: {empty_states}/{total_rows} ({empty_states/total_rows*100:.1f}%)")
    
    # Show unique 'At' values
    print(f"\nUnique 'At' values: {df['At'].unique()}")
    
    # Show problematic dates (if any)
    problematic_dates = df[~df['Date'].str.match(r'^\d{1,2}/\d{1,2}/\d{4}$', na=False)]
    if not problematic_dates.empty:
        print(f"\nProblematic date formats found:")
        print(problematic_dates[['Date']].head())

# Example usage
if __name__ == "__main__":
    # Replace with your actual file paths
    parser = argparse.ArgumentParser(description="Standardize team schedule data from CSV.")
    parser.add_argument('-i', '--input', required=True, help='Path to input CSV file')
    parser.add_argument('-o', '--output', required=True, help='Path to output CSV file')
    args = parser.parse_args()

    input_file = args.input
    output_file = args.output
    
    # Process the data
    result = standardize_schedule_data(input_file, output_file)
    
    # Validate the results
    validate_data(result)