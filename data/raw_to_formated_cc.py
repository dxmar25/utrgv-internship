import pandas as pd
import numpy as np
import json
import re
import os
from datetime import datetime

class CreditCardDataFormatter:
    """
    Format raw credit card data into clean, standardized format
    """
    
    def __init__(self, raw_data_dir="raw_data", formatted_data_dir="formated_data", 
                 associated_table_path="associated_data/associated_table.json"):
        self.raw_data_dir = raw_data_dir
        self.formatted_data_dir = formatted_data_dir
        self.associated_table_path = associated_table_path
        
        # Create output directory if it doesn't exist
        os.makedirs(formatted_data_dir, exist_ok=True)
        
        # Load associated table for cost centers
        self.sport_mappings = self.load_sport_mappings()
        
    def load_sport_mappings(self):
        """Load sport mappings from JSON file"""
        try:
            with open(self.associated_table_path, 'r') as f:
                data = json.load(f)
            
            # Create mapping from sport names to general cost centers
            mappings = {}
            for team in data['teams']:
                for sport_name in team['sport_names']:
                    mappings[sport_name.lower().replace("'", "").replace(" ", "_")] = team['general_cost_center']
            
            print(f"Loaded sport mappings: {mappings}")
            return mappings
            
        except FileNotFoundError:
            print(f"Error: Could not find associated table at {self.associated_table_path}")
            return {}
        except json.JSONDecodeError:
            print(f"Error: Invalid JSON in {self.associated_table_path}")
            return {}
    
    def extract_sport_name_from_filename(self, filename):
        """Extract sport name from filename"""
        # Remove file extension and '_raw_cc' suffix
        base_name = filename.replace('_raw_cc.csv', '').replace('.csv', '')
        return base_name.lower()
    
    def get_general_cost_center(self, sport_name):
        """Get general cost center for a sport"""
        sport_key = sport_name.lower().replace("'", "").replace(" ", "_")
        return self.sport_mappings.get(sport_key, None)
    
    def clean_amount(self, amount_str):
        """Clean currency strings and convert to float"""
        if pd.isna(amount_str):
            return 0.0
        
        amount_clean = str(amount_str).strip()
        amount_clean = amount_clean.replace('$', '').replace(',', '').replace('"', '').replace("'", '')
        
        try:
            return float(amount_clean)
        except ValueError:
            return 0.0
    
    def clean_merchant_name(self, merchant_name):
        """Clean merchant names to extract core business name"""
        if pd.isna(merchant_name):
            return "UNKNOWN"
        
        merchant = str(merchant_name).upper().strip()
        
        # Remove common trailing patterns
        patterns_to_remove = [
            r'\s+\d{3,}.*$',  # Remove numbers with 4+ digits and everything after
            r'\s+#\d+.*$',    # Remove # followed by numbers (with or without space)
            r'#\s*\d+.*$',    # Remove # followed by optional spaces and numbers
            r'\s+\d{3}-\d{3}-\d{4}.*$',  # Remove phone numbers
            r'\s+[A-Z]{2}$',  # Remove state abbreviations at the end
            r'\s+\*\d+.*$',   # Remove * followed by numbers
            r' -',  # Remove ' -' (space and dash) anywhere in the string
            r'\s+[A-Z]{2}\d+.*$',  # Remove state abbreviation followed by numbers at end (e.g., TX546)
            r'\s+[A-Z]\d+.*$',  # Remove single letter followed by numbers at end (e.g., F3781)
            r'^\d{3,}\s*',  # Remove leading numbers (3 or more digits) and optional spaces
            r'\s+#\s*$',  # Remove lone trailing '#'
        ]
        
        for pattern in patterns_to_remove:
            merchant = re.sub(pattern, '', merchant)
        
        # Extract core business names
        core_patterns = [
            (r'^(STARBUCKS).*', r'\1'),
            (r'^(AGENT FEE).*', r'\1'),
            (r'^(UA\.COM).*', r'\1'),
            (r'^(UNITED).*', r'\1'),
            (r'^(AMERICAN AIRLINES).*', r'\1'),
            (r'^(DELTA).*', r'\1'),
            (r'^(MARRIOTT).*', r'\1'),
            (r'^(HILTON).*', r'\1'),
            (r'^(HYATT).*', r'\1'),
            (r'^(WALMART).*', r'\1'),
            (r'^(COMFORT SUITES).*', r'\1'),
            (r'^(AMAZON).*', r'\1'),
            (r'^(UBER).*', r'\1'),
            (r'^(LYFT).*', r'\1'),
            (r'^(EXXON).*', r'\1'),
            (r'^(SHELL).*', r'\1'),
            (r'^(SMOOTHY KING).*', r'\1'),
            (r'^(CHICK-FIL-A).*', r'\1'),
            (r'^(SUBWAY).*', r'\1'),
            (r'^(TACO BELL).*', r'\1'),
            (r'^(JIMMY JOHN\'S).*', r'\1'),
        ]
        
        for pattern, replacement in core_patterns:
            if re.match(pattern, merchant):
                merchant = re.sub(pattern, replacement, merchant)
                break
        
        return merchant.strip()
    
    def clean_string_field(self, field_value):
        """Clean string fields by removing quotes and trimming whitespace"""
        if pd.isna(field_value):
            return ""
        return str(field_value).replace('"', '').strip()
    
    def clean_location_field(self, field_value):
        """Clean location fields (city/state) by uppercasing and trimming"""
        if pd.isna(field_value):
            return ""
        return str(field_value).strip().upper()
    
    def format_transaction_date(self, date_str):
        """Format transaction date to standard format"""
        if pd.isna(date_str):
            return None
        
        try:
            # Try to parse the date and return in standard format
            date_obj = pd.to_datetime(date_str)
            return date_obj.strftime('%m/%d/%Y')
        except:
            return str(date_str)
    
    def process_raw_file(self, filename):
        """Process a single raw credit card file"""
        print(f"\nProcessing file: {filename}")
        
        # Extract sport name from filename
        sport_name = self.extract_sport_name_from_filename(filename)
        print(f"Detected sport: {sport_name}")
        
        # Get general cost center
        general_cost_center = self.get_general_cost_center(sport_name)
        if general_cost_center is None:
            print(f"Warning: Could not find general cost center for sport '{sport_name}'")
            general_cost_center = "UNKNOWN"
        else:
            print(f"General cost center: {general_cost_center}")
        
        # Load raw data
        input_path = os.path.join(self.raw_data_dir, filename)
        try:
            df = pd.read_csv(input_path)
            print(f"Loaded {len(df)} transactions")
        except FileNotFoundError:
            print(f"Error: Could not find file {input_path}")
            return False
        except Exception as e:
            print(f"Error loading file: {e}")
            return False
        
        # Create formatted dataframe with required columns
        formatted_df = pd.DataFrame()
        
        # Clean and add cardholder names
        formatted_df['Cardholder First Name'] = df['Cardholder First Name'].apply(self.clean_string_field)
        formatted_df['Cardholder Last Name'] = df['Cardholder Last Name'].apply(self.clean_string_field)
        
        # Format transaction date
        formatted_df['Transaction Date'] = df['Transaction Date'].apply(self.format_transaction_date)
        
        # Clean merchant name
        formatted_df['Clean Merchant Name'] = df['Clean Merchant Name'].apply(self.clean_merchant_name)
        
        # Clean location fields
        formatted_df['Merchant City'] = df['Merchant City'].apply(self.clean_location_field)
        formatted_df['Merchant State'] = df['Merchant State'].apply(self.clean_location_field)
        
        # Clean purchase category and MCC description
        formatted_df['Purchase Category'] = df['Purchase Category'].apply(self.clean_string_field)
        formatted_df['MCC Description'] = df['MCC Description'].apply(self.clean_string_field)
        
        # Clean transaction amount
        formatted_df['Total Transaction Amount'] = df['Total Transaction Amount (USD)'].apply(self.clean_amount)
        
        # Keep original type of expense (if present)
        if 'Type of Expense' in df.columns:
            formatted_df['Type of Expense'] = df['Type of Expense'].apply(self.clean_string_field)
        else:
            formatted_df['Type of Expense'] = ""
        
        # Add general cost center (same for all rows) - do this after other columns are populated
        formatted_df['general_cost_center'] = general_cost_center
        
        # Remove rows with invalid data
        initial_count = len(formatted_df)
        
        # Remove rows with missing essential data
        formatted_df = formatted_df.dropna(subset=['Cardholder First Name', 'Cardholder Last Name', 'Transaction Date'])
        
        # Remove rows with zero or negative amounts
        formatted_df = formatted_df[formatted_df['Total Transaction Amount'] > 0]
        
        final_count = len(formatted_df)
        removed_count = initial_count - final_count
        
        if removed_count > 0:
            print(f"Removed {removed_count} invalid transactions")
        
        print(f"Final dataset: {final_count} valid transactions")
        
        # Save formatted data
        output_filename = filename.replace('_raw_cc.csv', '_formatted.csv')
        output_path = os.path.join(self.formatted_data_dir, output_filename)
        
        try:
            formatted_df.to_csv(output_path, index=False)
            print(f"Saved formatted data to: {output_path}")
            
            # Print summary
            print(f"\nSummary for {sport_name}:")
            print(f"  Original transactions: {initial_count}")
            print(f"  Valid transactions: {final_count}")
            print(f"  General cost center: {general_cost_center}")
            
            if 'Type of Expense' in df.columns and not df['Type of Expense'].isna().all():
                expense_counts = formatted_df['Type of Expense'].value_counts()
                print(f"  Expense type distribution:")
                for expense_type, count in expense_counts.items():
                    if expense_type.strip():  # Only show non-empty types
                        print(f"    {expense_type.strip()}: {count}")
            
            return True
            
        except Exception as e:
            print(f"Error saving file: {e}")
            return False
    
    def process_all_files(self):
        """Process all raw credit card files in the directory"""
        print("="*60)
        print("CREDIT CARD DATA FORMATTING PROCESSOR")
        print("="*60)
        
        # Find all raw CC files
        raw_files = [f for f in os.listdir(self.raw_data_dir) if f.endswith('_raw_cc.csv')]
        
        if not raw_files:
            print(f"No raw credit card files found in {self.raw_data_dir}")
            print("Looking for files ending with '_raw_cc.csv'")
            return
        
        print(f"Found {len(raw_files)} raw credit card files:")
        for f in raw_files:
            print(f"  - {f}")
        
        print(f"\nOutput directory: {self.formatted_data_dir}")
        print(f"Associated table: {self.associated_table_path}")
        
        # Process each file
        successful = 0
        failed = 0
        
        for filename in raw_files:
            try:
                if self.process_raw_file(filename):
                    successful += 1
                else:
                    failed += 1
            except Exception as e:
                print(f"Unexpected error processing {filename}: {e}")
                failed += 1
        
        print("\n" + "="*60)
        print("PROCESSING COMPLETE")
        print("="*60)
        print(f"Successfully processed: {successful} files")
        print(f"Failed to process: {failed} files")
        
        if successful > 0:
            print(f"\nFormatted files saved to: {self.formatted_data_dir}/")

def main():
    """Main function to run the formatter"""
    
    # Initialize the formatter
    # Update these paths as needed for your directory structure
    formatter = CreditCardDataFormatter(
        raw_data_dir="raw_data",
        formatted_data_dir="formated_data", 
        associated_table_path="../associated_data/associated_table.json"
    )
    
    # Process all files
    formatter.process_all_files()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user. Goodbye!")
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()