import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from datetime import datetime, timedelta
from collections import Counter
import os
from scipy import stats

class CreditCardFeatureAnalyzer:
    """Comprehensive feature analysis for credit card transactions"""
    
    def __init__(self, file_path, output_dir="analysis_data"):
        self.file_path = file_path
        self.output_dir = output_dir
        self.df = None
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
    def load_and_clean_data(self):
        """Load and perform initial data cleaning"""
        print("Loading and cleaning data...")
        
        self.df = pd.read_csv(self.file_path)
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Columns: {self.df.columns.tolist()}")
        print(f"\nTarget distribution:")
        print(self.df['Type of Expense'].value_counts())
        
        # Clean transaction amounts
        def clean_amount(amount_str):
            """Clean currency strings and convert to float"""
            if pd.isna(amount_str):
                return 0.0
            
            amount_clean = str(amount_str).strip()
            amount_clean = amount_clean.replace('$', '').replace(',', '').replace('"', '').replace("'", '')
            
            try:
                return float(amount_clean)
            except ValueError:
                return 0.0
        
        self.df['Total Transaction Amount (USD)'] = self.df['Total Transaction Amount (USD)'].apply(clean_amount)
        
        # Convert dates
        self.df['Transaction Date'] = pd.to_datetime(self.df['Transaction Date'])
        
        # Create full name
        self.df['Full Name'] = self.df['Cardholder First Name'] + ' ' + self.df['Cardholder Last Name']
        
        print("Data cleaning complete!")
        
    def analyze_cardholder_names(self):
        """Analyze cardholder names and their expense patterns"""
        print("\n" + "="*50)
        print("ANALYZING CARDHOLDER NAMES")
        print("="*50)
        print("DEBUG - Actual expense types in data:")
        print(self.df['Type of Expense'].unique())
        
        # Group by full name
        name_analysis = self.df.groupby('Full Name').agg({
            'Type of Expense': lambda x: x.value_counts().to_dict(),
            'Total Transaction Amount (USD)': ['count', 'sum', 'mean']
        }).reset_index()

        name_analysis.columns = ['Full Name', 'Expense_Breakdown', 'Transaction_Count', 'Total_Amount', 'Avg_Amount']
        
        # Extract expense type counts
        expense_breakdown_col = name_analysis.columns[1]  # This is the expense breakdown column
        print(f"DEBUG - Using column: {expense_breakdown_col}")

        expense_types = list(self.df['Type of Expense'].unique())
        print(f"DEBUG - Expense types: {expense_types}")

        for expense_type in expense_types:
            name_analysis[f'{expense_type}_Count'] = name_analysis[expense_breakdown_col].apply(
                lambda x: x.get(expense_type, 0) if isinstance(x, dict) else 0
            )
            name_analysis[f'{expense_type}_Pct'] = (
                name_analysis[f'{expense_type}_Count'] / name_analysis['Transaction_Count'] * 100
            ).round(2)
        
        # Sort by transaction count
        name_analysis = name_analysis.sort_values('Transaction_Count', ascending=False)
        
        print(f"\nCardholder Analysis Summary:")
        print(f"Total unique cardholders: {len(name_analysis)}")
        print(f"Average transactions per cardholder: {name_analysis['Transaction_Count'].mean():.1f}")
        
        print(f"\nTop 10 Cardholders by Transaction Count:")
        display_cols = ['Full Name', 'Transaction_Count', 'Total_Amount']
        for expense_type in expense_types:
            display_cols.extend([f'{expense_type}_Count', f'{expense_type}_Pct'])
        print(name_analysis[display_cols].head(10).to_string(index=False))
        
        # Save to CSV
        output_file = os.path.join(self.output_dir, 'cardholder_analysis.csv')
        name_analysis.drop(name_analysis.columns[1], axis=1).to_csv(output_file, index=False)
        print(f"\nCardholder analysis saved to: {output_file}")
        
        return name_analysis
    
    def analyze_transaction_dates(self):
        """Analyze transaction date patterns and groupings"""
        print("\n" + "="*50)
        print("ANALYZING TRANSACTION DATES")
        print("="*50)

        print("DEBUG - Actual expense types in data:")
        print(self.df['Type of Expense'].unique())
        
        # Sort by date
        df_sorted = self.df.sort_values('Transaction Date').copy()
        
        # First, group transactions by date and count transactions per day
        daily_transactions = df_sorted.groupby(df_sorted['Transaction Date'].dt.date).size().reset_index()
        daily_transactions.columns = ['Date', 'Transaction_Count']
        daily_transactions = daily_transactions.sort_values('Date')
        
        print("DEBUG - Daily transaction counts:")
        print(daily_transactions.head(10))
        
        # Now create groups based on your rules
        date_groups = []
        i = 0
        
        while i < len(daily_transactions):
            current_date = daily_transactions.iloc[i]['Date']
            current_count = daily_transactions.iloc[i]['Transaction_Count']
            
            # Rule 3: Skip isolated single transactions
            if current_count == 1:
                # Check if it's isolated (no consecutive days with transactions)
                prev_isolated = (i == 0) or (current_date - daily_transactions.iloc[i-1]['Date']).days > 1
                next_isolated = (i == len(daily_transactions)-1) or (daily_transactions.iloc[i+1]['Date'] - current_date).days > 1
                
                if prev_isolated and next_isolated:
                    i += 1
                    continue  # Skip this isolated single transaction
            
            # Start a new group
            group_dates = [current_date]
            group_start_idx = i
            
            # Rule 1: If current day has >1 transaction, it starts a group
            if current_count > 1:
                # Rule 2: Check for consecutive days to extend the group
                j = i + 1
                while j < len(daily_transactions):
                    next_date = daily_transactions.iloc[j]['Date']
                    if (next_date - group_dates[-1]).days == 1:  # Consecutive day
                        group_dates.append(next_date)
                        j += 1
                    else:
                        break  # No longer consecutive
                i = j
            else:
                # Single transaction day that's not isolated - check for consecutive days
                j = i + 1
                while j < len(daily_transactions):
                    next_date = daily_transactions.iloc[j]['Date']
                    if (next_date - group_dates[-1]).days == 1:  # Consecutive day
                        group_dates.append(next_date)
                        j += 1
                    else:
                        break
                i = j
            
            # Only add groups with more than just isolated single transactions
            total_transactions_in_group = daily_transactions[
                daily_transactions['Date'].isin(group_dates)
            ]['Transaction_Count'].sum()
            
            if total_transactions_in_group > 1 or len(group_dates) > 1:
                # Get all transaction indices for this group
                group_transaction_indices = []
                for group_date in group_dates:
                    day_indices = df_sorted[df_sorted['Transaction Date'].dt.date == group_date].index.tolist()
                    group_transaction_indices.extend(day_indices)
                
                date_groups.append(group_transaction_indices)
        
        print(f"DEBUG - Found {len(date_groups)} valid groups")
        
        # Analyze each date group
        group_analysis = []
        expense_types = [' Operating ', ' Recruiting Travel ', ' Team Travel ']
        
        for i, group_indices in enumerate(date_groups):
            group_data = df_sorted.loc[group_indices]
            
            start_date = group_data['Transaction Date'].min().strftime('%m-%d-%Y')
            end_date = group_data['Transaction Date'].max().strftime('%m-%d-%Y')
            
            expense_counts = group_data['Type of Expense'].value_counts()
            expense_amounts = group_data.groupby('Type of Expense')['Total Transaction Amount (USD)'].sum()
            
            # Calculate counts and percentages
            operating_count = expense_counts.get(' Operating ', 0)
            team_travel_count = expense_counts.get(' Team Travel ', 0)
            recruiting_count = expense_counts.get(' Recruiting Travel ', 0)
            total_transactions = len(group_data)
            
            # Calculate percentages
            operating_pct = round(operating_count / total_transactions * 100, 2) if total_transactions > 0 else 0
            team_travel_pct = round(team_travel_count / total_transactions * 100, 2) if total_transactions > 0 else 0
            recruiting_pct = round(recruiting_count / total_transactions * 100, 2) if total_transactions > 0 else 0
            
            # Determine dominant expense type
            count_dict = {' Operating ': operating_count, ' Team Travel ': team_travel_count, ' Recruiting Travel ': recruiting_count}
            dominant_expense_type = max(count_dict, key=count_dict.get).strip() if max(count_dict.values()) > 0 else 'None'
            
            group_info = {
                'Group_ID': i + 1,
                'Start_Date': start_date,
                'End_Date': end_date,
                'Number_of_Transactions': total_transactions,
                'Dominant_Expense_Type': dominant_expense_type,
                'Operating_Count': operating_count,
                'Team_Travel_Count': team_travel_count,
                'Recruiting_Travel_Count': recruiting_count,
                'Operating_Pct': operating_pct,
                'Team_Travel_Pct': team_travel_pct,
                'Recruiting_Travel_Pct': recruiting_pct,
                'Total_Amount': group_data['Total Transaction Amount (USD)'].sum(),
                'Operating_Amount': expense_amounts.get(' Operating ', 0),
                'Team_Travel_Amount': expense_amounts.get(' Team Travel ', 0),
                'Recruiting_Travel_Amount': expense_amounts.get(' Recruiting Travel ', 0)
            }
            
            group_analysis.append(group_info)
        
        group_df = pd.DataFrame(group_analysis)
        
        # Sort by total number of transactions (descending)
        group_df = group_df.sort_values('Number_of_Transactions', ascending=False)
        
        print(f"\nDate Group Analysis Summary:")
        print(f"Total date groups: {len(group_df)}")
        if len(group_df) > 0:
            print(f"Average transactions per group: {group_df['Number_of_Transactions'].mean():.1f}")
            
            print(f"\nTop 15 Date Groups by Transaction Count:")
            print(group_df.head(15).to_string(index=False))
        else:
            print("No valid groups found based on the grouping rules.")
        
        # Save to CSV
        output_file = os.path.join(self.output_dir, 'date_group_analysis.csv')
        group_df.to_csv(output_file, index=False)
        print(f"\nDate group analysis saved to: {output_file}")
        
        return group_df
    
    def clean_merchant_name(self, merchant_name):
        """Clean merchant names to extract core business name"""
        if pd.isna(merchant_name):
            return "UNKNOWN"
        
        merchant = str(merchant_name).upper().strip()
        
        # Remove common trailing patterns
        patterns_to_remove = [
            r'\s+\d{4,}.*$',  # Remove numbers with 4+ digits and everything after
            r'\s+#\d+.*$',    # Remove # followed by numbers (with or without space)
            r'#\s*\d+.*$',    # Remove # followed by optional spaces and numbers
            r'\s+\d{3}-\d{3}-\d{4}.*$',  # Remove phone numbers
            r'\s+[A-Z]{2}$',  # Remove state abbreviations at the end
            r'\s+\*\d+.*$',   # Remove * followed by numbers
            # r'\s+\-.*$',      # Remove - and everything after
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
    
    # TODO: add total transcation amount per merchant, just for fun
    def analyze_merchants(self):
        """Analyze merchant names and their expense patterns"""
        print("\n" + "="*50)
        print("ANALYZING MERCHANT NAMES")
        print("="*50)
        
        # Clean merchant names
        self.df['Clean_Merchant_Core'] = self.df['Clean Merchant Name'].apply(self.clean_merchant_name)
        
        # Group by cleaned merchant name
        merchant_analysis = self.df.groupby('Clean_Merchant_Core').agg({
            'Type of Expense': lambda x: x.value_counts().to_dict(),
            'Total Transaction Amount (USD)': ['count', 'sum', 'mean']
        }).reset_index()
        
        # Flatten column names
        merchant_analysis.columns = ['Merchant_Name', 'Expense_Breakdown', 'Transaction_Count', 'Total_Amount', 'Avg_Amount']
        
        # Extract expense type counts and percentages
        expense_types = [' Operating ', ' Recruiting Travel ', ' Team Travel ']
        for expense_type in expense_types:
            merchant_analysis[f'{expense_type}_Count'] = merchant_analysis['Expense_Breakdown'].apply(
                lambda x: x.get(expense_type, 0) if isinstance(x, dict) else 0
            )
            merchant_analysis[f'{expense_type}_Pct'] = (
                merchant_analysis[f'{expense_type}_Count'] / merchant_analysis['Transaction_Count'] * 100
            ).round(2)
        
        # Calculate dominant expense type
        merchant_analysis['Dominant_Expense_Type'] = merchant_analysis.apply(
            lambda row: max(expense_types, key=lambda x: row[f'{x}_Count']), axis=1
        )
        
        # Sort by transaction count
        merchant_analysis = merchant_analysis.sort_values('Transaction_Count', ascending=False)
        
        print(f"\nMerchant Analysis Summary:")
        print(f"Total unique merchants (cleaned): {len(merchant_analysis)}")
        print(f"Average transactions per merchant: {merchant_analysis['Transaction_Count'].mean():.1f}")
        
        print(f"\nTop 15 Merchants by Transaction Count:")
        display_cols = ['Merchant_Name', 'Transaction_Count', 'Dominant_Expense_Type', 'Total_Amount']
        for expense_type in expense_types:
            display_cols.append(f'{expense_type}_Pct')
            
        print(merchant_analysis[merchant_analysis['Transaction_Count'] >= 2][display_cols].to_string(index=False))
        
        # Save to CSV
        output_file = os.path.join(self.output_dir, 'merchant_analysis.csv')
        merchant_analysis.drop('Expense_Breakdown', axis=1).to_csv(output_file, index=False)
        print(f"\nMerchant analysis saved to: {output_file}")
        
        return merchant_analysis
    
    def analyze_locations(self):
        """Analyze merchant cities and states"""
        print("\n" + "="*50)
        print("ANALYZING MERCHANT LOCATIONS")
        print("="*50)
        
        # Clean and combine city and state - uppercase and strip whitespace
        self.df['Merchant_City_Clean'] = self.df['Merchant City'].astype(str).str.strip().str.upper()
        self.df['Merchant_State_Clean'] = self.df['Merchant State'].astype(str).str.strip().str.upper()
        self.df['Location'] = self.df['Merchant_City_Clean'] + ', ' + self.df['Merchant_State_Clean']
        
        # Group by location
        location_analysis = self.df.groupby('Location').agg({
            'Type of Expense': lambda x: x.value_counts().to_dict(),
            'Total Transaction Amount (USD)': ['count', 'sum', 'mean']
        }).reset_index()
        
        # Flatten column names
        location_analysis.columns = ['Location', 'Expense_Breakdown', 'Transaction_Count', 'Total_Amount', 'Avg_Amount']
        
        # Extract expense type counts and percentages
        expense_types = [' Operating ', ' Recruiting Travel ', ' Team Travel ']
        for expense_type in expense_types:
            location_analysis[f'{expense_type}_Count'] = location_analysis['Expense_Breakdown'].apply(
                lambda x: x.get(expense_type, 0) if isinstance(x, dict) else 0
            )
            location_analysis[f'{expense_type}_Pct'] = (
                location_analysis[f'{expense_type}_Count'] / location_analysis['Transaction_Count'] * 100
            ).round(2)
        
        # Calculate dominant expense type
        location_analysis['Dominant_Expense_Type'] = location_analysis.apply(
            lambda row: max(expense_types, key=lambda x: row[f'{x}_Count']), axis=1
        )
        
        # Sort by transaction count
        location_analysis = location_analysis.sort_values('Transaction_Count', ascending=False)
        
        print(f"\nLocation Analysis Summary:")
        print(f"Total unique locations: {len(location_analysis)}")
        print(f"Average transactions per location: {location_analysis['Transaction_Count'].mean():.1f}")
        
        print(f"\nTop 15 Locations by Transaction Count:")
        display_cols = ['Location', 'Transaction_Count', 'Dominant_Expense_Type',
                    'Total_Amount']
        for expense_type in expense_types:
            display_cols.append(f'{expense_type}_Pct')
        print(location_analysis[location_analysis['Transaction_Count'] >= 3][display_cols].to_string(index=False))
        
        # Save to CSV
        output_file = os.path.join(self.output_dir, 'location_analysis.csv')
        location_analysis.drop('Expense_Breakdown', axis=1).to_csv(output_file, index=False)
        print(f"\nLocation analysis saved to: {output_file}")
        
        return location_analysis
    
    def analyze_purchase_categories(self):
        """Analyze purchase categories"""
        print("\n" + "="*50)
        print("ANALYZING PURCHASE CATEGORIES")
        print("="*50)

        # Clean purchase categories by stripping whitespace
        self.df['Purchase_Category_Clean'] = self.df['Purchase Category'].astype(str).str.strip()
        
        # Group by cleaned purchase category
        category_analysis = self.df.groupby('Purchase_Category_Clean').agg({
            'Type of Expense': lambda x: x.value_counts().to_dict(),
            'Total Transaction Amount (USD)': ['count', 'sum', 'mean']
        }).reset_index()
        
        # Flatten column names
        category_analysis.columns = ['Purchase_Category', 'Expense_Breakdown', 'Transaction_Count', 'Total_Amount', 'Avg_Amount']
        
        # Extract expense type counts and percentages
        expense_types = [' Operating ', ' Recruiting Travel ', ' Team Travel ']
        for expense_type in expense_types:
            category_analysis[f'{expense_type}_Count'] = category_analysis['Expense_Breakdown'].apply(
                lambda x: x.get(expense_type, 0) if isinstance(x, dict) else 0
            )
            category_analysis[f'{expense_type}_Pct'] = (
                category_analysis[f'{expense_type}_Count'] / category_analysis['Transaction_Count'] * 100
            ).round(2)
        
        # Calculate dominant expense type
        category_analysis['Dominant_Expense_Type'] = category_analysis.apply(
            lambda row: max(expense_types, key=lambda x: row[f'{x}_Count']), axis=1
        )
        
        # Sort by transaction count
        category_analysis = category_analysis.sort_values('Transaction_Count', ascending=False)
        
        print(f"\nPurchase Category Analysis Summary:")
        print(f"Total unique categories: {len(category_analysis)}")
        
        print(f"\nAll Purchase Categories:")
        display_cols = ['Purchase_Category', 'Transaction_Count', 'Dominant_Expense_Type', 'Total_Amount']
        for expense_type in expense_types:
            display_cols.append(f'{expense_type}_Pct')
        print(category_analysis[display_cols].to_string(index=False))
        
        # Save to CSV
        output_file = os.path.join(self.output_dir, 'purchase_category_analysis.csv')
        category_analysis.drop('Expense_Breakdown', axis=1).to_csv(output_file, index=False)
        print(f"\nPurchase category analysis saved to: {output_file}")
        
        return category_analysis
    
    def analyze_mcc_descriptions(self):
        """Analyze MCC descriptions"""
        print("\n" + "="*50)
        print("ANALYZING MCC DESCRIPTIONS")
        print("="*50)
        
        # Clean MCC descriptions (remove quotes and leading/trailing whitespace)
        self.df['MCC_Clean'] = self.df['MCC Description'].astype(str).str.replace('"', '').str.strip()
        
        # Group by MCC description
        mcc_analysis = self.df.groupby('MCC_Clean').agg({
            'Type of Expense': lambda x: x.value_counts().to_dict(),
            'Total Transaction Amount (USD)': ['count', 'sum', 'mean']
        }).reset_index()
        
        # Flatten column names
        mcc_analysis.columns = ['MCC_Description', 'Expense_Breakdown', 'Transaction_Count', 'Total_Amount', 'Avg_Amount']
        
        # Extract expense type counts and percentages
        expense_types = [' Operating ', ' Recruiting Travel ', ' Team Travel ']
        for expense_type in expense_types:
            mcc_analysis[f'{expense_type}_Count'] = mcc_analysis['Expense_Breakdown'].apply(
                lambda x: x.get(expense_type, 0) if isinstance(x, dict) else 0
            )
            mcc_analysis[f'{expense_type}_Pct'] = (
                mcc_analysis[f'{expense_type}_Count'] / mcc_analysis['Transaction_Count'] * 100
            ).round(2)
        
        # Calculate dominant expense type
        mcc_analysis['Dominant_Expense_Type'] = mcc_analysis.apply(
            lambda row: max(expense_types, key=lambda x: row[f'{x}_Count']), axis=1
        )
        
        # Sort by transaction count
        mcc_analysis = mcc_analysis.sort_values('Transaction_Count', ascending=False)
        
        print(f"\nMCC Description Analysis Summary:")
        print(f"Total unique MCC descriptions: {len(mcc_analysis)}")
        
        print(f"\nTop 15 MCC Descriptions by Transaction Count:")
        display_cols = ['MCC_Description', 'Transaction_Count', 'Dominant_Expense_Type',
                       'Total_Amount']
        for expense_type in expense_types:
            display_cols.append(f'{expense_type}_Pct')
        print(mcc_analysis[display_cols].head(15).to_string(index=False))
        
        # Save to CSV
        output_file = os.path.join(self.output_dir, 'mcc_analysis.csv')
        mcc_analysis.drop('Expense_Breakdown', axis=1).to_csv(output_file, index=False)
        print(f"\nMCC analysis saved to: {output_file}")
        
        return mcc_analysis
    
    def analyze_transaction_amounts(self):
        """Analyze transaction amounts with statistical groupings"""
        print("\n" + "="*50)
        print("ANALYZING TRANSACTION AMOUNTS")
        print("="*50)
        
        amounts = self.df['Total Transaction Amount (USD)'].dropna()
        # Clean any leading or trailing "(" or ")" from string amounts (if present)
        if amounts.dtype == object:
            amounts = amounts.apply(lambda x: str(x).strip("()")).astype(float)
        
        # Calculate statistics
        mean_amount = amounts.mean()
        std_amount = amounts.std()
        
        print(f"Amount Statistics:")
        print(f"Mean: ${mean_amount:.2f}")
        print(f"Std Dev: ${std_amount:.2f}")
        print(f"Min: ${amounts.min():.2f}")
        print(f"Max: ${amounts.max():.2f}")
        print(f"Median: ${amounts.median():.2f}")
        
        # Create groups based on standard deviations from mean
        def get_amount_group(amount):
            if pd.isna(amount):
                return "Unknown"
            
            z_score = (amount - mean_amount) / std_amount
            
            if z_score < -3:
                return "Very Low (< -3σ)"
            elif z_score < -2:
                return "Low (-3σ to -2σ)"
            elif z_score < -1:
                return "Below Average (-2σ to -1σ)"
            elif z_score < 1:
                return "Average (-1σ to +1σ)"
            elif z_score < 2:
                return "Above Average (+1σ to +2σ)"
            elif z_score < 3:
                return "High (+2σ to +3σ)"
            else:
                return "Very High (> +3σ)"
        
        self.df['Amount_Group'] = self.df['Total Transaction Amount (USD)'].apply(get_amount_group)
        
        # Analyze by amount groups
        amount_analysis = self.df.groupby('Amount_Group').agg({
            'Type of Expense': lambda x: x.value_counts().to_dict(),
            'Total Transaction Amount (USD)': ['count', 'sum', 'mean', 'min', 'max']
        }).reset_index()
        
        # Extract expense type counts and percentages
        expense_types = [' Operating ', ' Recruiting Travel ', ' Team Travel ']
        # Flatten column names
        amount_analysis.columns = ['Amount_Group', 'Expense_Breakdown', 'Transaction_Count', 
                                  'Total_Amount', 'Avg_Amount', 'Min_Amount', 'Max_Amount']
        
        for expense_type in expense_types:
            amount_analysis[f'{expense_type}_Count'] = amount_analysis['Expense_Breakdown'].apply(
                lambda x: x.get(expense_type, 0) if isinstance(x, dict) else 0
            )
            amount_analysis[f'{expense_type}_Pct'] = (
                amount_analysis[f'{expense_type}_Count'] / amount_analysis['Transaction_Count'] * 100
            ).round(2)
        
        # Order groups logically
        group_order = ["Very Low (< -3σ)", "Low (-3σ to -2σ)", "Below Average (-2σ to -1σ)", 
                      "Average (-1σ to +1σ)", "Above Average (+1σ to +2σ)", "High (+2σ to +3σ)", 
                      "Very High (> +3σ)"]
        
        amount_analysis['Group_Order'] = amount_analysis['Amount_Group'].apply(
            lambda x: group_order.index(x) if x in group_order else 999
        )
        amount_analysis = amount_analysis.sort_values('Group_Order')
        
        print(f"\nAmount Group Analysis:")
        display_cols = ['Amount_Group', 'Transaction_Count', 'Min_Amount', 'Max_Amount']
        for expense_type in expense_types:
            display_cols.extend([f'{expense_type}_Count', f'{expense_type}_Pct'])
        
        print(amount_analysis[display_cols].to_string(index=False))
        
        # Create distribution plot
        plt.figure(figsize=(12, 8))
        
        # Subplot 1: Histogram
        plt.subplot(2, 2, 1)
        plt.hist(amounts, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.axvline(mean_amount, color='red', linestyle='--', label=f'Mean: ${mean_amount:.2f}')
        plt.axvline(mean_amount + std_amount, color='orange', linestyle='--', label=f'+1σ: ${mean_amount + std_amount:.2f}')
        plt.axvline(mean_amount - std_amount, color='orange', linestyle='--', label=f'-1σ: ${mean_amount - std_amount:.2f}')
        plt.xlabel('Transaction Amount ($)')
        plt.ylabel('Frequency')
        plt.title('Transaction Amount Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Subplot 2: Log scale histogram
        plt.subplot(2, 2, 2)
        plt.hist(amounts[amounts > 0], bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
        plt.xlabel('Transaction Amount ($)')
        plt.ylabel('Frequency')
        plt.title('Transaction Amount Distribution (Log Scale)')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        
        # Subplot 3: Box plot by expense type
        plt.subplot(2, 2, 3)
        expense_data = []
        expense_labels = []
        for expense_type in expense_types:
            data = self.df[self.df['Type of Expense'] == expense_type]['Total Transaction Amount (USD)'].dropna()
            if len(data) > 0:
                expense_data.append(data)
                expense_labels.append(expense_type)
        
        plt.boxplot(expense_data, labels=expense_labels)
        plt.xlabel('Expense Type')
        plt.ylabel('Transaction Amount ($)')
        plt.title('Amount Distribution by Expense Type')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # Subplot 4: Standard deviation groups
        plt.subplot(2, 2, 4)
        group_counts = amount_analysis['Transaction_Count'].values
        group_names = [name.split('(')[0].strip() for name in amount_analysis['Amount_Group']]
        plt.bar(range(len(group_names)), group_counts, color='coral', alpha=0.7)
        plt.xlabel('Standard Deviation Groups')
        plt.ylabel('Transaction Count')
        plt.title('Transactions by Standard Deviation Groups')
        plt.xticks(range(len(group_names)), group_names, rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(self.output_dir, 'amount_distribution.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"\nAmount distribution plot saved to: {plot_file}")
        plt.show()
        
        # Save analysis to CSV
        output_file = os.path.join(self.output_dir, 'amount_analysis.csv')
        amount_analysis.drop(['Expense_Breakdown', 'Group_Order'], axis=1).to_csv(output_file, index=False)
        print(f"Amount analysis saved to: {output_file}")
        
        return amount_analysis

    def better_analyze_transaction(self):
        """Better transaction amount analysis with distribution by expense type"""
        print("\n" + "="*50)
        print("BETTER TRANSACTION AMOUNT ANALYSIS")
        print("="*50)
        
        amounts = self.df['Total Transaction Amount (USD)'].dropna()
        # Clean any leading or trailing "(" or ")" from string amounts (if present)
        if amounts.dtype == object:
            amounts = amounts.apply(lambda x: str(x).strip("()")).astype(float)
        
        # Calculate overall statistics
        mean_amount = amounts.mean()
        std_amount = amounts.std()
        
        print(f"Overall Amount Statistics:")
        print(f"Mean: ${mean_amount:.2f}")
        print(f"Std Dev: ${std_amount:.2f}")
        print(f"Min: ${amounts.min():.2f}")
        print(f"Max: ${amounts.max():.2f}")
        print(f"Median: ${amounts.median():.2f}")
        
        # Calculate statistics by expense type
        expense_types = [' Operating ', ' Recruiting Travel ', ' Team Travel ']
        expense_stats = []
        
        print(f"\nStatistics by Expense Type:")
        for expense_type in expense_types:
            type_data = self.df[self.df['Type of Expense'] == expense_type]['Total Transaction Amount (USD)'].dropna()
            if len(type_data) > 0:
                stats = {
                    'Expense_Type': expense_type.strip(),
                    'Count': len(type_data),
                    'Mean': type_data.mean(),
                    'Std': type_data.std(),
                    'Min': type_data.min(),
                    'Max': type_data.max(),
                    'Median': type_data.median(),
                    'Q25': type_data.quantile(0.25),
                    'Q75': type_data.quantile(0.75)
                }
                expense_stats.append(stats)
                
                print(f"\n{expense_type.strip()}:")
                print(f"  Count: {stats['Count']}")
                print(f"  Mean: ${stats['Mean']:.2f}")
                print(f"  Median: ${stats['Median']:.2f}")
                print(f"  Min: ${stats['Min']:.2f}")
                print(f"  Max: ${stats['Max']:.2f}")
                print(f"  Q25: ${stats['Q25']:.2f}")
                print(f"  Q75: ${stats['Q75']:.2f}")
        
        # Create 2x2 plot layout
        plt.figure(figsize=(15, 12))
        
        # Subplot 1: Overall Distribution (Log Scale)
        plt.subplot(2, 2, 1)
        plt.hist(amounts[amounts > 0], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.axvline(mean_amount, color='red', linestyle='--', label=f'Mean: ${mean_amount:.2f}')
        plt.axvline(amounts.median(), color='green', linestyle='--', label=f'Median: ${amounts.median():.2f}')
        plt.xlabel('Transaction Amount ($)')
        plt.ylabel('Frequency (Log Scale)')
        plt.title('Overall Transaction Amount Distribution (Log Scale)')
        plt.yscale('log')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Subplots 2-4: Individual distributions by expense type
        colors = ['lightcoral', 'lightgreen', 'lightsalmon']
        subplot_positions = [2, 3, 4]
        
        for i, expense_type in enumerate(expense_types):
            plt.subplot(2, 2, subplot_positions[i])
            
            type_data = self.df[self.df['Type of Expense'] == expense_type]['Total Transaction Amount (USD)'].dropna()
            
            if len(type_data) > 0:
                # Remove any potential string formatting and ensure numeric
                if type_data.dtype == object:
                    type_data = type_data.apply(lambda x: float(str(x).strip("()"))).dropna()
                
                type_data = type_data[type_data > 0]  # Remove zero/negative values for log scale
                
                if len(type_data) > 0:
                    plt.hist(type_data, bins=min(30, len(type_data)), alpha=0.7, 
                            color=colors[i], edgecolor='black')
                    
                    type_mean = type_data.mean()
                    type_median = type_data.median()
                    
                    plt.axvline(type_mean, color='red', linestyle='--', 
                            label=f'Mean: ${type_mean:.2f}')
                    plt.axvline(type_median, color='blue', linestyle='--', 
                            label=f'Median: ${type_median:.2f}')
                    
                    plt.xlabel('Transaction Amount ($)')
                    plt.ylabel('Frequency (Log Scale)')
                    plt.title(f'{expense_type.strip()} Distribution (Log Scale)')
                    plt.yscale('log')
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                else:
                    plt.text(0.5, 0.5, 'No positive transaction data', 
                            ha='center', va='center', transform=plt.gca().transAxes)
                    plt.title(f'{expense_type.strip()} Distribution')
            else:
                plt.text(0.5, 0.5, 'No transaction data', 
                        ha='center', va='center', transform=plt.gca().transAxes)
                plt.title(f'{expense_type.strip()} Distribution')
        
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(self.output_dir, 'better_amount_distribution.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"\nBetter amount distribution plot saved to: {plot_file}")
        plt.show()
        
        # Save statistics to CSV
        if expense_stats:
            stats_df = pd.DataFrame(expense_stats)
            output_file = os.path.join(self.output_dir, 'better_amount_analysis.csv')
            stats_df.to_csv(output_file, index=False)
            print(f"Better amount analysis saved to: {output_file}")
            
            return stats_df
        else:
            print("No expense statistics to save.")
            return None
    
    
    def run_analysis(self, analysis_type):
        """Run specific analysis based on user selection"""
        
        if self.df is None:
            self.load_and_clean_data()
        
        analyses = {
            '1': ('Cardholder Names', self.analyze_cardholder_names),
            '2': ('Transaction Dates', self.analyze_transaction_dates),
            '3': ('Merchant Names', self.analyze_merchants),
            '4': ('Locations (City/State)', self.analyze_locations),
            '5': ('Purchase Categories', self.analyze_purchase_categories),
            '6': ('MCC Descriptions', self.analyze_mcc_descriptions),
            '7': ('Transaction Amounts', self.analyze_transaction_amounts),
            '8': ('Better Transaction Amount', self.better_analyze_transaction),  # Placeholder for better transaction amount analysis
            '9': ('All Analyses', self.run_all_analyses)
        }
        
        if analysis_type in analyses:
            name, func = analyses[analysis_type]
            print(f"\nRunning analysis: {name}")
            return func()
        else:
            print("Invalid analysis type selected!")
            return None
    
    def run_all_analyses(self):
        """Run all analyses"""
        print("Running all feature analyses...")
        
        results = {}
        results['cardholders'] = self.analyze_cardholder_names()
        results['dates'] = self.analyze_transaction_dates()
        results['merchants'] = self.analyze_merchants()
        results['locations'] = self.analyze_locations()
        results['categories'] = self.analyze_purchase_categories()
        results['mcc'] = self.analyze_mcc_descriptions()
        results['amounts'] = self.analyze_transaction_amounts()
        results['better_amounts'] = self.better_analyze_transaction()  # Placeholder for better transaction amount analysis
        
        print(f"\n" + "="*70)
        print("ALL ANALYSES COMPLETE!")
        print("="*70)
        print(f"Results saved to: {self.output_dir}/")
        
        return results

def main():
    """Main function with interactive menu"""
    
    # Update this path to your actual file
    file_path = "training_data/womens_tennis_training_data.csv"
    
    analyzer = CreditCardFeatureAnalyzer(file_path)
    
    while True:
        print("\n" + "="*50)
        print("CREDIT CARD FEATURE ANALYSIS MENU")
        print("="*50)
        print("1. Analyze Cardholder Names")
        print("2. Analyze Transaction Dates")
        print("3. Analyze Merchant Names")
        print("4. Analyze Locations (City/State)")
        print("5. Analyze Purchase Categories")
        print("6. Analyze MCC Descriptions")
        print("7. Analyze Transaction Amounts")
        print("8. Better Transaction Amount")
        print("9. Run All Analyses")
        print("10. Exit")
        
        choice = input("\nSelect analysis type (1-10): ").strip()
        
        if choice == '10':
            print("Exiting analysis tool. Goodbye!")
            break
        elif choice in ['1', '2', '3', '4', '5', '6', '7', '8', '9']:
            try:
                result = analyzer.run_analysis(choice)
                if result is not None:
                    print(f"\nAnalysis completed successfully!")
                else:
                    print(f"\nAnalysis failed or returned no results.")
            except Exception as e:
                print(f"\nError during analysis: {str(e)}")
                import traceback
                traceback.print_exc()
        else:
            print("Invalid choice! Please select a number between 1-9.")
        
        # Ask if user wants to continue
        if choice != '10':
            continue_choice = input("\nPress Enter to return to menu, or 'q' to quit: ").strip().lower()
            if continue_choice == 'q':
                print("Exiting analysis tool. Goodbye!")
                break

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user. Goodbye!")
    except FileNotFoundError:
        print("Error: Could not find the training data file.")
        print("Please update the file_path variable in main() with the correct path to your CSV file.")
        print("Expected file: training_data/womens_tennis_training_data.csv")
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()