import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import os
from dataclasses import dataclass
from enum import Enum

class RuleType(Enum):
    MERCHANT = "merchant"
    LOCATION = "location" 
    MCC = "mcc"
    PURCHASE_CATEGORY = "purchase_category"
    AMOUNT = "amount"

@dataclass
class ClassificationRule:
    """Represents a single classification rule with confidence score"""
    rule_type: RuleType
    feature_value: str
    predicted_class: str
    confidence_score: float
    transaction_count: int
    rule_description: str
    
    def __str__(self):
        return f"{self.rule_type.value}: '{self.feature_value}' -> {self.predicted_class} (confidence: {self.confidence_score:.2f}, n={self.transaction_count})"

class DynamicRuleBasedClassifier:
    """
    Dynamic rule-based classifier that generates rules from analysis CSV files
    """
    
    def __init__(self, analysis_data_dir: str, schedule_file_path: str = None, min_confidence: float = 95.0, min_transactions: int = 3):
        """
        Initialize the classifier
        
        Args:
            analysis_data_dir: Directory containing analysis CSV files
            schedule_file_path: Path to formatted schedule CSV file (optional)
            min_confidence: Minimum confidence percentage for a rule to be considered (default: 95%)
            min_transactions: Minimum number of transactions for a rule to be valid (default: 3)
        """
        self.analysis_data_dir = analysis_data_dir
        self.schedule_file_path = schedule_file_path
        self.min_confidence = min_confidence
        self.min_transactions = min_transactions
        self.rules: List[ClassificationRule] = []
        self.expense_types = []
        self.away_game_locations = set()  # Store away/neutral game locations
        
        # Expected analysis files
        self.analysis_files = {
            RuleType.MERCHANT: "merchant_analysis.csv",
            RuleType.LOCATION: "location_analysis.csv", 
            RuleType.MCC: "mcc_analysis.csv",
            RuleType.PURCHASE_CATEGORY: "purchase_category_analysis.csv",
        }
    
    def load_schedule_locations(self):
        """Load away/neutral game locations from schedule file"""
        if not self.schedule_file_path or not os.path.exists(self.schedule_file_path):
            print(f"Schedule file not found or not provided: {self.schedule_file_path}")
            return
        
        print(f"Loading schedule from: {self.schedule_file_path}")
        schedule_df = pd.read_csv(self.schedule_file_path)
        
        print("DEBUG: Schedule columns:", list(schedule_df.columns))
        print("DEBUG: Schedule shape:", schedule_df.shape)
        
        # Filter for non-home games (Away and Neutral)
        if 'At' in schedule_df.columns:
            non_home_games = schedule_df[schedule_df['At'].isin(['Away', 'Neutral'])]
            
            # Create location strings in same format as analysis CSV (CITY, STATE)
            if 'City' in schedule_df.columns and 'State' in schedule_df.columns:
                for _, game in non_home_games.iterrows():
                    city = str(game['City']).strip().upper()
                    state = str(game['State']).strip().upper()
                    location = f"{city}, {state}"
                    self.away_game_locations.add(location)
                
                print(f"DEBUG: Loaded {len(self.away_game_locations)} away/neutral game locations:")
                for loc in sorted(self.away_game_locations):
                    print(f"  {loc}")
            else:
                print("WARNING: Schedule file missing 'City' or 'State' columns")
        else:
            print("WARNING: Schedule file missing 'At' column")
        
    def load_analysis_data(self):
        """Load all analysis CSV files and extract expense types"""
        print("Loading analysis data...")
        
        # Load one file to get expense types
        sample_file = os.path.join(self.analysis_data_dir, "merchant_analysis.csv")
        if os.path.exists(sample_file):
            sample_df = pd.read_csv(sample_file)
            
            print("DEBUG: All columns in sample file:")
            for i, col in enumerate(sample_df.columns):
                print(f"  {i}: '{col}' (repr: {repr(col)})")
            
            # Extract expense types from column names (looking for _Count columns)
            expense_type_cols = [col for col in sample_df.columns if col.endswith('_Count') and not col.startswith('Transaction')]
            print(f"DEBUG: Found _Count columns: {expense_type_cols}")
            
            # Clean up expense type names by removing _Count and stripping whitespace
            self.expense_types = []
            for col in expense_type_cols:
                expense_type = col.replace('_Count', '').strip()
                self.expense_types.append(expense_type)
                print(f"DEBUG: '{col}' -> expense type: '{expense_type}' (repr: {repr(expense_type)})")
            
            print(f"Detected expense types: {self.expense_types}")
            print(f"DEBUG: Expense types repr: {[repr(et) for et in self.expense_types]}")
        else:
            raise FileNotFoundError(f"Sample analysis file not found: {sample_file}")
    
    def generate_rules_from_analysis(self, rule_type: RuleType, df: pd.DataFrame, feature_column: str) -> List[ClassificationRule]:
        """
        Generate classification rules from an analysis DataFrame
        
        Args:
            rule_type: Type of rule being generated
            df: Analysis DataFrame 
            feature_column: Name of the feature column (e.g., 'Merchant_Name', 'Location')
            
        Returns:
            List of classification rules that meet confidence criteria
        """
        rules = []
        
        print(f"DEBUG: Processing {rule_type.value} rules...")
        print(f"DEBUG: DataFrame columns: {list(df.columns)}")
        print(f"DEBUG: Looking for feature column: '{feature_column}'")
        print(f"DEBUG: Expected expense types: {self.expense_types}")
        
        for idx, row in df.iterrows():
            feature_value = str(row[feature_column]).strip()
            transaction_count = row['Transaction_Count']
            
            # Skip if doesn't meet minimum transaction threshold
            if transaction_count < self.min_transactions:
                continue
            
            print(f"DEBUG: Processing feature '{feature_value}' with {transaction_count} transactions")
            
            # Check each expense type for high confidence
            for expense_type in self.expense_types:
                # Find the actual column names (they have leading/trailing spaces)
                pct_col = None
                count_col = None
                
                # Search for columns that contain the expense type
                for col in df.columns:
                    col_clean = col.strip()
                    expense_clean = expense_type.strip()
                    
                    if expense_clean in col and col.endswith('_Pct'):
                        pct_col = col
                    elif expense_clean in col and col.endswith('_Count'):
                        count_col = col
                
                print(f"DEBUG: For expense type '{expense_type}':")
                print(f"DEBUG: Found pct_col: '{pct_col}'")
                print(f"DEBUG: Found count_col: '{count_col}'")
                
                if pct_col and count_col and pct_col in row and count_col in row:
                    confidence = row[pct_col]
                    count = row[count_col]
                    
                    print(f"DEBUG: Found {expense_type}: confidence={confidence}%, count={count}")
                    
                    # Create rule if confidence meets threshold
                    if confidence >= self.min_confidence and count > 0:
                        rule = ClassificationRule(
                            rule_type=rule_type,
                            feature_value=feature_value,
                            predicted_class=expense_type.strip(),
                            confidence_score=confidence,
                            transaction_count=transaction_count,
                            rule_description=f"{rule_type.value.title()}: '{feature_value}' predicts '{expense_type.strip()}' with {confidence}% confidence"
                        )
                        rules.append(rule)
                        print(f"DEBUG: Created rule: {rule}")
                else:
                    print(f"DEBUG: Could not find both pct and count columns for '{expense_type}'")
                    
            if idx >= 2:  # Only debug first few rows
                break
        
        print(f"DEBUG: Generated {len(rules)} rules for {rule_type.value}")
        return rules
    
    def generate_location_rules(self, df: pd.DataFrame) -> List[ClassificationRule]:
        """Generate location-specific rules with additional logic including schedule matching"""
        rules = self.generate_rules_from_analysis(RuleType.LOCATION, df, 'Location')
        
        # Add sophisticated location rules
        enhanced_rules = []
        
        print(f"\nDEBUG: Processing location rules with schedule integration...")
        print(f"DEBUG: Away game locations loaded: {len(self.away_game_locations)}")
        
        for _, row in df.iterrows():
            location = str(row['Location']).strip()
            transaction_count = row['Transaction_Count']
            
            if transaction_count < self.min_transactions:
                continue
            
            # Check if this location matches an away/neutral game location
            is_away_game_location = location in self.away_game_locations
            if is_away_game_location:
                print(f"DEBUG: Found schedule match for location: {location}")
                
            # Extract state from location (assuming format: "CITY, STATE")
            try:
                city, state = location.split(', ')
                
                # Check each expense type for enhanced rules
                for expense_type in self.expense_types:
                    # Find the actual column name (they have leading/trailing spaces)
                    pct_col = None
                    for col in df.columns:
                        col_clean = col.strip()
                        expense_clean = expense_type.strip()
                        if expense_clean in col and col.endswith('_Pct'):
                            pct_col = col
                            break
                    
                    if pct_col and pct_col in row:
                        confidence = row[pct_col]
                        
                        # Enhanced Rule 1: Out-of-state locations with high confidence
                        if expense_type.strip().lower() in ['team travel'] and confidence >= 90.0 and state != 'TX':
                            enhanced_rule = ClassificationRule(
                                rule_type=RuleType.LOCATION,
                                feature_value=location,
                                predicted_class=expense_type.strip(),
                                confidence_score=min(confidence + 5.0, 100.0),  # Boost confidence for out-of-state
                                transaction_count=transaction_count,
                                rule_description=f"Enhanced Location Rule: Out-of-state location '{location}' strongly indicates travel"
                            )
                            enhanced_rules.append(enhanced_rule)
                            print(f"DEBUG: Created out-of-state rule for {location} with {confidence}% confidence")
                        
                        # Enhanced Rule 2: Away game locations with 95%+ confidence (NEW!)
                        elif is_away_game_location and confidence >= self.min_confidence:
                            enhanced_rule = ClassificationRule(
                                rule_type=RuleType.LOCATION,
                                feature_value=location,
                                predicted_class=expense_type.strip(),
                                confidence_score=confidence,
                                transaction_count=transaction_count,
                                rule_description=f"Schedule Match Rule: '{location}' matches away/neutral game location with {confidence}% confidence"
                            )
                            enhanced_rules.append(enhanced_rule)
                            print(f"DEBUG: Created schedule match rule for {location} with {confidence}% confidence -> {expense_type.strip()}")
                            
            except ValueError:
                # Handle locations that don't follow "CITY, STATE" format
                continue
        
        # Combine regular and enhanced rules, removing duplicates
        all_location_rules = rules + enhanced_rules
        unique_rules = {}
        
        for rule in all_location_rules:
            key = (rule.feature_value, rule.predicted_class)
            if key not in unique_rules or rule.confidence_score > unique_rules[key].confidence_score:
                unique_rules[key] = rule
                
        print(f"DEBUG: Total location rules after enhancement: {len(unique_rules)}")
        return list(unique_rules.values())
    
    def generate_all_rules(self):
        """Generate all rules from available analysis files"""
        self.load_analysis_data()
        self.load_schedule_locations()  # Load away game locations
        self.rules = []
        
        for rule_type, filename in self.analysis_files.items():
            filepath = os.path.join(self.analysis_data_dir, filename)
            
            if os.path.exists(filepath):
                print(f"Processing {filename}...")
                df = pd.read_csv(filepath)
                
                if rule_type == RuleType.MERCHANT:
                    feature_col = 'Merchant_Name'
                elif rule_type == RuleType.LOCATION:
                    feature_col = 'Location'
                    # Use special location rule generation with schedule integration
                    new_rules = self.generate_location_rules(df)
                    self.rules.extend(new_rules)
                    continue
                elif rule_type == RuleType.MCC:
                    feature_col = 'MCC_Description'
                elif rule_type == RuleType.PURCHASE_CATEGORY:
                    feature_col = 'Purchase_Category'
                else:
                    continue
                
                new_rules = self.generate_rules_from_analysis(rule_type, df, feature_col)
                self.rules.extend(new_rules)
                
            else:
                print(f"Warning: Analysis file not found: {filepath}")
        
        # Sort rules by confidence score (highest first)
        self.rules.sort(key=lambda x: x.confidence_score, reverse=True)
        
        print(f"\nGenerated {len(self.rules)} high-confidence rules")
        
    def classify_transaction(self, transaction: Dict) -> Tuple[str, float, str]:
        """
        Classify a single transaction using the generated rules
        
        Args:
            transaction: Dictionary containing transaction features
            
        Returns:
            Tuple of (predicted_class, confidence, rule_description) or ("Naive Bayes", 0.0, reason)
        """
        # Extract features from transaction
        merchant = str(transaction.get('Clean Merchant Name', '')).strip().upper()
        location = f"{str(transaction.get('Merchant City', '')).strip().upper()}, {str(transaction.get('Merchant State', '')).strip().upper()}"
        mcc = str(transaction.get('MCC Description', '')).strip()
        purchase_category = str(transaction.get('Purchase Category', '')).strip()
        
        # Check rules in order of confidence
        for rule in self.rules:
            if rule.rule_type == RuleType.MERCHANT and rule.feature_value.upper() in merchant.upper():
                return rule.predicted_class, rule.confidence_score, rule.rule_description
            elif rule.rule_type == RuleType.LOCATION and rule.feature_value == location:
                return rule.predicted_class, rule.confidence_score, rule.rule_description
            elif rule.rule_type == RuleType.MCC and rule.feature_value in mcc:
                return rule.predicted_class, rule.confidence_score, rule.rule_description
            elif rule.rule_type == RuleType.PURCHASE_CATEGORY and rule.feature_value in purchase_category:
                return rule.predicted_class, rule.confidence_score, rule.rule_description
        
        # No rule matched
        return "Naive Bayes", 0.0, "No high-confidence rule matched - requires Naive Bayes classification"
    
    def print_rule_summary(self):
        """Print summary of generated rules"""
        print("\n" + "="*80)
        print("RULE-BASED CLASSIFIER SUMMARY")
        print("="*80)
        
        # Group rules by type
        rules_by_type = {}
        for rule in self.rules:
            if rule.rule_type not in rules_by_type:
                rules_by_type[rule.rule_type] = []
            rules_by_type[rule.rule_type].append(rule)
        
        for rule_type, type_rules in rules_by_type.items():
            print(f"\n{rule_type.value.upper()} RULES ({len(type_rules)} rules):")
            print("-" * 50)
            
            # Show top 10 rules for each type
            for rule in sorted(type_rules, key=lambda x: x.confidence_score, reverse=True)[:10]:
                print(f"  {rule}")
        
        print(f"\nTOTAL RULES: {len(self.rules)}")
        print(f"MINIMUM CONFIDENCE: {self.min_confidence}%")
        print(f"MINIMUM TRANSACTIONS: {self.min_transactions}")
        
        # Calculate coverage estimate
        high_conf_rules = [r for r in self.rules if r.confidence_score >= 99.0]
        print(f"RULES WITH 99%+ CONFIDENCE: {len(high_conf_rules)}")
        
        # Show schedule integration stats
        schedule_rules = [r for r in self.rules if "Schedule Match Rule" in r.rule_description]
        print(f"SCHEDULE MATCH RULES: {len(schedule_rules)}")
    
    def classify_dataset(self, input_csv_path: str, output_csv_path: str = None) -> pd.DataFrame:
        """
        Classify an entire dataset using the rules
        
        Args:
            input_csv_path: Path to input CSV file
            output_csv_path: Optional path to save results
            
        Returns:
            DataFrame with classification results
        """
        df = pd.read_csv(input_csv_path)
        
        results = []
        rule_classifications = 0
        naive_bayes_needed = 0
        
        print(f"\nClassifying {len(df)} transactions...")
        
        for idx, row in df.iterrows():
            transaction = row.to_dict()
            predicted_class, confidence, description = self.classify_transaction(transaction)
            
            if predicted_class == "Naive Bayes":
                naive_bayes_needed += 1
            else:
                rule_classifications += 1
            
            results.append({
                'Original_Index': idx,
                'Predicted_Class': predicted_class,
                'Confidence': confidence,
                'Rule_Description': description,
                'Classification_Method': 'Rule-Based' if predicted_class != "Naive Bayes" else 'Needs_Naive_Bayes'
            })
        
        results_df = pd.DataFrame(results)
        
        print(f"\nCLASSIFICATION RESULTS:")
        print(f"Rule-based classifications: {rule_classifications} ({rule_classifications/len(df)*100:.1f}%)")
        print(f"Require Naive Bayes: {naive_bayes_needed} ({naive_bayes_needed/len(df)*100:.1f}%)")
        
        if output_csv_path:
            # Combine original data with results
            combined_df = pd.concat([df, results_df], axis=1)
            combined_df.to_csv(output_csv_path, index=False)
            print(f"Results saved to: {output_csv_path}")
        
        return results_df

def main():
    """Example usage of the dynamic rule-based classifier"""
    
    # Configuration
    analysis_data_dir = "analysis_data"  # Directory with analysis CSV files
    schedule_file = "team_schedules/formated_schedules/womens_tennis_2024_2025.csv"  # Schedule file
    training_data_path = "training_data/womens_tennis_training_data.csv"
    output_path = "results/rule_based_classifications.csv"
    
    # Create classifier with schedule integration
    classifier = DynamicRuleBasedClassifier(
        analysis_data_dir=analysis_data_dir,
        schedule_file_path=schedule_file,  # Include schedule file
        min_confidence=95.0,  # 95% minimum confidence
        min_transactions=3    # At least 3 transactions
    )
    
    # Generate rules
    classifier.generate_all_rules()
    
    # Print rule summary
    classifier.print_rule_summary()
    
    # Classify the dataset
    results = classifier.classify_dataset(training_data_path, output_path)
    
    # Show some examples
    print("\nSample classifications:")
    print(results.head(10))

if __name__ == "__main__":
    main()