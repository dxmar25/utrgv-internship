# has a miss classification analyzer

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import os
from dataclasses import dataclass
from enum import Enum
import re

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

class CSVNaiveBayes:
    """CSV-based Naive Bayes classifier using existing analysis tables"""
    
    def __init__(self, analysis_csvs_dir: str, feature_weights: Dict = None, confidence_threshold: float = 70.0):
        self.analysis_csvs_dir = analysis_csvs_dir
        self.confidence_threshold = confidence_threshold
        
        # These are the best weights based on current progress
        self.feature_weights = feature_weights or {
            'purchase_category': 1.0,    # High significance
            'location': 1.0,            # High significance  
            'mcc': 0.8,                 # Between high and medium
            'merchant': 0.6,            # Medium significance
            'amount_tier': 0.4          # Lower significance
        }
        
        # Probability tables from CSV analysis
        self.purchase_category_probs = {}
        self.location_probs = {}
        self.merchant_probs = {}
        self.mcc_probs = {}
        self.amount_tier_probs = {}
        self.prior_probabilities = {}
        self.expense_types = []
        
        self.load_probability_tables()
    
    def load_probability_tables(self):
        """Load probability tables from CSV analysis files"""
        print("Loading Naive Bayes probability tables...")
        # Load expense types from any CSV file
        sample_file = os.path.join(self.analysis_csvs_dir, "merchant_analysis.csv")
        if os.path.exists(sample_file):
            sample_df = pd.read_csv(sample_file)
            expense_type_cols = [col for col in sample_df.columns if col.endswith('_Count') and not col.startswith('Transaction')]
            self.expense_types = [col.replace('_Count', '').strip() for col in expense_type_cols]
            print(f"Detected expense types for Naive Bayes: {self.expense_types}")
        
        # Calculate prior probabilities (overall distribution)
        total_transactions = 0
        expense_counts = {et: 0 for et in self.expense_types}
        
        # Load probability tables from each analysis file
        self._load_purchase_category_probs()
        self._load_location_probs()
        self._load_merchant_probs()
        self._load_mcc_probs()
        self._load_amount_tier_probs()
        
        # Calculate priors from merchant analysis (as representative sample)
        if os.path.exists(sample_file):
            df = pd.read_csv(sample_file)
            for _, row in df.iterrows():
                count = row['Transaction_Count']
                total_transactions += count
                for et in self.expense_types:
                    count_col = None
                    for col in df.columns:
                        if et.strip() in col and col.endswith('_Count'):
                            count_col = col
                            break
                    if count_col:
                        expense_counts[et] += row[count_col]
        
        # Calculate prior probabilities
        if total_transactions > 0:
            self.prior_probabilities = {et: expense_counts[et] / total_transactions for et in self.expense_types}
        else:
            # Fallback uniform distribution
            self.prior_probabilities = {et: 1.0 / len(self.expense_types) for et in self.expense_types}
        
        print(f"Prior probabilities: {self.prior_probabilities}")
    
    def _load_purchase_category_probs(self):
        """Load purchase category probabilities"""
        filepath = os.path.join(self.analysis_csvs_dir, "purchase_category_analysis.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            for _, row in df.iterrows():
                category = str(row['Purchase_Category']).strip()
                self.purchase_category_probs[category] = {}
                
                for et in self.expense_types:
                    pct_col = None
                    for col in df.columns:
                        if et.strip() in col and col.endswith('_Pct'):
                            pct_col = col
                            break
                    if pct_col and pct_col in row:
                        self.purchase_category_probs[category][et.strip()] = row[pct_col] / 100.0
    
    def _load_location_probs(self):
        """Load location probabilities"""
        filepath = os.path.join(self.analysis_csvs_dir, "location_analysis.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            for _, row in df.iterrows():
                location = str(row['Location']).strip()
                self.location_probs[location] = {}
                
                for et in self.expense_types:
                    pct_col = None
                    for col in df.columns:
                        if et.strip() in col and col.endswith('_Pct'):
                            pct_col = col
                            break
                    if pct_col and pct_col in row:
                        self.location_probs[location][et.strip()] = row[pct_col] / 100.0
    
    def _load_merchant_probs(self):
        """Load merchant probabilities"""
        filepath = os.path.join(self.analysis_csvs_dir, "merchant_analysis.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            for _, row in df.iterrows():
                merchant = str(row['Merchant_Name']).strip()
                self.merchant_probs[merchant] = {}
                
                for et in self.expense_types:
                    pct_col = None
                    for col in df.columns:
                        if et.strip() in col and col.endswith('_Pct'):
                            pct_col = col
                            break
                    if pct_col and pct_col in row:
                        self.merchant_probs[merchant][et.strip()] = row[pct_col] / 100.0
    
    def _load_mcc_probs(self):
        """Load MCC probabilities"""
        filepath = os.path.join(self.analysis_csvs_dir, "mcc_analysis.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            for _, row in df.iterrows():
                mcc = str(row['MCC_Description']).strip()
                self.mcc_probs[mcc] = {}
                
                for et in self.expense_types:
                    pct_col = None
                    for col in df.columns:
                        if et.strip() in col and col.endswith('_Pct'):
                            pct_col = col
                            break
                    if pct_col and pct_col in row:
                        self.mcc_probs[mcc][et.strip()] = row[pct_col] / 100.0
    
    def _load_amount_tier_probs(self):
        """Load amount tier probabilities from better_amount_analysis.csv"""
        filepath = os.path.join(self.analysis_csvs_dir, "better_amount_analysis.csv")
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            # Create amount tiers based on quartiles
            for _, row in df.iterrows():
                expense_type = str(row['Expense_Type']).strip()
                q25 = row['Q25']
                median = row['Median'] 
                q75 = row['Q75']
                
                # Create tier probabilities (simplified for now)
                self.amount_tier_probs[f'{expense_type}_low'] = {expense_type: 0.8}
                self.amount_tier_probs[f'{expense_type}_mid'] = {expense_type: 0.9}
                self.amount_tier_probs[f'{expense_type}_high'] = {expense_type: 0.7}
    
    def clean_merchant_name(self, merchant_name):
        """Clean merchant names to extract core business name (same as analysis)"""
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
            (r'^(AMAZON).*', r'\1'),  # This is the key pattern for your case!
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

    def extract_feature_value(self, transaction: Dict, feature_type: str) -> str:
        """Extract feature value from transaction"""
        if feature_type == 'purchase_category':
            return str(transaction.get('Purchase Category', '')).strip()
        elif feature_type == 'location':
            city = str(transaction.get('Merchant City', '')).strip().upper()
            state = str(transaction.get('Merchant State', '')).strip().upper()
            return f"{city}, {state}"
        elif feature_type == 'merchant':
            # FIXED: Apply the same cleaning logic as in analysis
            raw_merchant = str(transaction.get('Clean Merchant Name', '')).strip()
            return self.clean_merchant_name(raw_merchant)
        elif feature_type == 'mcc':
            return str(transaction.get('MCC Description', '')).strip()
        elif feature_type == 'amount_tier':
            amount_str = str(transaction.get('Total Transaction Amount (USD)', '0'))
            # Clean the amount string (remove $, commas, spaces, quotes)
            amount_clean = amount_str.replace('$', '').replace(',', '').replace('"', '').replace("'", '').strip()
            try:
                amount = float(amount_clean)
            except ValueError:
                amount = 0.0
            # Simplified tier assignment
            if amount < 50:
                return 'low'
            elif amount < 200:
                return 'medium'
            else:
                return 'high'
        return ''
    
    def is_feature_known(self, feature_type: str, feature_value: str) -> bool:
        """Check if feature value exists in probability tables"""
        if feature_type == 'purchase_category':
            return feature_value in self.purchase_category_probs
        elif feature_type == 'location':
            return feature_value in self.location_probs
        elif feature_type == 'merchant':
            return feature_value in self.merchant_probs
        elif feature_type == 'mcc':
            return feature_value in self.mcc_probs
        elif feature_type == 'amount_tier':
            return feature_value in self.amount_tier_probs
        return False
    
    def get_feature_probability(self, feature_type: str, feature_value: str, expense_type: str) -> Optional[float]:
        """Get probability from CSV analysis tables"""
        if feature_type == 'purchase_category':
            return self.purchase_category_probs.get(feature_value, {}).get(expense_type, None)
        elif feature_type == 'location':
            return self.location_probs.get(feature_value, {}).get(expense_type, None)
        elif feature_type == 'merchant':
            return self.merchant_probs.get(feature_value, {}).get(expense_type, None)
        elif feature_type == 'mcc':
            return self.mcc_probs.get(feature_value, {}).get(expense_type, None)
        elif feature_type == 'amount_tier':
            return self.amount_tier_probs.get(feature_value, {}).get(expense_type, None)
        return None
    
    def calculate_weighted_naive_bayes(self, transaction: Dict, available_features: List[str]) -> Dict[str, float]:
        """Calculate probabilities using feature weights"""
        probabilities = {}
        
        for expense_type in self.expense_types:
            expense_type = expense_type.strip()
            # Start with prior probability
            prob = self.prior_probabilities.get(expense_type, 1.0 / len(self.expense_types))
            
            # Multiply by weighted feature probabilities
            for feature_type in available_features:
                feature_value = self.extract_feature_value(transaction, feature_type)
                feature_prob = self.get_feature_probability(feature_type, feature_value, expense_type)
                
                if feature_prob is not None and feature_prob > 0:
                    weight = self.feature_weights[feature_type]
                    # Apply weight by raising to power
                    prob *= (feature_prob ** weight)
            
            probabilities[expense_type] = prob
        
        # Normalize probabilities to sum to 1
        total = sum(probabilities.values())
        if total > 0:
            return {k: v/total for k, v in probabilities.items()}
        else:
            # Fallback to uniform distribution
            return {k: 1.0/len(probabilities) for k in probabilities.keys()}
    
    def calculate_confidence(self, probabilities: Dict[str, float]) -> float:
        """Calculate confidence score"""
        sorted_probs = sorted(probabilities.values(), reverse=True)
        
        if len(sorted_probs) >= 2:
            # Confidence = difference between top 2 predictions
            confidence = (sorted_probs[0] - sorted_probs[1]) / sorted_probs[0]
            return min(confidence * 100, 95.0)  # Cap at 95% since rules get 95%+
        
        return sorted_probs[0] * 100 if sorted_probs else 0.0
    
    def apply_amount_heuristic(self, transaction: Dict, unknown_features: List[str]) -> Dict:
        """Simple amount-based heuristic fallback"""
        amount_str = str(transaction.get('Total Transaction Amount (USD)', '0'))
        # Clean the amount string (remove $, commas, spaces, quotes)
        amount_clean = amount_str.replace('$', '').replace(',', '').replace('"', '').replace("'", '').strip()
        try:
            amount = float(amount_clean)
        except ValueError:
            amount = 0.0
        
        # Simple heuristic based on amount ranges
        if amount > 500:
            predicted_class = "Operating"  # Large purchases likely equipment
        elif amount < 30:
            predicted_class = "Operating"  # Small purchases likely supplies
        else:
            predicted_class = "Team Travel"  # Most common class
        
        return {
            'predicted_class': predicted_class,
            'probabilities': {'heuristic_based': 1.0},
            'confidence': 50.0,  # Low confidence for heuristic
            'features_used': ['amount_heuristic'],
            'features_missing': unknown_features,
            'method': 'heuristic',
            'flags': ['heuristic_fallback', 'manual_review_required'],
            'manual_review_recommended': True
        }
    
    def classify_transaction(self, transaction: Dict) -> Dict:
        """Classify transaction using available features"""
        available_features = []
        unknown_features = []
        
        # Check which features are available
        for feature_type in self.feature_weights.keys():
            if feature_type == 'amount_tier':  # Always available
                available_features.append(feature_type)
                continue
                
            feature_value = self.extract_feature_value(transaction, feature_type)
            
            if self.is_feature_known(feature_type, feature_value):
                available_features.append(feature_type)
            else:
                unknown_features.append(feature_type)
        
        # Calculate Naive Bayes with available features
        if len(available_features) >= 1:
            probabilities = self.calculate_weighted_naive_bayes(transaction, available_features)
            confidence = self.calculate_confidence(probabilities)
            
            # Get predicted class
            predicted_class = max(probabilities, key=probabilities.get)
            
            # Determine flags and manual review
            flags = []
            manual_review = False
            
            if unknown_features:
                flags.append('unknown_features_detected')
                manual_review = True  # Aggressive flagging
            
            if len(available_features) <= 2:
                flags.append('insufficient_features')
                manual_review = True
            
            if confidence >= self.confidence_threshold:
                return {
                    'predicted_class': predicted_class,
                    'probabilities': probabilities,
                    'confidence': confidence,
                    'features_used': available_features,
                    'features_missing': unknown_features,
                    'method': 'naive_bayes',
                    'flags': flags,
                    'manual_review_recommended': manual_review
                }
        
        # Fall back to heuristic
        return self.apply_amount_heuristic(transaction, unknown_features)

class CompleteClassificationSystem:
    """Complete classification system combining dynamic rules and Naive Bayes"""
    
    def __init__(self, analysis_data_dir: str, schedule_file_path: str = None, 
                 rule_min_confidence: float = 95.0, nb_confidence_threshold: float = 70.0,
                 feature_weights: Dict = None):
        
        # Initialize dynamic rule classifier
        self.rule_classifier = DynamicRuleBasedClassifier(
            analysis_data_dir=analysis_data_dir,
            schedule_file_path=schedule_file_path,
            min_confidence=rule_min_confidence,
            min_transactions=3
        )
        
        # Initialize Naive Bayes classifier
        self.naive_bayes = CSVNaiveBayes(
            analysis_csvs_dir=analysis_data_dir,
            feature_weights=feature_weights,
            confidence_threshold=nb_confidence_threshold
        )
        
        print("Complete Classification System initialized!")
    
    def classify_transaction(self, transaction: Dict) -> Dict:
        """Complete classification pipeline: Rules -> Naive Bayes -> Heuristic"""
        
        # Step 1: Try dynamic rules first
        rule_result = self.rule_classifier.classify_transaction(transaction)
        
        if rule_result[0] != "Naive Bayes":  # Rule matched
            return {
                'predicted_class': rule_result[0],
                'confidence': rule_result[1],
                'method': 'dynamic_rule',
                'rule_description': rule_result[2],
                'flags': [],
                'manual_review_recommended': False,
                'probabilities': {rule_result[0]: 1.0}
            }
        
        # Step 2: Use Naive Bayes for remaining transactions
        nb_result = self.naive_bayes.classify_transaction(transaction)
        return nb_result
    
    def classify_dataset(self, input_csv_path: str, output_csv_path: str = None) -> pd.DataFrame:
        """Classify entire dataset and generate comprehensive results"""
        
        # First generate rules
        print("Generating dynamic rules...")
        self.rule_classifier.generate_all_rules()
        self.rule_classifier.print_rule_summary()
        
        # Load and classify dataset
        df = pd.read_csv(input_csv_path)
        results = []
        
        # Classification counters
        rule_classifications = 0
        nb_classifications = 0
        heuristic_classifications = 0
        manual_review_needed = 0
        
        print(f"\nClassifying {len(df)} transactions...")
        
        for idx, row in df.iterrows():
            transaction = row.to_dict()
            result = self.classify_transaction(transaction)
            
            # Count classification methods
            if result['method'] == 'dynamic_rule':
                rule_classifications += 1
            elif result['method'] == 'naive_bayes':
                nb_classifications += 1
            elif result['method'] == 'heuristic':
                heuristic_classifications += 1
            
            if result.get('manual_review_recommended', False):
                manual_review_needed += 1
            
            # Format result for output
            results.append({
                'Original_Index': idx,
                'Predicted_Class': result['predicted_class'],
                'Confidence': result['confidence'],
                'Method': result['method'],
                'Rule_Description': result.get('rule_description', ''),
                'Features_Used': ','.join(result.get('features_used', [])),
                'Features_Missing': ','.join(result.get('features_missing', [])),
                'Flags': ','.join(result.get('flags', [])),
                'Manual_Review': result.get('manual_review_recommended', False),
                'Probabilities': str(result.get('probabilities', {}))
            })
        
        results_df = pd.DataFrame(results)
        
        # Print comprehensive summary
        print(f"\nCOMPLETE CLASSIFICATION RESULTS:")
        print(f"=" * 60)
        print(f"Dynamic Rule classifications: {rule_classifications} ({rule_classifications/len(df)*100:.1f}%)")
        print(f"Naive Bayes classifications: {nb_classifications} ({nb_classifications/len(df)*100:.1f}%)")
        print(f"Heuristic classifications: {heuristic_classifications} ({heuristic_classifications/len(df)*100:.1f}%)")
        print(f"Manual review recommended: {manual_review_needed} ({manual_review_needed/len(df)*100:.1f}%)")
        
        if output_csv_path:
            # Combine original data with results
            combined_df = pd.concat([df, results_df], axis=1)
            combined_df.to_csv(output_csv_path, index=False)
            print(f"Results saved to: {output_csv_path}")
        
        return results_df

# Include the DynamicRuleBasedClassifier from our previous artifact
class DynamicRuleBasedClassifier:
    """Dynamic rule-based classifier (from previous implementation)"""
    
    def __init__(self, analysis_data_dir: str, schedule_file_path: str = None, min_confidence: float = 95.0, min_transactions: int = 3):
        self.analysis_data_dir = analysis_data_dir
        self.schedule_file_path = schedule_file_path
        self.min_confidence = min_confidence
        self.min_transactions = min_transactions
        self.rules: List[ClassificationRule] = []
        self.expense_types = []
        self.away_game_locations = set()
        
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
        
        schedule_df = pd.read_csv(self.schedule_file_path)
        
        if 'At' in schedule_df.columns:
            non_home_games = schedule_df[schedule_df['At'].isin(['Away', 'Neutral'])]
            
            if 'City' in schedule_df.columns and 'State' in schedule_df.columns:
                for _, game in non_home_games.iterrows():
                    city = str(game['City']).strip().upper()
                    state = str(game['State']).strip().upper()
                    location = f"{city}, {state}"
                    self.away_game_locations.add(location)
    
    def load_analysis_data(self):
        """Load analysis data to detect expense types"""
        sample_file = os.path.join(self.analysis_data_dir, "merchant_analysis.csv")
        if os.path.exists(sample_file):
            sample_df = pd.read_csv(sample_file)
            expense_type_cols = [col for col in sample_df.columns if col.endswith('_Count') and not col.startswith('Transaction')]
            self.expense_types = [col.replace('_Count', '').strip() for col in expense_type_cols]
    
    def generate_rules_from_analysis(self, rule_type: RuleType, df: pd.DataFrame, feature_column: str) -> List[ClassificationRule]:
        """Generate rules from analysis DataFrame"""
        rules = []
        
        for _, row in df.iterrows():
            feature_value = str(row[feature_column]).strip()
            transaction_count = row['Transaction_Count']
            
            if transaction_count < self.min_transactions:
                continue
            
            for expense_type in self.expense_types:
                pct_col = None
                count_col = None
                
                for col in df.columns:
                    if expense_type.strip() in col and col.endswith('_Pct'):
                        pct_col = col
                    elif expense_type.strip() in col and col.endswith('_Count'):
                        count_col = col
                
                if pct_col and count_col and pct_col in row and count_col in row:
                    confidence = row[pct_col]
                    count = row[count_col]
                    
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
        
        return rules
    
    def generate_location_rules(self, df: pd.DataFrame) -> List[ClassificationRule]:
        """Generate location rules with schedule integration"""
        rules = self.generate_rules_from_analysis(RuleType.LOCATION, df, 'Location')
        enhanced_rules = []
        
        for _, row in df.iterrows():
            location = str(row['Location']).strip()
            transaction_count = row['Transaction_Count']
            
            if transaction_count < self.min_transactions:
                continue
            
            is_away_game_location = location in self.away_game_locations
            
            try:
                city, state = location.split(', ')
                
                for expense_type in self.expense_types:
                    pct_col = None
                    for col in df.columns:
                        if expense_type.strip() in col and col.endswith('_Pct'):
                            pct_col = col
                            break
                    
                    if pct_col and pct_col in row:
                        confidence = row[pct_col]
                        
                        # Out-of-state enhancement
                        if expense_type.strip().lower() in ['team travel'] and confidence >= 90.0 and state != 'TX':
                            enhanced_rule = ClassificationRule(
                                rule_type=RuleType.LOCATION,
                                feature_value=location,
                                predicted_class=expense_type.strip(),
                                confidence_score=min(confidence + 5.0, 100.0),
                                transaction_count=transaction_count,
                                rule_description=f"Enhanced Location Rule: Out-of-state location '{location}' strongly indicates travel"
                            )
                            enhanced_rules.append(enhanced_rule)
                        
                        # Schedule match enhancement
                        elif is_away_game_location and confidence >= self.min_confidence:
                            enhanced_rule = ClassificationRule(
                                rule_type=RuleType.LOCATION,
                                feature_value=location,
                                predicted_class=expense_type.strip(),
                                confidence_score=confidence,
                                transaction_count=transaction_count,
                                rule_description=f"Schedule Match Rule: '{location}' matches away/neutral game location"
                            )
                            enhanced_rules.append(enhanced_rule)
                            
            except ValueError:
                continue
        
        # Combine and deduplicate
        all_rules = rules + enhanced_rules
        unique_rules = {}
        
        for rule in all_rules:
            key = (rule.feature_value, rule.predicted_class)
            if key not in unique_rules or rule.confidence_score > unique_rules[key].confidence_score:
                unique_rules[key] = rule
        
        return list(unique_rules.values())
    
    def generate_all_rules(self):
        """Generate all rules"""
        self.load_analysis_data()
        self.load_schedule_locations()
        self.rules = []
        
        for rule_type, filename in self.analysis_files.items():
            filepath = os.path.join(self.analysis_data_dir, filename)
            
            if os.path.exists(filepath):
                df = pd.read_csv(filepath)
                
                if rule_type == RuleType.MERCHANT:
                    feature_col = 'Merchant_Name'
                elif rule_type == RuleType.LOCATION:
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
        
        self.rules.sort(key=lambda x: x.confidence_score, reverse=True)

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
            
            # Show all rules for each type
            for rule in sorted(type_rules, key=lambda x: x.confidence_score, reverse=True):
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
    
    def classify_transaction(self, transaction: Dict) -> Tuple[str, float, str]:
        """Classify single transaction using rules"""
        merchant = str(transaction.get('Clean Merchant Name', '')).strip().upper()
        location = f"{str(transaction.get('Merchant City', '')).strip().upper()}, {str(transaction.get('Merchant State', '')).strip().upper()}"
        mcc = str(transaction.get('MCC Description', '')).strip()
        purchase_category = str(transaction.get('Purchase Category', '')).strip()
        
        for rule in self.rules:
            if rule.rule_type == RuleType.MERCHANT and rule.feature_value.upper() in merchant.upper():
                return rule.predicted_class, rule.confidence_score, rule.rule_description
            elif rule.rule_type == RuleType.LOCATION and rule.feature_value == location:
                return rule.predicted_class, rule.confidence_score, rule.rule_description
            elif rule.rule_type == RuleType.MCC and rule.feature_value in mcc:
                return rule.predicted_class, rule.confidence_score, rule.rule_description
            elif rule.rule_type == RuleType.PURCHASE_CATEGORY and rule.feature_value in purchase_category:
                return rule.predicted_class, rule.confidence_score, rule.rule_description
        
        return "Naive Bayes", 0.0, "No high-confidence rule matched"


def analyze_detailed_misclassifications(results_df, ground_truth_df):
    """Enhanced misclassification analysis with detailed insights"""
    
    print(f"\n" + "="*100)
    print("DETAILED MISCLASSIFICATION ANALYSIS")
    print("="*100)
    
    misclassified_cases = []
    
    for idx, result_row in results_df.iterrows():
        original_idx = result_row['Original_Index']
        predicted_class = result_row['Predicted_Class'].strip()
        actual_class = ground_truth_df.iloc[original_idx]['Type of Expense'].strip()
        
        if predicted_class != actual_class:
            # Get original transaction data
            training_row = ground_truth_df.iloc[original_idx]
            
            # Clean amount
            amount_str = str(training_row.get('Total Transaction Amount (USD)', '0'))
            amount_clean = amount_str.replace('$', '').replace(',', '').replace('"', '').replace("'", '').strip()
            try:
                amount = float(amount_clean)
            except ValueError:
                amount = 0.0
            
            # Extract probability distribution if available
            prob_str = result_row.get('Probabilities', '')
            probabilities = {}
            if prob_str and prob_str != '':
                try:
                    # Simple parsing for probability strings
                    prob_str = prob_str.replace("'", '"')
                    import json
                    probabilities = json.loads(prob_str)
                except:
                    probabilities = {'raw': prob_str}
            
            misclassified_case = {
                'predicted': predicted_class,
                'actual': actual_class,
                'method': result_row['Method'],
                'confidence': result_row['Confidence'],
                'manual_review': result_row.get('Manual_Review', False),
                'flags': result_row.get('Flags', ''),
                'features_used': result_row.get('Features_Used', ''),
                'features_missing': result_row.get('Features_Missing', ''),
                'probabilities': probabilities,
                
                # Original transaction features
                'cardholder': f"{training_row.get('Cardholder First Name', '')} {training_row.get('Cardholder Last Name', '')}",
                'date': training_row.get('Transaction Date', ''),
                'merchant': training_row.get('Clean Merchant Name', ''),
                'location': f"{training_row.get('Merchant City', '')}, {training_row.get('Merchant State', '')}",
                'purchase_category': training_row.get('Purchase Category', ''),
                'mcc': training_row.get('MCC Description', ''),
                'amount': amount
            }
            
            misclassified_cases.append(misclassified_case)
    
    # Print detailed analysis
    print(f"TOTAL MISCLASSIFICATIONS: {len(misclassified_cases)}")
    
    # Group by method
    method_groups = {}
    for case in misclassified_cases:
        method = case['method']
        if method not in method_groups:
            method_groups[method] = []
        method_groups[method].append(case)
    
    # Print each misclassification with full details
    case_num = 1
    for method, cases in method_groups.items():
        print(f"\n{method.upper()} MISCLASSIFICATIONS ({len(cases)} cases):")
        print("-" * 80)
        
        for case in cases:
            print(f"\nCASE #{case_num}:")
            print(f"  Predicted: {case['predicted']} | Actual: {case['actual']} | Confidence: {case['confidence']:.1f}%")
            print(f"  Cardholder: {case['cardholder']}")
            print(f"  Date: {case['date']} | Amount: ${case['amount']:.2f}")
            print(f"  Merchant: {case['merchant']}")
            print(f"  Location: {case['location']}")
            print(f"  Purchase Category: {case['purchase_category']}")
            print(f"  MCC: {case['mcc']}")
            
            # Method-specific details
            if case['method'] == 'naive_bayes':
                if case['probabilities']:
                    print(f"  Decision Probabilities:")
                    for expense_type, prob in case['probabilities'].items():
                        if isinstance(prob, (int, float)):
                            print(f"    {expense_type}: {prob:.3f} ({prob*100:.1f}%)")
                        else:
                            print(f"    {expense_type}: {prob}")
                
                features_used = case['features_used'].split(',') if case['features_used'] else []
                features_missing = case['features_missing'].split(',') if case['features_missing'] else []
                print(f"  Features Used: {', '.join([f.strip() for f in features_used if f.strip()])}")
                print(f"  Features Missing: {', '.join([f.strip() for f in features_missing if f.strip()])}")
                
            elif case['method'] == 'heuristic':
                print(f"  Heuristic Decision Based on Amount: ${case['amount']:.2f}")
                
            # Flags
            flags = case['flags'].split(',') if case['flags'] else []
            if flags and flags != ['']:
                print(f"  Flags: {', '.join([f.strip() for f in flags if f.strip()])}")
            
            print(f"  Manual Review Flagged: {'Yes' if case['manual_review'] else 'No'}")
            
            case_num += 1
    
    # Pattern analysis
    print(f"\n" + "="*80)
    print("PATTERN ANALYSIS")
    print("="*80)
    
    # Confusion matrix
    from collections import Counter
    confusion_patterns = Counter()
    for case in misclassified_cases:
        pattern = f"{case['predicted']} → {case['actual']}"
        confusion_patterns[pattern] += 1
    
    print(f"\nMost Common Misclassification Patterns:")
    for pattern, count in confusion_patterns.most_common():
        print(f"  {pattern}: {count} cases")
    
    # Amount analysis
    amount_analysis = {
        'naive_bayes': [],
        'heuristic': [],
        'dynamic_rule': []
    }
    
    for case in misclassified_cases:
        amount_analysis[case['method']].append(case['amount'])
    
    print(f"\nAmount Distribution in Misclassifications:")
    for method, amounts in amount_analysis.items():
        if amounts:
            print(f"  {method.title()}: avg ${np.mean(amounts):.2f}, range ${min(amounts):.2f}-${max(amounts):.2f}")
    
    # Feature analysis for Naive Bayes
    nb_cases = [case for case in misclassified_cases if case['method'] == 'naive_bayes']
    if nb_cases:
        missing_features = Counter()
        for case in nb_cases:
            features = case['features_missing'].split(',') if case['features_missing'] else []
            for feature in features:
                if feature.strip():
                    missing_features[feature.strip()] += 1
        
        print(f"\nMost Problematic Missing Features (Naive Bayes):")
        for feature, count in missing_features.most_common():
            print(f"  {feature}: {count} cases")
    
    return misclassified_cases


def main():
    """Enhanced main function with detailed misclassification analysis"""
    
    # Configuration
    analysis_data_dir = "analysis_data"
    schedule_file = "team_schedules/formated_schedules/womens_tennis_2024_2025.csv"
    training_data_path = "training_data/womens_tennis_training_data.csv"
    output_path = "results/complete_classification_results.csv"
    
    # Feature weights (tunable)
    feature_weights = {'purchase_category': 1.0, 'location': 1.0, 'mcc': 0.8, 'merchant': 0.6, 'amount_tier': 0.4}
    
    # Create complete classification system
    classifier = CompleteClassificationSystem(
        analysis_data_dir=analysis_data_dir,
        schedule_file_path=schedule_file,
        rule_min_confidence=100.0,       # Rules need 95%+ confidence
        nb_confidence_threshold=70.0,   # Naive Bayes needs 70%+ confidence
        feature_weights=feature_weights
    )
    
    # Classify the dataset
    results = classifier.classify_dataset(training_data_path, output_path)
    
    # Show sample results
    print("\nSample classification results:")
    print(results[['Predicted_Class', 'Confidence', 'Method', 'Manual_Review', 'Flags']].head(10))
    
    # Show breakdown by method
    method_counts = results['Method'].value_counts()
    print(f"\nClassification method breakdown:")
    for method, count in method_counts.items():
        print(f"  {method}: {count} ({count/len(results)*100:.1f}%)")
    
    # Show manual review breakdown
    manual_review_count = results['Manual_Review'].sum()
    print(f"\nManual review needed: {manual_review_count} ({manual_review_count/len(results)*100:.1f}%)")
    
    # ENHANCED ACCURACY COMPARISON SECTION
    print(f"\n" + "="*60)
    print("ACCURACY EVALUATION")
    print("="*60)
    
    # Load ground truth data
    ground_truth_path = training_data_path
    print(f"Comparing predictions against: {ground_truth_path}")
    
    # Load ground truth
    ground_truth_df = pd.read_csv(ground_truth_path)
    
    # Compare predictions
    correct_predictions = 0
    total_predictions = len(results)
    
    method_accuracy = {'dynamic_rule': {'correct': 0, 'total': 0},
                      'naive_bayes': {'correct': 0, 'total': 0},
                      'heuristic': {'correct': 0, 'total': 0}}
    
    for idx, result_row in results.iterrows():
        original_idx = result_row['Original_Index']
        predicted_class = result_row['Predicted_Class'].strip()
        actual_class = ground_truth_df.iloc[original_idx]['Type of Expense'].strip()
        method = result_row['Method']
        
        # Count overall accuracy
        if predicted_class == actual_class:
            correct_predictions += 1
            method_accuracy[method]['correct'] += 1
        
        method_accuracy[method]['total'] += 1
    
    # Calculate and display results
    overall_accuracy = (correct_predictions / total_predictions) * 100
    
    print(f"\nOVERALL ACCURACY: {correct_predictions}/{total_predictions} ({overall_accuracy:.1f}%)")
    
    print(f"\nACCURACY BY METHOD:")
    for method, stats in method_accuracy.items():
        if stats['total'] > 0:
            method_acc = (stats['correct'] / stats['total']) * 100
            print(f"  {method.title()}: {stats['correct']}/{stats['total']} ({method_acc:.1f}%)")
    
    # CALL THE ENHANCED MISCLASSIFICATION ANALYSIS
    misclassified_cases = analyze_detailed_misclassifications(results, ground_truth_df)
    
    # Additional recommendations based on analysis
    print(f"\n" + "="*80)
    print("IMPROVEMENT RECOMMENDATIONS")
    print("="*80)
    
    # Analyze class imbalance impact
    expense_distribution = ground_truth_df['Type of Expense'].value_counts()
    print(f"\nClass Distribution in Data:")
    for expense_type, count in expense_distribution.items():
        percentage = (count / len(ground_truth_df)) * 100
        print(f"  {expense_type.strip()}: {count} ({percentage:.1f}%)")
    
    # Specific recommendations
    nb_misclassified = [case for case in misclassified_cases if case['method'] == 'naive_bayes']
    heuristic_misclassified = [case for case in misclassified_cases if case['method'] == 'heuristic']
    
    print(f"\nSpecific Recommendations:")
    
    if nb_misclassified:
        print(f"1. NAIVE BAYES IMPROVEMENTS:")
        print(f"   - Total NB misclassifications: {len(nb_misclassified)}")
        
        # Amount-based patterns
        nb_amounts = [case['amount'] for case in nb_misclassified]
        if nb_amounts:
            print(f"   - Misclassified amount range: ${min(nb_amounts):.2f} - ${max(nb_amounts):.2f}")
            print(f"   - Average misclassified amount: ${np.mean(nb_amounts):.2f}")
        
        # Feature improvements
        from collections import Counter
        missing_features = Counter()
        for case in nb_misclassified:
            features = case['features_missing'].split(',') if case['features_missing'] else []
            for feature in features:
                if feature.strip():
                    missing_features[feature.strip()] += 1
        
        if missing_features:
            print(f"   - Most critical missing features to address:")
            for feature, count in missing_features.most_common(3):
                print(f"     * {feature}: impacts {count} cases")
    
    if heuristic_misclassified:
        print(f"\n2. HEURISTIC IMPROVEMENTS:")
        print(f"   - Total heuristic misclassifications: {len(heuristic_misclassified)}")
        
        # Amount threshold analysis
        heuristic_amounts = [case['amount'] for case in heuristic_misclassified]
        if heuristic_amounts:
            print(f"   - Current thresholds failing at: ${min(heuristic_amounts):.2f} - ${max(heuristic_amounts):.2f}")
            
            # Analyze what should be the correct thresholds
            operating_wrong = [case for case in heuristic_misclassified if case['actual'] == 'Operating']
            travel_wrong = [case for case in heuristic_misclassified if case['actual'] == 'Team Travel']
            
            if operating_wrong:
                op_amounts = [case['amount'] for case in operating_wrong]
                print(f"   - Operating expenses wrongly classified at avg ${np.mean(op_amounts):.2f}")
            
            if travel_wrong:
                travel_amounts = [case['amount'] for case in travel_wrong]
                print(f"   - Team Travel expenses wrongly classified at avg ${np.mean(travel_amounts):.2f}")
    
    print(f"\n3. FEATURE ENGINEERING SUGGESTIONS:")
    print(f"   - Add time-based features (month, day of week)")
    print(f"   - Create merchant similarity groupings")
    print(f"   - Implement location-based rules (in-state vs out-of-state)")
    print(f"   - Add cardholder spending pattern features")
    print(f"   - Consider ensemble methods to combine rule + ML approaches")
    
    print(f"\n4. DATA QUALITY IMPROVEMENTS:")
    print(f"   - Standardize merchant name formats")
    print(f"   - Validate location data consistency")
    print(f"   - Add data validation rules for amount fields")
    
    return results, misclassified_cases

if __name__ == "__main__":
    main()



