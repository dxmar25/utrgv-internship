# UTRGV Athletic Department Transaction Categorization Project

## Project Overview

This project aims to automate the categorization of financial transactions for 13 athletic teams. Currently, only 3 teams (Women's Tennis, Men's Tennis, and Baseball) have properly categorized transaction data, while the remaining 10 teams require manual categorization - a time-intensive process that this project seeks to automate.

## Problem Statement

Each team maintains 4 Excel spreadsheets for financial tracking:
1. **Purchase Orders** - Cost center-based transactions (mostly one-to-one mapping)
2. **Credit Cards** - Complex transactions requiring cross-referencing with schedules and coach data
3. **MFRs** - Monthly financial reports (lower priority)
4. **Dashboard** - Summary view aggregating all transaction categories

### Transaction Categories (Target Labels)
All transactions must be classified into one of three expense types:
- **Operating** - General team operational expenses
- **Team Travel** - Travel expenses for team competitions
- **Recruiting Travel** - Travel expenses for recruitment activities

## Data Structure

### Core Transaction Data
- **Training Data**: 969 total transactions across 3 teams
  - Men's Baseball: 300 transactions
  - Men's Tennis: 320 transactions  
  - Women's Tennis: 347 transactions

### Key Features for Credit Card Classification
- Transaction Date (temporal data)
- Clean Merchant Name (text data)
- Merchant City & State (location data)
- Purchase Category (categorical)
- MCC Description (categorical)
- Total Transaction Amount (numerical)
- Cardholder Name (cross-reference with coach data)

### Supporting Data
- **Team Association Data** (`associated_table.json`): Maps teams to cost centers and coach names
- **Conference Teams** (`conference_teams.csv`): Geographic data for conference opponents
- **Team Schedules** (`team_schedules/`): Date and location data for games/matches

## Current Methodology

### Phase 1: Rule-Based + Naive Bayes Approach 
- **Status**: Completed with 91.8% accuracy
- **Method**: Dynamic rule allocator feeding into Naive Bayes classifier
- **Challenge**: Imbalanced class distribution (Operating ~55%, Team Travel ~40%, Recruiting ~5%)
- **Files**: `attempts/naive_bayes/`

### Phase 2: Advanced ML Approach 
**Current Focus**: Random Forest with Stratified K-Fold Cross Validation

**Enhanced Feature Engineering**:
- `is_date_overlap`: Boolean flag for schedule date overlap
- `is_location_overlap`: Boolean flag for geographic match with schedules/conference teams
- Cross-referencing transaction dates/locations with:
  - Team schedules by cost center
  - Conference team locations
  - Coach travel patterns

## Technical Stack

### Current Implementation
- **Languages**: Python
- **Core Libraries**: pandas, numpy, scikit-learn
- **Models Used**: Naive Bayes, Dynamic Rule-Based Classification

### Available ML Experience
- K-Nearest Neighbors, Perceptron, Gaussian Naive Bayes
- Linear/Ridge Regression, Support Vector Machines
- Decision Trees, Neural Networks, CNNs
- Limited PyTorch experience

### Future Integration Target
- Excel workflow automation for production use

## Key Challenges

1. **Class Imbalance**: Significant disparity in category representation
2. **Multi-Source Cross-Referencing**: Complex logic needed for date/location/coach matching
3. **Data Quality**: Inconsistent merchant location data
4. **Scalability**: Solution must work across 10+ additional teams
5. **Production Integration**: Ultimate deployment in Excel environment

## Success Metrics

- **Current Baseline**: 91.8% accuracy with rule-based + Naive Bayes
- **Target**: Improved accuracy with better handling of minority classes
- **Production Goal**: Automated categorization reducing manual effort by 90%+

## Next Steps

1. Implement Random Forest with stratified sampling
2. Enhanced feature engineering with schedule cross-referencing
3. Address class imbalance through sampling techniques
4. Validate model performance across different team types
5. Design Excel integration strategy

---

## Future Expansion Areas

*This section will be updated as new approaches and methodologies are tested*

- [ ] Deep learning approaches
- [ ] Ensemble methods beyond Random Forest
- [ ] Time series analysis for seasonal patterns
- [ ] Natural language processing for merchant name classification
- [ ] Integration with real-time data sources