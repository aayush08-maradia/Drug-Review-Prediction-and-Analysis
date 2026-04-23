# 💊 Drug Review Sentiment Analysis & Prediction

A comprehensive machine learning project to analyze patient drug reviews and predict sentiment (positive/negative) using multiple classification algorithms.

## Dataset Downloads: "https://drive.google.com/drive/folders/1BIJE0na2mdbo418vWb5MO6fAkirOluYH?usp=sharing"

---

## 🎯 Objective

To analyze patient drug reviews and build predictive models that can automatically classify whether a review expresses positive or negative sentiment about a medication. This helps healthcare providers and pharmaceutical companies understand patient feedback and improve drug recommendations.

---

## 📊 Problem Statement

- Patients write thousands of reviews about medicines, but manually analyzing them is time-consuming
- Healthcare professionals need quick insights into patient satisfaction
- Pharmaceutical companies need data-driven feedback to improve drug formulations
- Patients need help choosing better medicines based on real experiences

---

## 📈 Dataset

### Source
- **Training data**: `drugsTrain.csv.csv` - 71,682 reviews
- **Testing data**: `drugsTest.csv.csv` - 45,843 reviews

### Columns
| Column | Description |
|--------|-------------|
| `drugName` | Name of the medication |
| `condition` | Medical condition being treated |
| `review` | Patient's text review |
| `rating` | Numerical rating (1-10 scale) |
| `usefulCount` | How many users found the review helpful |
| `date` | Date when review was posted |

### Data Statistics
- **Total reviews**: 117,525
- **Positive reviews (rating ≥ 5)**: ~75%
- **Negative reviews (rating < 5)**: ~25%
- **Top condition**: Birth Control
- **Most highly-rated drug**: Levothyroxine Sodium

---

## 🔄 Project Workflow

### 1. **Data Loading & Exploration**
   - Load training and testing datasets
   - Combine datasets for unified preprocessing
   - Display basic statistics and data distribution
   - Analyze rating distribution and top drugs/conditions

### 2. **Sentiment Labeling**
   - Create binary labels: Positive (1) for ratings ≥ 5, Negative (0) for ratings < 5
   - Visualize class distribution using pie charts

### 3. **Data Cleaning & Text Preprocessing**
   - Convert text to lowercase
   - Remove special characters and HTML entities
   - Remove non-ASCII characters
   - Clean extra whitespace and punctuation
   - **Remove stopwords** (common words like "the", "is", "in")
   - **Apply stemming** (reduce words to root form: running → run)

### 4. **Feature Engineering**
   Extract 8 text-based statistical features:
   - **word_count**: Total number of words
   - **unique_word_count**: Number of unique/different words
   - **letters_count**: Total character count
   - **count_punctuations**: Number of punctuation marks
   - **upper_words_count**: Words in ALL CAPS
   - **title_words_count**: Words in Title Case
   - **stopwords_count**: Number of stopwords
   - **mean_word_length**: Average word length

### 5. **Sentiment Analysis**
   - Calculate sentiment polarity using TextBlob (-1 to +1 scale)
   - Create 3 sentiment features:
     - Original review sentiment
     - Sentiment after cleaning (with stopword removal)
     - Sentiment after cleaning (without stopword removal)

### 6. **Feature Encoding**
   - Convert categorical features (drugName, condition) to numerical values
   - Remove rows with missing data

### 7. **Model Training & Evaluation**
   - Split data: 70% training, 30% testing
   - Train 5 different machine learning models
   - Evaluate using accuracy, precision, recall, and F1-score
   - Compare model performance

---

## 🤖 Machine Learning Models & Results

| Model | Accuracy | Parameters |
|-------|----------|------------|
| **Decision Tree** ⭐ | **85.88%** | criterion='entropy', max_depth=50 |
| K-Nearest Neighbors | 77.55% | n_neighbors=31 |
| Logistic Regression | 77.31% | solver='newton-cg' |
| Support Vector Machine | 76.90% | LinearSVC, max_iter=1000 |
| Naive Bayes | 74.87% | GaussianNB |

### Key Findings
✅ Decision Tree achieves the best accuracy at **85.88%**
✅ Feature scaling improves KNN and Logistic Regression performance
✅ Sentiment features are strong predictors of review sentiment
✅ Text-based features add valuable information to the model

---

## 📁 File Structure

```
Drug_review_sentiment_analysis_and_prediction-main/
│
├── Drug_review_sentiment_analysis_and_prediction.ipynb  # Main Jupyter notebook
├── drugsTrain.csv.csv                                    # Training dataset
├── drugsTest.csv.csv                                     # Testing dataset
├── README.md                                             # This file
└── know.txt                                              # Additional notes
```

---

## 🛠️ Technologies & Libraries Used

### Python Libraries
- **Data Handling**: `pandas`, `numpy`
- **Visualization**: `matplotlib.pyplot`, `seaborn`
- **Machine Learning**: `scikit-learn`
- **Natural Language Processing**: `nltk`, `textblob`
- **Statistics**: `scipy.stats`

### Tools
- **Environment**: Python 3.x with Virtual Environment
- **Notebook**: Jupyter Notebook

---

## 📦 Installation & Setup

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Steps

1. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

2. **Install required packages**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn nltk textblob scipy
   ```

3. **Download NLTK data**
   ```python
   import nltk
   nltk.download('stopwords')
   ```

4. **Run the notebook**
   ```bash
   jupyter notebook Drug_review_sentiment_analysis_and_prediction.ipynb
   ```

---

## 🚀 How to Use

1. **Open the Jupyter notebook** in VS Code or Jupyter Lab
2. **Run cells sequentially** from top to bottom
3. **View visualizations** showing data patterns and model comparisons
4. **Modify parameters** in model training cells to experiment with different settings
5. **Check output** to see accuracy scores, confusion matrices, and classification reports

### Example: Making Predictions with Trained Model
```python
# After training the Decision Tree model
new_review_features = [[condition_code, usefulCount, sentiment, 
                        sentiment_clean_without_removing_ss, sentiment_clean]]
prediction = clf.predict(new_review_features)
# Output: 1 (Positive) or 0 (Negative)
```

---

## 📊 Data Insights

### Rating Distribution
- Most reviews have ratings between 8-10 (positive)
- Distribution is skewed towards positive sentiment
- This creates a class imbalance (75% positive, 25% negative)

### Top Drugs by Positive Reviews
1. Levothyroxine Sodium
2. Sertraline
3. Lisinopril
4. Other hypertension/thyroid medications

### Top Medical Conditions
1. Birth Control (most reviews)
2. Depression
3. Pain
4. Anxiety

### Temporal Trends
- Review submissions increased over years
- Peak activity in certain years indicates platform growth
- Data spans multiple years of patient feedback

---

## 🎓 Key Learnings

1. **Text preprocessing matters**: Cleaning, removing stopwords, and stemming improve model performance
2. **Feature engineering**: Creating meaningful features from raw text is crucial
3. **Feature scaling**: Essential for distance-based models (KNN) and gradient descent algorithms
4. **Class imbalance**: More positive reviews than negative; future work should address this
5. **Sentiment analysis**: Polarity scores from TextBlob are good predictive features
6. **Model selection**: Decision Tree outperforms other models on this dataset

---

## 🔮 Future Improvements

1. **Advanced Models**
   - Try Random Forest or Gradient Boosting
   - Implement Deep Learning (LSTM, CNN) for better NLP features
   - Use pre-trained transformers (BERT, GPT-2)

2. **Handle Class Imbalance**
   - Apply SMOTE (Synthetic Minority Over-sampling)
   - Use class weights in model training
   - Try different stratified sampling techniques

3. **Feature Enhancement**
   - Use TF-IDF (Term Frequency-Inverse Document Frequency)
   - Implement Word2Vec or GloVe embeddings
   - Add more linguistic features (part-of-speech tags, named entities)

4. **Real-World Application**
   - Build a REST API for predictions
   - Create a web application for sentiment analysis
   - Deploy model as a microservice

5. **Evaluation**
   - Cross-validation for more robust results
   - Hyperparameter tuning with GridSearchCV
   - ROC curves and precision-recall analysis


## 🎉 Summary

This project successfully demonstrates the complete pipeline of a sentiment analysis task:
- ✅ Data collection and exploration
- ✅ Text preprocessing and feature engineering
- ✅ Exploratory data analysis (EDA)
- ✅ Multiple model implementation
- ✅ Model evaluation and comparison
- ✅ Results visualization

**Best Model**: Decision Tree with **85.88% accuracy** on predicting drug review sentiment!
