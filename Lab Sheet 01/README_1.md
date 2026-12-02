Lab Sheet 01: Sentiment Analysis Using Traditional Machine Learning

1. Laboratory Session

- Laboratory Number: Lab 01
- Title: Sentiment Analysis Using Traditional Machine Learning
- Topic: Text Preprocessing, Bag of Words (BOW), TF-IDF and Machine Learning
- Programming Language: Python

2. Objective

The objective of this practical is to understand and implement basic Natural Language Processing (NLP) techniques using traditional machine learning algorithms. This practical focuses on text preprocessing, exploring sentiment-labelled text data, converting text into numerical representations using Bag of Words (BOW) and TF-IDF, training machine learning models, and evaluating their performance to classify text reviews as positive or negative.

3. Tasks and Implementation

The following tasks were completed during this practical.

Task 1: Download and Load the Dataset

The Sentiment Labelled Sentences dataset was obtained from the UCI Machine Learning Repository.

Dataset: [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences)

The dataset contains reviews from three sources:

- Amazon
- IMDb
- Yelp

All three datasets were combined into a single DataFrame using Pandas, resulting in 3,000 reviews with two sentiment classes.

- 0 – Negative
- 1 – Positive

Task 2: Text Preprocessing

Basic text preprocessing techniques were applied to clean the original reviews.

The following operations were performed:

- Converted all text into lowercase.
- Removed unnecessary characters and punctuation.
- Removed extra whitespace.
- Created a new column named `clean_text` to store the preprocessed reviews.

Code:

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["review"].apply(clean_text)

Original and preprocessed text samples were compared to observe the changes.

Task 3: Exploring the Text Data

The dataset was explored to understand the differences between positive and negative reviews.

The following activities were performed:

- Displayed positive and negative review examples.
- Identified the 15 most frequently occurring words in positive reviews.
- Identified the 15 most frequently occurring words in negative reviews.
- Used bar charts to compare frequently occurring words between both sentiment classes.

The CountVectorizer technique was used to calculate word frequencies.

Task 4: Splitting the Dataset

The dataset was divided into training and testing sets using the train_test_split() function.

- Training data: 80% (2,400 reviews)
- Testing data: 20% (600 reviews)
- Random state: 42
- Stratified splitting was applied to maintain class distribution.

Task 5: Creating BOW Representation

The Bag of Words (BOW) technique was implemented using CountVectorizer() to convert text reviews into numerical feature vectors.

Unigram and bigram features were included using ngram_range=(1, 2).

Additionally, TF-IDF representation was generated using TfidfVectorizer() to explore another text representation technique.

Task 6: Training Machine Learning Models

Two traditional machine learning classification algorithms were implemented:

1. Logistic Regression
2. Linear Support Vector Machine (SVM)

Both models were trained using the BOW representation of the training dataset.

Task 7: Evaluating Model Performance

The trained models were evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-score

A confusion matrix was also generated to visualize the classification performance of the Logistic Regression model.

Task 8: Testing with New Sentences

The trained Logistic Regression model was tested using four new sentences that were not included in the original dataset.

The sentences were preprocessed, converted into BOW representations, and classified as positive or negative.

4. Results and Evidence

Dataset Results

- Total records: 3,000
- Positive reviews: 1,500
- Negative reviews: 1,500
- Training samples: 2,400
- Testing samples: 600

Model Performance Results

The following results were obtained from the two trained machine learning models.

| Evaluation Metric | Logistic Regression | Linear SVM |
| ----------------- | ------------------: | ---------: |
| Accuracy          |              80.33% |     78.67% |
| Precision         |              80.54% |     78.10% |
| Recall            |              80.00% |     79.67% |
| F1-score          |              80.27% |     78.88% |

Predictions on New Sentences

| Input Sentence                                               | Predicted Sentiment |
| ------------------------------------------------------------ | ------------------- |
| This product exceeded my expectations and works wonderfully! | Positive            |
| Terrible experience, complete waste of money and very slow.  | Negative            |
| The service was okay, nothing special but not awful either.  | Negative            |
| I wouldn't recommend this movie to anyone.                   | Negative            |



5. Observations

The practical demonstrated that text preprocessing is an important step in preparing textual data for machine learning. The word-frequency analysis showed differences in frequently occurring words between positive and negative reviews.

Both Logistic Regression and Linear SVM achieved reasonable classification performance. Logistic Regression obtained a higher accuracy of 80.33%, compared to 78.67% for Linear SVM.

The predictions on new sentences demonstrated that the trained model could classify previously unseen reviews. However, the model classified a neutral sentence as negative, showing that distinguishing neutral opinions can be challenging when using a binary sentiment classification model.

6. Learning Outcomes

Through this practical, I gained knowledge and practical experience in:

- Understanding the basic concepts of Natural Language Processing (NLP).
- Loading and exploring text datasets using Pandas.
- Performing text preprocessing and cleaning operations using Python.
- Identifying frequently occurring words in positive and negative reviews.
- Understanding and implementing Bag of Words (BOW) and TF-IDF representations.
- Splitting datasets into training and testing sets.
- Implementing traditional machine learning algorithms such as Logistic Regression and Linear SVM.
- Evaluating classification models using accuracy, precision, recall, F1-score and confusion matrices.
- Applying a trained machine learning model to predict sentiment in new text sentences.

Overall, this practical improved my understanding of basic NLP techniques and how traditional machine learning algorithms can be applied to sentiment analysis problems.

