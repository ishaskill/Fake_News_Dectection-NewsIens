NewsLens – Fake News Detection System

A machine learning project that classifies news text as REAL or FAKE.

NewsLens is a project I built to explore how machine learning can be used to analyse news text. The application takes a headline or a short paragraph, converts the text into numerical features using TF-IDF, and uses a Logistic Regression model to predict whether the text belongs to the REAL or FAKE category.

I used Python, Scikit-learn and Streamlit to build the project. The Streamlit interface makes it easy to enter text and view the model's prediction along with its confidence score.
Please note: NewsLens is a learning and demonstration project. It identifies patterns in the data used to train the model; it does not independently verify news or confirm whether a claim is true.

What the project does
- Accepts a news headline or paragraph as input.
- Converts text into numerical features using TF-IDF.
- Classifies the text with a Logistic Regression model.
- Displays the predicted category: REAL or FAKE.
- Shows the model's confidence score for its prediction.
- Evaluates the trained model using a separate test set.

Tools and technologies
Technology	How it is used
Python	Main programming language
Pandas	Reading and preparing the dataset
Scikit-learn	Text processing, model training and evaluation
TF-IDF	Turning text into numerical features
Logistic Regression	Predicting the text category
Streamlit	Building the web interface
Joblib	Saving and loading the trained model
Git and GitHub	Managing and sharing the project code


Project files
NewsLens/
├── app.py
├── model_training.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── fake_news.csv
└── models/
    ├── fake_news_pipeline.joblib
    └── metrics.json
The files inside models/ are created when the training script runs. In this project, .gitignore is configured to keep the generated model and metrics files out of GitHub. They can be recreated by training the model locally.


How it works
1. The program reads the news text and its label from data/fake_news.csv.
2. It removes incomplete or empty rows, standardises the labels and removes duplicate text entries.
3. The dataset is split into training and testing portions while keeping the class distribution balanced through stratified sampling.
4. TF-IDF converts the text into numerical features. The vectorizer uses single words and two-word combinations.
5. Logistic Regression is trained using the training data.
6. The script checks the model against the held-out test data and reports evaluation metrics.
7. The trained vectorizer and classifier are saved together as a Scikit-learn pipeline.
8. The Streamlit application loads that pipeline and uses it to predict the category of new text entered by a user.

Model evaluation
The training script reports these measures using the held-out test data:
- Accuracy – the proportion of test examples classified correctly.
- Precision – how many examples predicted as a class actually belong to that class.
- Recall – how many examples belonging to a class the model correctly identifies.
- F1-score – a combined measure of precision and recall.
- Confusion matrix – a summary of correct and incorrect predictions for each class.

The measured results are saved in models/metrics.json.
 I have not included a fixed accuracy figure here because the actual result should be taken from a fresh run of the training script.

About the dataset

The dataset is stored in data/fake_news.csv and contains two columns:
Column	Meaning
text	The news text or claim
label	The assigned category: REAL or FAKE


The current file is a small starter dataset made up of illustrative examples. It is enough to demonstrate the steps involved in a basic text-classification project, but it is not a large, independently verified news dataset.

Because the dataset is small, the evaluation results may not reflect how the model would perform on news from different sources or on topics it has not seen before. A larger dataset with documented sources and carefully checked labels would be needed for a stronger evaluation.

Current limitations
- The model learns language patterns from the examples in its training data. It does not establish whether a claim is factually correct.
- It does not visit news websites, check the publisher or verify supporting evidence.
- Predictions can be less reliable when the text, topic or writing style is different from the training examples.
- The confidence score is the model's estimate for its selected category, not a guarantee that the prediction is correct.
- The small starter dataset limits how much can be concluded from the test results.
For important news, check reliable primary sources and independent fact-checking organisations rather than relying on this prediction alone.

Ideas for future improvement
- Add a larger dataset with reliable sources and checked labels.
- Test the model on a separate dataset that was not used during training.
- Compare Logistic Regression with other text-classification algorithms.
- Add charts to show evaluation results, including the confusion matrix.
- Record useful dataset details such as source and publication date.
- Explore source-checking features as a separate part of the application.
Author

Isha Kumari

GitHub: @ishaskill
