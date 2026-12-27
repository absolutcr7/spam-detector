# SMS Spam Detector

Classifies SMS messages as spam or ham (not spam).

**Live demo:** https://absolutcr7-spam-detector-app-tgvkpj.streamlit.app/

## Demo

![Spam example](images/Spam.png)

![Ham example](images/Ham.png)

## Data

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago A. Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- 5,574 messages; 403 exact duplicates removed in code, leaving 5,171
- 653 spam (12.6%)
- Stratified 80/20 split: 4,136 train, 1,035 test

## Approach

TF-IDF on character pieces (2 to 5 characters) with a Linear SVM. Models and features were compared using 5-fold cross-validation on the training set only.

## Results

Cross-validation, scores for the spam class:

| Features | Model | Precision | Recall | F1 |
|---|---|---|---|---|
| Words | Naive Bayes | 1.000 | 0.602 | 0.751 |
| Words | Logistic Regression | 0.992 | 0.730 | 0.841 |
| Words | Linear SVM | 0.977 | 0.891 | 0.932 |
| Character pieces | Linear SVM | 0.994 | 0.921 | 0.956 |

Final test set: precision **0.984**, recall **0.931**, F1 **0.957**.

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | 902 | 2 |
| **Actual spam** | 9 | 122 |

## Error analysis

Missed spam (9):

- Promotions and quizzes (3)
- Chatty or adult invitations (3)
- Very short message (1)
- Order receipt (1)
- News-style joke (1)

Wrongly flagged ham (2): one short reply, and one contact invitation that could arguably be labelled spam.

## Limitations

- The data is old and largely from the UK and Singapore.
- Not yet systematically tested on Indian messages.
- Only exact duplicates were removed, so near-copies may appear in both train and test.
- The test set has only 131 spam messages, so a few errors shift the scores noticeably.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

To retrain: `python notebooks/01_data_exploration.py`