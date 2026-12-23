# Spam SMS Classification

Classifying SMS messages as **spam** or **ham** (not spam) using TF-IDF features and a Multinomial Naive Bayes model.

## Dataset

The notebook uses `sms.tsv.txt`, a tab-separated file with 5,572 labelled messages and no missing values. It appears to be a version of the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from the UCI Machine Learning Repository.

| Label | Encoded as | Messages |
|---|---|---|
| Ham | 0 | 4,825 |
| Spam | 1 | 747 |

The classes are imbalanced: only about 13% of messages are spam.

## Workflow

1. **Data inspection:** data types, missing values and class counts
2. **Label encoding:** ham = 0, spam = 1
3. **Exploratory analysis:** word counts, currency symbols and digits, compared between ham and spam
4. **Train-test split:** 80/20 (`random_state=42`)
5. **Text vectorisation:** TF-IDF, fitted on the training data only
6. **Modelling:** Multinomial Naive Bayes
7. **Evaluation:** accuracy, classification report and confusion matrix
8. **Testing:** predictions on sample messages

The word count, currency symbol and digit features are used for exploration only. The model is trained on the message text.

## Results

**Accuracy: 96.7%** on 1,115 test messages.

| Class | Precision | Recall | F1-score | Messages |
|---|---|---|---|---|
| Ham (0) | 0.96 | 1.00 | 0.98 | 966 |
| Spam (1) | 1.00 | 0.75 | 0.86 | 149 |

Confusion matrix:

| | Predicted ham | Predicted spam |
|---|---|---|
| **Actual ham** | 966 | 0 |
| **Actual spam** | 37 | 112 |

No genuine message was marked as spam, but 37 of the 149 spam messages were missed.

## Example Predictions

| Message | Prediction |
|---|---|
| Congratulations! You won a free lottery ticket. Claim now! | Spam |
| Call me when you reach home | Not spam |
| Win ₹5000 cash now!!! Click here | Spam |

## Getting Started

```bash
git clone https://github.com/Hinal1103/Spam-SMS-Classification.git
cd Spam-SMS-Classification
pip install pandas numpy matplotlib seaborn scikit-learn notebook
jupyter notebook Spam_SMS_Classification.ipynb
```

## Project Structure

```
Spam-SMS-Classification/
├── Spam_SMS_Classification.ipynb
├── sms.tsv.txt
├── spam.csv
└── README.md
```

## Future Improvements

- Improve spam recall by tuning the model or decision threshold
- Compare with Logistic Regression and Support Vector Machines
- Add the engineered features to the model
- Use stratified cross-validation
