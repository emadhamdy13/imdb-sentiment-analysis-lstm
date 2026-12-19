# IMDb Movie Reviews Sentiment Analysis (LSTM)

A deep learning project that classifies movie reviews from the **IMDb 50K Movie Reviews** dataset as **Positive** or **Negative** using an LSTM neural network built with TensorFlow/Keras.

## Overview
- **Task:** Binary Sentiment Classification (`positive` / `negative`)
- **Dataset:** IMDb 50K Movie Reviews (Kaggle)
- **Framework:** TensorFlow / Keras, Scikit-learn, Pandas, NumPy

## Preprocessing Pipeline
1. Mapped sentiment labels to binary values (`positive` → `1`, `negative` → `0`).
2. Split the dataset into training and testing sets using `train_test_split`.
3. Tokenized reviews using Keras `Tokenizer` (`vocab_size=10000`, `oov_token='<OOV>'`) fitted only on the training set to prevent data leakage.
4. Converted texts to integer sequences and standardized sequence lengths using `pad_sequences` (`maxlen=200`, `padding='post'`, `truncating='post'`).

## Model Architecture
Sequential neural network:
- **Embedding Layer:** `input_dim=10000`, `output_dim=64`
- **LSTM Layer:** `64` units, `dropout=0.2`
- **Output Layer:** `Dense(1, activation='sigmoid')`

**Training Configuration:**
- **Optimizer:** `adam`
- **Loss Function:** `binary_crossentropy`
- **Metrics:** `accuracy`
- **Callback:** `EarlyStopping`

## Evaluation Results
Evaluated on **9,917** unseen test reviews:
- **Accuracy:** ~86.8% *(up from 81% initial baseline)*

### Confusion Matrix
| | Predicted Negative | Predicted Positive |
| :--- | :---: | :---: |
| **Actual Negative** | 4,450 | 490 |
| **Actual Positive** | 818 | 4,159 |

## Custom Inference
The notebook includes a script to test the trained model on custom English movie reviews:
```python
new_x = input('Write any movie review: ')
new_x_seq = tokenizer.texts_to_sequences([new_x])
new_x_pad = pad_sequences(new_x_seq, maxlen=200, padding='post', truncating='post')

new_y_pred_prob = model.predict(new_x_pad)[0][0]
sentiment = 'positive' if new_y_pred_prob >= 0.5 else 'negative'
print(f"Probability: {new_y_pred_prob:.4f} | Prediction: {sentiment}")
