# Beginner-Friendly Narration Script

## Slide 1: Title

Assalamualaikum and welcome. My project is SentimentSense AI, a comparison of SimpleRNN and LSTM for sentiment analysis.

## Slide 2: Problem

Businesses and universities receive large amounts of text. Reading every comment manually is slow, so sentiment analysis automatically identifies whether text is negative, neutral or positive.

## Slide 3: Dataset

I used the TweetEval sentiment dataset, originally from SemEval-2017. After cleaning and balancing, I selected 3,600 unique English sentences, with 1,200 in each class.

## Slide 4: Preprocessing

I removed URLs and mentions, kept hashtag words, tokenized the text, converted words to numbers, and padded every sequence to the same length. The tokenizer was fitted only on training data to prevent leakage.

## Slide 5: Architectures

Both models use an embedding layer, dropout and a softmax output. The only main difference is the recurrent layer: SimpleRNN in Model A and LSTM in Model B.

## Slide 6: Training

I used Adam, batch size 32, early stopping and model checkpointing. Both models used exactly the same train, validation and test files.

## Slide 7: Results

On the untouched test set, SimpleRNN achieved 48.89% accuracy and 48.94% macro F1. LSTM achieved 55.00% accuracy and 55.23% macro F1.

## Slide 8: Comparison

The LSTM achieved the stronger overall test result, with macro F1 55.23% compared with 48.94% for SimpleRNN, a difference of 6.29 percentage points. Test accuracy was 48.89% for SimpleRNN and 55.00% for LSTM. SimpleRNN has 196,755 parameters and trained for 11 epochs; LSTM has 210,579 parameters and trained for 12 epochs. The LSTM's gates can preserve or forget information over longer sequences, which helps with negation and context, but its extra parameters can overfit a small dataset. SimpleRNN is faster and simpler, but repeated multiplication through time can weaken earlier context. Neutral examples are expected to be difficult for both models because factual statements can contain emotionally charged words without expressing a clear opinion.

## Slide 9: Confusion matrices

The confusion matrices show exactly which classes were confused. Neutral text is usually hardest because it may contain emotional words without a clear opinion.

## Slide 10: Learning curves

The accuracy and loss curves show how training progressed and whether validation performance stopped improving, which is why early stopping was important.

## Slide 11: Live demo

Now I will enter a sentence in the website. The frontend sends it to the inference API, both trained models return probabilities, and the cards compare the predicted label and confidence.

## Slide 12: Challenges

The main challenges were informal tweet language, sarcasm, neutral-class ambiguity, and deploying recurrent model weights in a lightweight serverless API.

## Slide 13: Conclusion

The LSTM performed best by macro F1 in this experiment. More data, better cleaning and attention-based models could improve future versions. Thank you, I welcome your questions.

