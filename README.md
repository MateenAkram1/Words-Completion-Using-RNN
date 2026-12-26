# Next word prediction with an RNN

I built this to learn how recurrent networks model text. You type the start of a sentence and the model suggests how it could continue. Both versions here work one character at a time: they predict the next character repeatedly until a word is complete.

There are two scripts, both trained on `book.txt` (*Pride and Prejudice*, from Project Gutenberg):

- `rnn.py` is an LSTM in TensorFlow/Keras. It reads the last 30 characters you typed and suggests five continuations.
- `manual_rnn_train_test.py` is a simple RNN written from scratch in NumPy, including backpropagation through time and gradient clipping. It trains on the first 20,000 characters of the book.

## Built with

Python, TensorFlow/Keras, NumPy, scikit-learn (for the data split) and Matplotlib.

## Setup

The repository has no requirements file, so install the packages directly:

```bash
git clone https://github.com/MateenAkram1/Words-Completion-Using-RNN.git
cd Words-Completion-Using-RNN
python -m venv .venv
source .venv/bin/activate
pip install numpy tensorflow scikit-learn matplotlib
```

## Run

Run the scripts from the repository root, because they open `book.txt` by relative path.

```bash
python rnn.py
```

This trains for five epochs, prints the test accuracy and shows the loss and accuracy plots. Close the plot window to reach the prompt, then type some text, or `exit` to quit.

```bash
python manual_rnn_train_test.py
```

This version needs only NumPy. It prints the loss and a sample as it trains, then opens the same kind of prompt.

## Status

This is a small learning project, not a finished tool. Neither script saves its model, so each run trains again from the start. `rnn.py` accepts only letters, digits and spaces that appear in the book, and stops with an error on punctuation. The NumPy version uses only the last character you type.
