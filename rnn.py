import numpy as np
import re
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split

with open('book.txt', encoding='utf-8', errors='ignore') as f:
    text = f.read().lower()
text = re.sub(r'[^a-z0-9 ]', ' ', text)
text = re.sub(r'\s+', ' ', text).strip()

chars = sorted(set(text))
V = len(chars)
char2idx = {c: i for i, c in enumerate(chars)}
idx2char = {i: c for i, c in enumerate(chars)}


data = np.array([char2idx[c] for c in text], dtype=np.int32)

T = 30  # Input Nodes
X = []
y = []
for i in range(len(data) - T):
    X.append(data[i:i+T])
    y.append(data[i+T])
X = np.array(X)
y = np.array(y)

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1, random_state=42)

embed_dim = 128
hidden_units = 128

inp = Input(shape=(T,), dtype='int32')
x = Embedding(input_dim=V, output_dim=embed_dim)(inp)
x = LSTM(hidden_units)(x)
out = Dense(V, activation='softmax')(x)

model = Model(inp, out)
model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    batch_size=128,
    epochs=5
)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f}")

epochs = range(1, len(history.history['loss']) + 1)

plt.figure(figsize=(12,5))

plt.subplot(1, 2, 1)
plt.plot(epochs, history.history['loss'], 'o-', label='Training Loss')
plt.plot(epochs, history.history['val_loss'], 's-', label='Validation Loss')
plt.title('Loss per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs, history.history['accuracy'], 'o-', label='Training Acc')
plt.plot(epochs, history.history['val_accuracy'], 's-', label='Validation Acc')
plt.title('Accuracy per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
def suggest_next_words(prefix, top_n=5, max_len=30):
    seed = prefix.lower()[-T:].rjust(T)
    x0 = np.array([[char2idx[c] for c in seed]])
    probs = model.predict(x0, verbose=0)[0]
    top_ix = probs.argsort()[-top_n:][::-1]
    suggestions = []
    for ix in top_ix:
        seq = seed
        word = idx2char[ix]
        seq = seq[1:] + idx2char[ix]
        for _ in range(max_len-1):
            x = np.array([[char2idx[c] for c in seq]])
            p = model.predict(x, verbose=0)[0]
            ix2 = np.argmax(p)
            ch2 = idx2char[ix2]
            if ch2 == ' ': break
            word += ch2
            seq = seq[1:] + ch2
        suggestions.append(word)
    return suggestions

print("Type prefix (or 'exit'):")
while True:
    pref = input("You: ")
    if pref == 'exit': break
    s = suggest_next_words(pref, top_n=5)
    print("Suggestions:", s)