import numpy as np
import re

class SimpleRNN:
    def __init__(self, input_size, hidden_size, output_size, seq_length=25, learning_rate=1e-2):
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.seq_length  = seq_length
        self.learning_rate = learning_rate
        self.init_weights()

    def init_weights(self):
        # input→hidden, hidden→hidden, hidden→output, and biases
        self.Wxh = np.random.randn(self.hidden_size, self.input_size) * 0.01
        self.Whh = np.random.randn(self.hidden_size, self.hidden_size) * 0.01
        self.Why = np.random.randn(self.output_size, self.hidden_size) * 0.01
        self.bh  = np.zeros((self.hidden_size, 1))
        self.by  = np.zeros((self.output_size, 1))

    def softmax(self, x):
        e = np.exp(x - np.max(x))
        return e / np.sum(e, axis=0)

    def lossFun(self, inputs, targets, h_prev):
        xs, hs, ys, ps = {}, {}, {}, {}
        hs[-1] = np.copy(h_prev)
        loss = 0

        # Forward pass
        for t in range(len(inputs)):
            xs[t] = np.zeros((self.input_size, 1))
            xs[t][inputs[t]] = 1
            hs[t] = np.tanh(self.Wxh @ xs[t] + self.Whh @ hs[t-1] + self.bh)
            ys[t] = self.Why @ hs[t] + self.by
            ps[t] = self.softmax(ys[t])
            loss += -np.log(ps[t][targets[t], 0] + 1e-12)

        # Backward pass (BPTT)
        dWxh = np.zeros_like(self.Wxh)
        dWhh = np.zeros_like(self.Whh)
        dWhy = np.zeros_like(self.Why)
        dbh  = np.zeros_like(self.bh)
        dby  = np.zeros_like(self.by)
        dhnext = np.zeros_like(hs[0])

        for t in reversed(range(len(inputs))):
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1
            dWhy += dy @ hs[t].T
            dby  += dy

            dh = self.Why.T @ dy + dhnext
            dhraw = (1 - hs[t]**2) * dh
            dbh  += dhraw
            dWxh += dhraw @ xs[t].T
            dWhh += dhraw @ hs[t-1].T
            dhnext = self.Whh.T @ dhraw

        # Clip gradients
        for d in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(d, -1, 1, out=d)

        return loss, dWxh, dWhh, dWhy, dbh, dby, hs[len(inputs)-1]

    def update_weights(self, grads):
        for param, dparam in zip(
            [self.Wxh, self.Whh, self.Why, self.bh, self.by],
            grads
        ):
            param -= self.learning_rate * dparam

    def suggest_completions(self, h, seed_ix, ix_to_char, num_suggestions=5, max_chars=30, temperature=1.0):
        suggestions = []
        for _ in range(num_suggestions):
            x = np.zeros((self.input_size, 1))
            x[seed_ix] = 1
            h_local = np.copy(h)
            word = ''
            for _ in range(max_chars):
                h_local = np.tanh(self.Wxh @ x + self.Whh @ h_local + self.bh)
                y = self.Why @ h_local + self.by

                logits = y / temperature
                logits -= np.max(logits)
                p = np.exp(logits)
                p /= np.sum(p) if np.sum(p) > 0 else 1

                ix = np.random.choice(self.input_size, p=p.ravel())
                ch = ix_to_char[ix]
                word += ch
                if ch == ' ':
                    break
                x = np.zeros((self.input_size, 1))
                x[ix] = 1

            suggestions.append(word.strip())
        return suggestions


    def sample(self, h, seed_ix, n, ix_to_char, temperature=1.0):
        x = np.zeros((self.input_size, 1))
        x[seed_ix] = 1
        ixes = []
        for _ in range(n):
            h = np.tanh(self.Wxh @ x + self.Whh @ h + self.bh)
            y = self.Why @ h + self.by

            # Stabilize & temperature
            logits = y / temperature
            logits -= np.max(logits)
            p = np.exp(logits)
            s = np.sum(p)
            if not np.isfinite(s) or s < 1e-12:
                p = np.ones_like(p) / p.size
            else:
                p /= s

            ix = np.random.choice(self.input_size, p=p.ravel())
            x = np.zeros((self.input_size, 1))
            x[ix] = 1
            ixes.append(ix)
            if ix_to_char[ix] == ' ':
                break

        return ''.join(ix_to_char[i] for i in ixes)

if __name__ == "__main__":
    # === Data loading & cleaning ===
    raw = open("book.txt", "r", encoding="utf-8").read().lower()
    # Replace non-alphanumeric with spaces
    cleaned = re.sub(r'[^a-z0-9]', ' ', raw)
    # Collapse spaces
    data = re.sub(r'\s+', ' ', cleaned).strip()
    # Optionally limit for speed
    data = data[:20000]

    chars = sorted(set(data))
    data_size, vocab_size = len(data), len(chars)
    print(f"Data has {data_size} chars, {vocab_size} unique.")

    char_to_ix = {ch:i for i,ch in enumerate(chars)}
    ix_to_char = {i:ch for i,ch in enumerate(chars)}

    # === Hyperparameters ===
    hidden_size   = 100
    seq_length    = 25
    learning_rate = 1e-2

    rnn = SimpleRNN(vocab_size, hidden_size, vocab_size, seq_length, learning_rate)

    # === Training loop ===
    n, p = 0, 0
    h_prev = np.zeros((hidden_size,1))
    for epoch in range(10):
        p = 0
        while p + seq_length + 1 < data_size:
            inputs  = [char_to_ix[ch] for ch in data[p:p+seq_length]]
            targets = [char_to_ix[ch] for ch in data[p+1:p+seq_length+1]]

            loss, *grads, h_prev = rnn.lossFun(inputs, targets, h_prev)
            rnn.update_weights(grads)

            if n % 100 == 0:
                print(f"Epoch {epoch}, Step {n}, Loss {loss:.2f}")
                sample = rnn.sample(h_prev, inputs[0], 30, ix_to_char)
                print("Sample completion:", sample)

            p += seq_length
            n += 1

    # === Interactive completion ===
    print("\nType text and press Enter; 'exit' to quit.")
    while True:
        prefix = input("You: ").strip().lower()
        if prefix == 'exit':
            break
        if not prefix:
            continue
        last = prefix[-1]
        if last not in char_to_ix:
            print("Char not in vocab.")
            continue
        seed_ix = char_to_ix[last]
        completion = rnn.suggest_completions(h_prev, seed_ix, ix_to_char)
        print("Bot:   ", prefix,"\nSuggestions: ",completion)
