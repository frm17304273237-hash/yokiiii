from collections import Counter


class Vocab:
    def __init__(self, min_freq=1, specials=None):
        if specials is None:
            specials = ["<pad>", "<unk>", "<bos>", "<eos>"]

        self.min_freq = min_freq
        self.specials = specials
        self.token2idx = {}
        self.idx2token = {}

    def build(self, sentences):
        counter = Counter()
        for tokens in sentences:
            counter.update(tokens)

        tokens = []
        for sp in self.specials:
            if sp not in tokens:
                tokens.append(sp)

        for token, freq in counter.items():
            if freq >= self.min_freq and token not in tokens:
                tokens.append(token)

        self.token2idx = {tok: idx for idx, tok in enumerate(tokens)}
        self.idx2token = {idx: tok for tok, idx in self.token2idx.items()}

    def __len__(self):
        return len(self.token2idx)

    def stoi(self, token):
        return self.token2idx.get(token, self.token2idx["<unk>"])

    def itos(self, idx):
        return self.idx2token.get(idx, "<unk>")

    def encode(self, tokens):
        return [self.stoi(tok) for tok in tokens]

    def decode(self, ids, stop_at_eos=True):
        tokens = []
        for idx in ids:
            tok = self.itos(int(idx))
            if stop_at_eos and tok == "<eos>":
                break
            tokens.append(tok)
        return tokens

    def state_dict(self):
        return {
            "min_freq": self.min_freq,
            "specials": self.specials,
            "token2idx": self.token2idx,
            "idx2token": self.idx2token,
        }

    @classmethod
    def load_state_dict(cls, state):
        vocab = cls(min_freq=state["min_freq"], specials=state["specials"])
        vocab.token2idx = state["token2idx"]
        vocab.idx2token = {int(k): v for k, v in state["idx2token"].items()} \
            if any(isinstance(k, str) for k in state["idx2token"].keys()) else state["idx2token"]
        return vocab