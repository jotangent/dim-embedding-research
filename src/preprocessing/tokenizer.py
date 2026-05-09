import numpy as np
import os


class Tokenizer:
    def __init__(self, d, glove_path, max_length):
        assert d in [25, 50, 100, 200]
        self.d = d
        self.max_length = max_length
        self.pad_token = '<PAD>'
        self.unk_token = '<UNK>'
        self.word2idx = {}                          # placeholder
        self.idx2word = {}                          # placeholder
        self.embedding_matrix = None                # placeholder
        self.glove_path = os.path.join(glove_path, f"glove.twitter.27B.{str(d)}d.txt")
        self.vectors = self._load_glove()

    def build_vocab(self, texts):
        self.word2idx[self.pad_token] = 0
        self.word2idx[self.unk_token] = 1
        self.idx2word[0] = self.pad_token
        self.idx2word[1] = self.unk_token

        idx = 2
        for text in texts:
            for word in text.split():
                if word not in self.word2idx and word in self.vectors:
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word
                    idx += 1

    def build_embedding_matrix(self):
        # initialize matrix
        vocab_size = len(self.word2idx)
        self.embedding_matrix = np.zeros((vocab_size, self.d))

        # give 'unknown' a very small random vector
        self.embedding_matrix[1] = np.random.uniform(-0.1, 0.1, self.d)

        for word, idx in self.word2idx.items():
            if word in self.vectors:
                self.embedding_matrix[idx] = self.vectors[word]

    def encode(self, text):
        """
        converts string into list of indices
        """
        tokens = text.split()
        indices = [self.word2idx.get(word, self.word2idx[self.unk_token]) for word in tokens]
        
        # truncates the tweets if indices > max_length
        indices = indices[:self.max_length]

        # add zeros if indices < max length
        if self.max_length > len(indices):
            indices += [self.word2idx[self.pad_token]] * (self.max_length - len(indices))

        return indices


    def _load_glove(self):
        glove = {}
        with open(self.glove_path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                vector = np.array(values[1:], dtype=np.float32)
                glove[word] = vector

        return glove
    
        

    
