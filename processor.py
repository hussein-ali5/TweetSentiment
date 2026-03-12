import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import torch
from collections import Counter

# Ensure dependencies are downloaded (they should be downloaded once, but checking)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

# Initialize tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_tweet(text):
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)   # Remove URLs
    text = re.sub(r'@\w+', '', text)                      # Remove mentions
    text = re.sub(r'#', '', text)                         # Remove hashtags
    text = re.sub(r'[^A-Za-z\s]', '', text)               # Remove symbols and emojis
    text = text.lower().strip()                           # Lowercase + remove extra spaces

    # Tokenize
    tokens = nltk.word_tokenize(text)

    # Remove stopwords and lemmatize
    tokens = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words and token.strip() != ''
    ]
    return tokens

def transform(text):
    return clean_tweet(text)

class Vocabulary:
    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}
        self.default_index = None

    def build_vocab(self, tokens_iterator, min_freq=2, specials=["<unk>","<pad>"], special_first=True, max_tokens=40000):
        # Count words
        word_freq = Counter()
        for tokens in tokens_iterator:
            word_freq.update(tokens)

        # Start with special tokens if requested
        if special_first:
            for special in specials:
                self.word2idx[special] = len(self.word2idx)

        # Add words meeting minimum frequency
        for word, freq in word_freq.items():
            if freq >= min_freq and len(self.word2idx) < max_tokens:
                if word not in self.word2idx:
                    self.word2idx[word] = len(self.word2idx)

        # Add special tokens if not added first
        if not special_first:
            for special in specials:
                if special not in self.word2idx:
                    self.word2idx[special] = len(self.word2idx)

        # Create inverse index
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

        # Set default index
        if "<unk>" in self.word2idx:
            self.default_index = self.word2idx["<unk>"]

    def set_default_index(self, index):
        self.default_index = index

    def __getitem__(self, word):
        return self.word2idx.get(word, self.default_index)

    def __len__(self):
        return len(self.word2idx)

def preprocess_tweet(tweet, vocab, tokenizer=clean_tweet, max_len=30):
    tokens = tokenizer(tweet)
    numericalized = [vocab[token] for token in tokens]

    if len(numericalized) < max_len:
        numericalized += [vocab["<pad>"]] * (max_len - len(numericalized))
    elif len(numericalized) > max_len:
        numericalized = numericalized[:max_len]

    return torch.tensor(numericalized, dtype=torch.long).unsqueeze(0)