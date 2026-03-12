import torch
import torch.nn as nn
import joblib

class MyFirstLSTM(nn.Module):
    def __init__(self, hidden_size, embedding_dim, vocab_size):
        super(MyFirstLSTM,self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.encoder = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size, num_layers=3,bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(0.5)
        self.batch_norm = nn.BatchNorm1d(hidden_size*2)
        self.fc1 = nn.Linear(hidden_size*2, hidden_size)
        self.predictor = nn.Linear(in_features=hidden_size, out_features=2)

    def forward(self,seq):
        embeddings = self.embedding(seq)
        embeddings = self.layer_norm(embeddings)
        lstm_out, (hidden, _) = self.encoder(embeddings)
        hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
        hidden = self.dropout(hidden)
        hidden = self.batch_norm(hidden)
        hidden = torch.relu(self.fc1(hidden))
        preds = self.predictor(hidden)
        return preds

def load_trained_model(model_path, vocab_size, hidden_size=50, embedding_dim=180, device="cpu"):
    """
    Load the trained model.
    """
    model = MyFirstLSTM(hidden_size=hidden_size, embedding_dim=embedding_dim, vocab_size=vocab_size)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def load_vectorizer(vocab_path):
    """
    Load the vocabulary.
    """
    import sys
    from processor import Vocabulary
    # joblib expects Vocabulary to be in __main__ because it was defined in the notebook's main scope
    sys.modules['__main__'].Vocabulary = Vocabulary
    return joblib.load(vocab_path)

def predict_tweet_sentiment(model, tweet, vocab, tokenizer, max_len=30, device="cpu"):
    from processor import preprocess_tweet # imported here to prevent circular dependency
    model.eval()
    processed_tweet = preprocess_tweet(tweet, vocab, tokenizer, max_len).to(device)

    # Make the prediction
    with torch.no_grad():
        output = model(processed_tweet)
        probabilities = nn.functional.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()

    return predicted_class, probabilities.squeeze().tolist()
