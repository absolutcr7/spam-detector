# spam-detector Spam detection is binary text classification. You give a model many labeled messages ("spam" or "ham", meaning not spam), it learns word patterns, and it predicts the label for new messages. This is supervised learning.

The pipeline is: raw text → cleaning → turning text into numbers (vectorization) → model → evaluation → deployment.

The key idea is TF-IDF. It converts each message into a vector of numbers, where words that are frequent in one message but rare overall get a higher weight. Words like "free", "winner" and "claim" end up carrying strong spam signal.

