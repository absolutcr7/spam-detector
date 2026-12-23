# spam-detector 

Spam detection is binary text classification. You give a model many labeled messages ("spam" or "ham", meaning not spam), it learns word patterns, and it predicts the label for new messages. This is supervised learning.

The pipeline is: raw text → cleaning → turning text into numbers (vectorization) → model → evaluation → deployment.