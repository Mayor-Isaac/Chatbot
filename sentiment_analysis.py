import dotenv
import os
from openai import OpenAI

from transformers import pipeline


dotenv.load_dotenv() # loads .env from current directory

api_key = os.getenv("GROQ_API_KEY")

class Analyzer:
    def __init__(self):
        self.classifier = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")
        self.messages = [{ 
                    "role": "system", "content": "Classify the sentiment of the user's message as positive, negative, or neutral. Provide a brief explanation for your classification."
                }]
        
        
    def sentiment_analysis(self, text):
        labels =[ "positive", "negative", "neutral"]
        sentiment = self.classifier(text, candidate_labels=labels)
        print(f"Sentiment Analysis Result: {sentiment}")
        return sentiment
    
def main():
    while True:
        user_input = input("Enter a message for sentiment analysis (or type 'q' to quit): ")
        if user_input.lower() == 'q':
            break
        
        analyzer = Analyzer()
        analyzer.sentiment_analysis(user_input)

if __name__ == "__main__":
    main()