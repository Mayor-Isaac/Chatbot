import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv() # loads .env from current directory

api_key = os.getenv("GROQ_API_KEY")

class Analyzer:
    def __init__(self):
        self.llm = OpenAI(
                    api_key=api_key,
                    base_url="https://api.groq.com/openai/v1",
                )
        self.messages = [{ 
                    "role": "system", "content": "Classify the sentiment of the user's message as positive, negative, or neutral. Provide a brief explanation for your classification."
                }]
        
        
    def sentiment_analysis(self, text):
            response = self.llm.chat.completions.create(
                        model="openai/gpt-oss-20b",
                        messages=[
                            *self.messages,
                            {"role": "user", "content": text}
                        ],
                        temperature=0.1,
                         )
        
            sentiment = response.choices[0].message.content
            print(f"Sentiment Analysis Result: {sentiment}")
            return sentiment
    
def main():
    analyzer = Analyzer()
    while True:
        user_message = input("Enter a message for sentiment analysis (or 'exit' to quit): ")
        if user_message.lower() == "exit":
            break
        analyzer.sentiment_analysis(user_message)

if __name__ == "__main__":
    main()