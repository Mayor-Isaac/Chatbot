import os
from dotenv import load_dotenv

load_dotenv() # loads .env from current directory

api_key = os.getenv("GROQ_API_KEY")

print(f"API Key: {api_key}")

# def bot(message):
#     answer = "Bot:Hello, how can I help you today?"
#     return answer

# def main():
#     user_input =input("Enter your prompt")
#     bot_answer = bot(user_input)
#     print(bot_answer)


# if __name__ == "__main__":
#     main()
