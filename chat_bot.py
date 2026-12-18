import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv() # loads .env from current directory

api_key = os.getenv("GROQ_API_KEY")

llm = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
)

def bot(message):
    response = llm.chat.completions.create(
         model="openai/gpt-oss-20b",
    messages=[
      {
        "role": "user",
        "content": message
      }
    ],
    temperature=0.7,
    )
    return response.choices[0].message.content 

def main():
    user_input =input("Enter your prompt")
    bot_answer = bot(user_input)
    print(bot_answer)


if __name__ == "__main__":
    main()
