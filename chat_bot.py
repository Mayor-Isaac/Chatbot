import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv() # loads .env from current directory

api_key = os.getenv("GROQ_API_KEY")

llm = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1",
)

history = [{ 
    "role": "system", "content": "You are a helpful assistant. Your name is IdyllicBot. Introduce yourself in the first message, give short and helpful answers, and ask questions to clarify the user's request."
}]

def bot(message):
    history.append({"role": "user", "content": message})
    response = llm.chat.completions.create(
         model="openai/gpt-oss-20b",
    messages=[
        *history
    #   {
    #     "role": "user",
    #     "content": message
    #   }
    ],
    temperature=0.7,
    )
    return response.choices[0].message.content 

def chat():
        while True:
            user_input =input("Ask something: (type 'q' to terminate)").strip().lower()
            if user_input == 'q':
                print("Terminating the chat bot. Goodbye!")
                break
            bot_answer = bot(user_input)
            history.append({"role": "assistant", "content": bot_answer})
            print(bot_answer)

def main():
        chat()


if __name__ == "__main__":
    main()
