"""Main module for the chatbot application."""

def bot():
    answer = "Bot:Hello, how can I help you today?"
    return answer

def main():
    user_input =input("Enter your prompt")
    bot_answer = bot(user_input)
    print(bot_answer)


if __name__ == "__main__":
    main()
