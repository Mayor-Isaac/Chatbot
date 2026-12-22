import os
from dotenv import load_dotenv
from openai import OpenAI
import time
# import tiktoken
from transformers import AutoTokenizer

import utils.transport
import utils.session
load_dotenv() # loads .env from current directory

api_key = os.getenv("GROQ_API_KEY")

class ChatBot:
    def  __init__(self):
        self.llm = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
        self.history = [{ 
            "role": "system", "content": "You are a helpful assistant. Your name is IdyllicBot. Introduce yourself in the first message, give short and helpful answers, and ask questions to clarify the user's request."
        }]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        
        self.iteration = 0
        
    
    def trim_history(self, max_number=4):
        # Trim the history to keep only the last max_number_of_messages messages
        if len(self.history) < max_number:
            return
        
        system_messages = [h for h in self.history if h["role"] == "system"]
        other_messages = [h for h in self.history if h["role"] != "system"]
        
        trimmed_messages = other_messages[-max_number:]  # Keep only the last max_number messages
        
        self.history = [*system_messages, *trimmed_messages]
        
        
    def summarize_history(self):
        if self.iteration % 5 != 0:
            return
        
        system_messages = [h for h in self.history if h["role"] == "system"]
        other_messages = [h for h in self.history if h["role"] != "system"]
        
        early_messages, last_messages = (other_messages[0:5], other_messages[5:]) 
        
        response = self.llm.chat.completions.create(
                    model="openai/gpt-oss-20b",
                messages=[
                    {"role": "system", "content": "Summarize the above conversation in a few sentences, and keep the summary concise. Then, continue the conversation with the user."},
                    *early_messages,
                ],
                 )
        
        summarized_message = {"role": "system", "content": f'''This is the summary of the previous conversation: {response.choices[0].message.content}'''}
        
        self.history = [*system_messages, summarized_message, *last_messages]
        
        print("Conversation summarized to keep the history concise.")
        
    def bot(self,message):
        self.history.append({"role": "user", "content": message})
        # response = self.llm.chat.completions.create(
        #     model="openai/gpt-oss-20b",
        # messages=[
        #     *self.history
        # ],
        # temperature=0.7,
        #  )
        # self.total_tokens += response.usage.total_tokens
        # self.input_tokens += response.usage.prompt_tokens
        # self.output_tokens += response.usage.completion_tokens
            
        # return response.choices[0].message.content

    # Streaming the response from the model
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
        messages=[
            *self.history
        ],
        temperature=0.7,
        stream=True,
         )
        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end='', flush=True)
                    response_text += delta
                    time.sleep(0.09)  # Optional: Add a small delay for better streaming effect 
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        
        print()  # Print a newline after the streaming response is complete
        
        self.history.append({"role": "assistant", "content": response_text})
        
        # self.trim_history() # Call the trim_history method to keep the history within limits
        
        self.summarize_history()  # Call the summarize_history method
            
        return response_text
        
    def chat(self):
            encoding = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
            # encoding = tiktoken.get_encoding("cl100k_base")
            while True:
                self.iteration += 1
                user_input =input("Ask something: (type 'q' to terminate)").strip().lower()
                if user_input == 'q':
                    print("Terminating the chat bot. Goodbye!")
                    break
                
                # print(encoding.encode(user_input)) #to get the token id
                token_count = len(encoding.encode(user_input))
                # print(f"Token ids: {encoding.encode(user_input)}")
                # print(f"Token count for input: {token_count}")
                
                if token_count > 10:
                    print("Input exceeds limit. Please keep your input short.")
                    continue
                
                if self.total_tokens > 10000:
                    print("Token limit exceeded. Please start a new session.")
                    break
                
                # bot_answer = 
                self.bot(user_input)
                # self.history.append({"role": "assistant", "content": bot_answer})
                # print(bot_answer)
                    
    def report(self):
        for message in self.history:
            print (message)
        print(f"Input tokens used: {self.input_tokens}")
        print(f"Output tokens used: {self.output_tokens}")
        print(f"Total tokens used: {self.total_tokens}")
        print(f"Cost: ₦{self.input_tokens * 50 + self.output_tokens * 80}")

def main():
        bot = ChatBot()
        bot.chat()
        bot.report()
        


if __name__ == "__main__":
    main()
