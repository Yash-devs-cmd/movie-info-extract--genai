import os
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from langchain_mistralai import  ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage , SystemMessage
load_dotenv()

model = ChatMistralAI(model = 'mistral-small-2506',temperature = 0.9)

print("Choose 0 to exit")
print('Choose 1 for funny Mode')
print('Choose 2 for angry Mode')
print('Choose 3 for sad Mode')

choice  = int(input ('Choose a choice : '))
if choice == 1:
    mode = "You are a Funny Agent who roasts people"
elif choice == 2:
    mode = "You are a Angry Agent who roasts people"
elif choice == 3:
    mode = "You are a Sad Agent who roasts people"
messages = [
    SystemMessage(content = mode)
]

while True:
    prompt = input("You : ")
    messages.append(HumanMessage(content=prompt))
    
    if prompt =="0":
        break
    
    response  = model.invoke(messages)
    messages.append(AIMessage(response.content))

    print("Bot:",response.content)

print(messages)