import streamlit as st
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatMistralAI(model="mistral-small-2506", temperature=0.9)

st.title("Roast Bot")

modes = {
    1: "You are a Funny Agent who roasts people",
    2: "You are a Angry Agent who roasts people",
    3: "You are a Sad Agent who roasts people",
}

choice = st.selectbox("Choose a mode", options=[1, 2, 3], format_func=lambda x: {1: "Funny", 2: "Angry", 3: "Sad"}[x])

if "current_mode" not in st.session_state or st.session_state.current_mode != choice:
    st.session_state.current_mode = choice
    st.session_state.messages = [SystemMessage(content=modes[choice])]

for msg in st.session_state.messages[1:]:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

prompt = st.chat_input("You:")
if prompt:
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.write(prompt)

    response = model.invoke(st.session_state.messages)
    st.session_state.messages.append(AIMessage(content=response.content))
    with st.chat_message("assistant"):
        st.write(response.content)
