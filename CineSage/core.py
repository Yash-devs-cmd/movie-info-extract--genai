import os
from langchain.chat_models import init_chat_model
from langchain_mistralai import  ChatMistralAI
from langchain_core.messages import HumanMessage, AIMessage , SystemMessage
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List,Optional
from langchain_core.output_parsers import PydanticOutputParser
# from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from typing import List ,Optional
load_dotenv()

model = ChatMistralAI(model = 'mistral-small-2506')

# using pydantic model for objects , json
 
# movie schema
class Movie(BaseModel):
    title:str
    year:int
    director:str
    cast:List[str]
    genres:List[str]
    plot_summary:str
    rating : Optional[float]
    budget:str
    box_office:str
    awards_won:List[str]
    awards_nominated:List[str]
    short_summary:str


parser = PydanticOutputParser(pydantic_object=Movie)

# prompt template
prompt = ChatPromptTemplate.from_messages([
    ('system',"""
    Extract Movie Info From the Paragraph
    {format_instructions}
    """),
    ('human',"""
     {text}
     """
     )
  ])

text = input('Provide your Movie Text here : ')

final_prompt  = prompt.invoke(
    {
     'text' : text,
     'format_instructions':parser.get_format_instructions()
     }
)

response = model.invoke(final_prompt)

print(response.content)