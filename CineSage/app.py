import streamlit as st
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
import json

load_dotenv()

model = ChatMistralAI(model='mistral-small-2506')

class Movie(BaseModel):
    title: str
    year: int
    director: str
    cast: List[str]
    genres: List[str]
    plot_summary: str
    rating: Optional[float]
    budget: str
    box_office: str
    awards_won: List[str]
    awards_nominated: List[str]
    short_summary: str

parser = PydanticOutputParser(pydantic_object=Movie)

prompt = ChatPromptTemplate.from_messages([
    ('system', """
    Extract Movie Info From the Paragraph
    {format_instructions}
    """),
    ('human', """
     {text}
     """)
])

st.title("🎬 CineSage — Movie Info Extractor")
st.write("Paste a movie paragraph and extract all the good stuff!")

text = st.text_area("📝 Movie Paragraph", height=300, placeholder="Paste your movie text here...")

tab1, tab2 = st.tabs(["📋 Readable", "🗂️ JSON"])

if st.button("🔍 Extract Info"):
    if not text.strip():
        st.warning("Please paste some movie text first!")
    else:
        with st.spinner("Extracting..."):
            final_prompt = prompt.invoke({
                'text': text,
                'format_instructions': parser.get_format_instructions()
            })
            response = model.invoke(final_prompt)
            result: Movie = parser.parse(response.content)

        with tab1:
            st.success("Done!")
            st.markdown(f"**🎬 Title:** {result.title}")
            st.markdown(f"**📅 Year:** {result.year}")
            st.markdown(f"**🎥 Director:** {result.director}")
            st.markdown(f"**🎭 Cast:** {', '.join(result.cast)}")
            st.markdown(f"**🎞️ Genres:** {', '.join(result.genres)}")
            st.markdown(f"**⭐ Rating:** {result.rating or 'N/A'}")
            st.markdown(f"**💰 Budget:** {result.budget}")
            st.markdown(f"**📈 Box Office:** {result.box_office}")
            st.markdown(f"**🏆 Awards Won:** {', '.join(result.awards_won)}")
            st.markdown(f"**🎖️ Nominated:** {', '.join(result.awards_nominated)}")
            st.markdown(f"**📖 Plot:** {result.plot_summary}")
            st.info(f"💡 {result.short_summary}")

        with tab2:
            st.json(json.loads(result.model_dump_json()))
