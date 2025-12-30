import streamlit as st
from crewai import Agent, Task, Crew
from langchain_groq import ChatGroq

# 1. Setup Streamlit UI
st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("🚀 Autonomous AI Research Assistant")

# Sidebar for API Keys
with st.sidebar:
    st.header("Settings")
    groq_api_key = st.text_input("Groq API Key", type="password")
    # You can get a free key at console.groq.com

# 2. Define the autonomous logic
if st.button("Start Research") and groq_api_key:
    topic = st.text_input("What do you want to research?", "Quantum Computing trends 2025")
    
    llm = ChatGroq(temperature=0, groq_api_key=groq_api_key, model_name="llama3-70b-8192")

    # Define Agents
    researcher = Agent(
        role='Senior Research Analyst',
        goal=f'Uncover cutting-edge developments in {topic}',
        backstory="You are a specialist at vetting internet sources for accuracy.",
        llm=llm
    )

    writer = Agent(
        role='Tech Journalist',
        goal=f'Summarize research into a concise report about {topic}',
        backstory="You turn complex data into easy-to-read bullet points.",
        llm=llm
    )

    # Define Tasks
    task1 = Task(description=f"Analyze the latest trends in {topic}.", agent=researcher, expected_output="A list of 5 key findings.")
    task2 = Task(description=f"Write a summary based on the findings.", agent=writer, expected_output="A 3-paragraph summary.")

    # Execute
    crew = Crew(agents=[researcher, writer], tasks=[task1, task2])
    
    with st.spinner('Agents are working...'):
        result = crew.kickoff()
        st.success("Research Complete!")
        st.markdown(result)
else:
    st.info("Please enter your Groq API key in the sidebar to begin.")
